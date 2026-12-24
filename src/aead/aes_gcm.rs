//! AES-GCM public AEAD surface (NIST SP 800-38D).
//!
//! One generic core, [`Gcm`], holds the mode for both key sizes. [`Aes128Gcm`] and [`Aes256Gcm`]
//! are concrete wrappers over it, so each key size compiles its own code.

use core::fmt;

#[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
use super::ghash::ghash_update_padded_wide_ppc;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use super::ghash::ghash_update_padded_wide_x86;
use super::ghash::{GhashAccumulator, ghash_update_padded, ghash_update_padded_wide};
use super::{
  AeadBufferError, LengthOverflow, Nonce96, OpenError, SealError,
  aes::{AesEncKey, AesKey},
  polyval,
  targets::{AeadBackend, AeadPrimitive, select_backend},
};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::backend::m128;
use crate::backend::nonce_block;
use crate::traits::{Aead, AeadGather, ct};

const TAG_SIZE: usize = 16;
const NONCE_SIZE: usize = Nonce96::LENGTH;

/// Maximum plaintext length per NIST SP 800-38D: 2^39 - 256 bits = 2^36 - 32 bytes.
/// In practice the portable CTR uses a 32-bit counter, limiting to (2^32 - 2) blocks.
const MAX_PLAINTEXT_LEN: u64 = ((1u64 << 32).strict_sub(2)).strict_mul(16); // ~64 GiB

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
const X86_AESNI_GCM_MIN_LEN: usize = 64;

/// The shortest message for the Arm64 batch kernels. Below it, one pass over the blocks is faster than
/// their additional calls.
#[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")))]
const AARCH64_BULK_MIN_LEN: usize = 256;

/// The AES-GCM state of one key: its AES schedule, the GHASH key powers, and the selected backend.
struct Gcm<const N: usize> {
  /// Pre-expanded AES round keys.
  ek: AesEncKey<N>,
  /// Precomputed H powers [H^8, H^7, ..., H] in the POLYVAL domain for 8-block GHASH windows.
  #[cfg(not(any(
    all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")),
    all(target_arch = "x86_64", target_feature = "sse2")
  )))]
  h_powers_rev_8: [u128; 8],
  /// Reversed H powers; every GHASH window is a suffix of this table. Construction computes the
  /// short-message windows, and the first long message computes the wide ones.
  #[cfg(any(
    all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")),
    all(target_arch = "x86_64", target_feature = "sse2")
  ))]
  powers: polyval::GcmPowers,
  backend: AeadBackend,
}

impl<const N: usize> Gcm<N>
where
  AesEncKey<N>: AesKey,
{
  // The wrapper's `Aead::new` holds this body, as the per-key-size constructor did.
  #[inline(always)]
  fn new(key: &<AesEncKey<N> as AesKey>::Bytes, primitive: AeadPrimitive) -> Self {
    let mut slot = core::mem::MaybeUninit::uninit();
    Self::init(&mut slot, key, primitive);
    // SAFETY: `init` initialized every field of the slot.
    unsafe { slot.assume_init() }
  }

  /// Initialize `slot` for `key`.
  ///
  /// Out of line, so the caller's storage receives the key schedule and the GHASH powers
  /// directly instead of a copy of a context that was built on this frame.
  #[inline(never)]
  fn init(slot: &mut core::mem::MaybeUninit<Self>, key: &<AesEncKey<N> as AesKey>::Bytes, primitive: AeadPrimitive) {
    let this = slot.as_mut_ptr();
    // SAFETY: in-place initialization because:
    // 1. `this` is the exclusively borrowed slot, and each field is written once below.
    // 2. Each reference to an unwritten field has a `MaybeUninit` type.
    unsafe {
      (&raw mut (*this).backend).write(select_backend(
        primitive,
        crate::platform::Arch::current(),
        crate::platform::caps(),
      ));
      // The table is written where it stays, and every GHASH window is a suffix of it.
      AesEncKey::expand_gcm(&mut *(&raw mut (*this).ek).cast(), key, |h_polyval| {
        cfg_select! {
          any(
            all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")),
            all(target_arch = "x86_64", target_feature = "sse2")
          ) => {
            polyval::GcmPowers::init(&mut *(&raw mut (*this).powers).cast(), h_polyval);
          }
          _ => {
            polyval::precompute_powers_rev::<8>(h_polyval, &mut *(&raw mut (*this).h_powers_rev_8).cast());
          }
        }
      });
    }
  }

  // The smaller GHASH windows are suffixes of each target's one table.
  #[inline]
  fn h_powers_4(&self) -> &[u128; 4] {
    cfg_select! {
      any(
        all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")),
        all(target_arch = "x86_64", target_feature = "sse2")
      ) => self.powers.window::<4>(),
      _ => &self.h_powers_rev_8.as_chunks::<4>().0[1],
    }
  }

  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[inline]
  fn x86_gcm_tables(&self) -> super::aes::X86GcmTables<'_> {
    super::aes::X86GcmTables {
      h_polyval: self.h_powers_4()[3],
      h_powers_rev: self.h_powers_4(),
      h_powers_rev_16: self.powers.window::<16>(),
      #[cfg(any(target_os = "linux", target_os = "windows"))]
      powers: &self.powers,
    }
  }

  /// The AES-CE schedule and the GHASH tables of the Arm64 kernels, or `None` when another backend
  /// serves the key.
  #[cfg(target_arch = "aarch64")]
  #[inline]
  fn aarch64_keys(&self) -> Option<Aarch64Keys<'_, N>> {
    matches!(
      self.backend,
      AeadBackend::Aarch64AesPmull | AeadBackend::Aarch64Sve2AesPmull
    )
    .then_some(())?;
    Some(Aarch64Keys {
      schedule: self.ek.aarch64_schedule()?,
      tables: super::aes::Aarch64GcmTables {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        h_powers_rev_8: self.powers.window::<8>(),
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        h_powers_rev_8: &self.h_powers_rev_8,
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        powers: &self.powers,
      },
    })
  }

  /// Compute the GCM authentication tag.
  ///
  /// tag = AES(K, J0) XOR GHASH(H, AAD, ciphertext)
  ///
  /// GHASH processes: padded AAD || padded ciphertext || length block,
  /// where the length block is [len(A) in bits as u64 BE || len(C) in bits as u64 BE].
  #[inline]
  fn compute_tag(&self, j0: &[u8; 16], aad: &[u8], ciphertext: &[u8]) -> Result<[u8; TAG_SIZE], LengthOverflow> {
    let h_powers_rev = self.h_powers_4();
    let h_polyval = h_powers_rev[3];
    let length_block = super::AeadByteLengths::try_new_bit_lengths(aad.len(), ciphertext.len())?.to_be_bits_block();
    let mut acc = GhashAccumulator(0);

    #[cfg(target_arch = "riscv64")]
    if polyval::clmul128_reduce_is_portable() {
      acc.0 = super::ghash::ghash_transcript_portable(h_powers_rev, aad, ciphertext, u128::from_be_bytes(length_block));
      return Ok(self.encrypt_j0_tag(j0, acc.0));
    }

    acc.0 = ghash_update_padded(acc.0, h_polyval, aad);
    acc.0 = ghash_update_padded(acc.0, h_polyval, ciphertext);
    acc.0 ^= u128::from_be_bytes(length_block);
    acc.0 = polyval::clmul128_reduce(acc.0, h_polyval);

    Ok(self.encrypt_j0_tag(j0, acc.0))
  }

  /// Compute the GCM authentication tag using 4-block wide GHASH.
  ///
  /// Same semantics as `compute_tag` but processes AAD and ciphertext in
  /// 4-block (64-byte) chunks via `accumulate_4blocks`.
  #[inline]
  fn compute_tag_wide(&self, j0: &[u8; 16], aad: &[u8], ciphertext: &[u8]) -> Result<[u8; TAG_SIZE], LengthOverflow> {
    let h_powers_rev = self.h_powers_4();
    let h_polyval = h_powers_rev[3];
    let mut acc = GhashAccumulator(0);
    acc.0 = ghash_update_padded_wide(acc.0, h_polyval, h_powers_rev, aad);
    acc.0 = ghash_update_padded_wide(acc.0, h_polyval, h_powers_rev, ciphertext);

    // Length block.
    let length_block = super::AeadByteLengths::try_new_bit_lengths(aad.len(), ciphertext.len())?.to_be_bits_block();
    acc.0 ^= u128::from_be_bytes(length_block);
    acc.0 = polyval::clmul128_reduce(acc.0, h_polyval);

    Ok(self.encrypt_j0_tag(j0, acc.0))
  }

  #[inline(always)]
  fn encrypt_j0_tag(&self, j0: &[u8; 16], acc: u128) -> [u8; TAG_SIZE] {
    let mut encrypted_j0 = *j0;
    self.ek.encrypt_block(&mut encrypted_j0);
    let tag = (acc ^ u128::from_be_bytes(encrypted_j0)).to_be_bytes();
    ct::zeroize(&mut encrypted_j0);
    tag
  }

  #[inline]
  fn should_use_wide_ghash(&self, aad_len: usize, ciphertext_len: usize) -> bool {
    const MIN_WIDE_INPUT: usize = 64;

    if aad_len < MIN_WIDE_INPUT && ciphertext_len < MIN_WIDE_INPUT {
      return false;
    }

    match self.backend {
      AeadBackend::X86VaesVpclmul
      | AeadBackend::X86AesniPclmul
      | AeadBackend::Aarch64AesPmull
      | AeadBackend::Aarch64Sve2AesPmull
      | AeadBackend::Power8Crypto => true,
      AeadBackend::S390xMsa => crate::platform::caps().has(crate::platform::caps::s390x::VECTOR),
      _ => false,
    }
  }

  /// Check an expected tag against the received one; on a mismatch, clear `buffer`.
  #[inline(always)]
  fn verify(expected: &[u8; TAG_SIZE], tag: &[u8; TAG_SIZE], buffer: &mut [u8]) -> Result<(), OpenError> {
    if !ct::fixed_eq(expected, tag).declassify() {
      ct::zeroize(buffer);
      return Err(OpenError::verification());
    }
    Ok(())
  }

  // The wrapper's `Aead` method holds this body, as the per-key-size method did.
  #[inline(always)]
  fn seal(&self, nonce: &Nonce96, aad: &[u8], buffer: &mut [u8]) -> Result<[u8; TAG_SIZE], SealError> {
    super::seal_bounded_length_as_u64(buffer.len(), MAX_PLAINTEXT_LEN)?;
    let length_block = super::seal_bit_lengths(aad.len(), buffer.len())?.to_be_bits_block();
    #[cfg(not(any(
      all(target_arch = "x86_64", target_feature = "sse2"),
      target_arch = "aarch64",
      all(target_arch = "powerpc64", not(feature = "portable-only"))
    )))]
    let _ = length_block;

    // VAES path: the widest batch kernels, then one pass over the final
    // blocks that also computes the tag.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if self.backend == AeadBackend::X86VaesVpclmul {
      let tables = self.x86_gcm_tables();
      // SAFETY: the selected backend establishes VPCLMULQDQ and its AVX-512 prerequisites.
      let acc =
        GhashAccumulator(unsafe { ghash_update_padded_wide_x86(0, tables.h_polyval, tables.h_powers_rev, aad) });
      let data = buffer.as_mut_ptr();
      // SAFETY: X86VaesVpclmul establishes AES, SSE2, SSSE3, AVX-512F/VL/BW/DQ,
      // VAES, VPCLMULQDQ, and PCLMULQDQ. `buffer` is readable and writable for
      // its validated length and is sealed in place.
      if let Some(tag) = unsafe {
        self.ek.gcm_seal_x86(
          m128(nonce_block(nonce.as_bytes(), 1u32.swap_bytes())),
          2,
          acc.0,
          data,
          buffer.len(),
          &[],
          data,
          m128(u128::from_le_bytes(length_block)),
          tables,
        )
      } {
        return Ok(tag);
      }
    }

    #[cfg(target_arch = "aarch64")]
    if let Some(keys) = self.aarch64_keys() {
      let mut state = MessageState::new(0);
      keys.crypt::<false>(nonce, &mut state, aad, buffer, Some(&length_block));
      return Ok(state.acc.0.to_be_bytes());
    }

    let j0 = counter_block(nonce, 1);
    let ctr_block = counter_block(nonce, 2);

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if self.backend == AeadBackend::X86AesniPclmul && buffer.len() >= X86_AESNI_GCM_MIN_LEN {
      let h_polyval = self.h_powers_4()[3];
      let mut acc = GhashAccumulator(ghash_update_padded_wide(0, h_polyval, self.h_powers_4(), aad));
      // SAFETY: fused x86 AES-NI/PCLMUL sealing because:
      // 1. Backend resolution selected X86AesniPclmul only after CPUID confirmed AES-NI, PCLMULQDQ, and
      //    SSSE3.
      // 2. The helper encrypts `buffer` in place and folds ciphertext into GHASH.
      acc.0 = unsafe {
        self
          .ek
          .ctr32_encrypt_be_aesni_pclmul_ghash(&ctr_block, buffer, acc.0, h_polyval, self.h_powers_4())
      };
      acc.0 ^= u128::from_be_bytes(length_block);
      // SAFETY: x86 GHASH final multiply because the selected backend establishes PCLMULQDQ.
      acc.0 = unsafe { polyval::x86_clmul128_reduce_inline(acc.0, h_polyval) };
      return Ok(self.encrypt_j0_tag(&j0, acc.0));
    }

    #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
    if self.backend == AeadBackend::Power8Crypto {
      // SAFETY: backend resolution selected `Power8Crypto` only after runtime detection confirmed
      // POWER8 crypto; the helper leaves `buffer` unchanged when it declines the message shape.
      let short = unsafe {
        self
          .ek
          .gcm_short_ppc::<false>(&j0, aad, buffer, &length_block, self.h_powers_4())
      };
      if let Some(tag) = short {
        return Ok(tag);
      }
      let h_polyval = self.h_powers_4()[3];
      // SAFETY: POWER8 GHASH AAD path because:
      // 1. Backend resolution selected `Power8Crypto` only after runtime detection confirmed POWER8
      //    crypto.
      // 2. `aad` is a valid byte slice; padding is handled inside the helper.
      let mut acc = GhashAccumulator(unsafe { ghash_update_padded_wide_ppc(0, h_polyval, self.h_powers_4(), aad) });
      // SAFETY: fused POWER AES-GCM sealing because:
      // 1. Backend resolution selected `Power8Crypto` only after runtime detection confirmed POWER8
      //    crypto.
      // 2. The helper encrypts `buffer` in place and folds ciphertext into GHASH.
      acc.0 = unsafe {
        self.ek.ctr32_encrypt_be_ppc_ghash(
          &ctr_block,
          buffer,
          acc.0,
          h_polyval,
          self.h_powers_4(),
          &self.h_powers_rev_8,
        )
      };
      acc.0 ^= u128::from_be_bytes(length_block);
      // SAFETY: POWER8 carryless multiply because backend resolution confirmed POWER8 crypto.
      acc.0 = unsafe { polyval::ppc_clmul128_reduce_inline(acc.0, h_polyval) };
      return Ok(self.encrypt_j0_tag(&j0, acc.0));
    }

    // Scalar path: single-block AES-NI/CE/portable + single-block GHASH.
    self.ek.ctr32_encrypt_be(&ctr_block, buffer);
    let tag = if self.should_use_wide_ghash(aad.len(), buffer.len()) {
      self.compute_tag_wide(&j0, aad, buffer)
    } else {
      self.compute_tag(&j0, aad, buffer)
    };
    tag.map_err(|_| SealError::too_large())
  }

  // The wrapper's `Aead` method holds this body, as the per-key-size method did.
  #[inline(always)]
  fn open(&self, nonce: &Nonce96, aad: &[u8], buffer: &mut [u8], tag: &[u8; TAG_SIZE]) -> Result<(), OpenError> {
    super::open_bounded_length_as_u64(buffer.len(), MAX_PLAINTEXT_LEN)?;
    let length_block = super::open_bit_lengths(aad.len(), buffer.len())?.to_be_bits_block();
    #[cfg(not(any(
      all(target_arch = "x86_64", target_feature = "sse2"),
      target_arch = "aarch64",
      all(target_arch = "powerpc64", not(feature = "portable-only"))
    )))]
    let _ = length_block;

    // VAES path: the widest batch kernels, then one pass over the final
    // blocks whose plaintext is written only after the tag check.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if self.backend == AeadBackend::X86VaesVpclmul {
      let tables = self.x86_gcm_tables();
      // SAFETY: the selected backend establishes VPCLMULQDQ and its AVX-512 prerequisites.
      let acc =
        GhashAccumulator(unsafe { ghash_update_padded_wide_x86(0, tables.h_polyval, tables.h_powers_rev, aad) });
      // SAFETY: X86VaesVpclmul establishes every kernel feature. `buffer` is
      // readable and writable for its validated length.
      if let Some(matched) = unsafe {
        self.ek.gcm_open_x86(
          m128(nonce_block(nonce.as_bytes(), 1u32.swap_bytes())),
          2,
          acc.0,
          buffer.as_mut_ptr(),
          buffer.len(),
          m128(u128::from_le_bytes(length_block)),
          tables,
          tag,
        )
      } {
        // The kernels zeroed `buffer` on a mismatch.
        return if matched {
          Ok(())
        } else {
          Err(OpenError::verification())
        };
      }
    }

    #[cfg(target_arch = "aarch64")]
    if let Some(keys) = self.aarch64_keys() {
      let mut state = MessageState::new(0);
      keys.crypt::<true>(nonce, &mut state, aad, buffer, Some(&length_block));
      return Self::verify(&state.acc.0.to_be_bytes(), tag, buffer);
    }

    let j0 = counter_block(nonce, 1);
    let ctr_block = counter_block(nonce, 2);

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if self.backend == AeadBackend::X86AesniPclmul && buffer.len() >= X86_AESNI_GCM_MIN_LEN {
      let h_polyval = self.h_powers_4()[3];
      let mut acc = GhashAccumulator(ghash_update_padded_wide(0, h_polyval, self.h_powers_4(), aad));
      // SAFETY: fused x86 AES-NI/PCLMUL open because:
      // 1. Backend resolution selected X86AesniPclmul only after CPUID confirmed AES-NI, PCLMULQDQ, and
      //    SSSE3.
      // 2. The helper GHASHes ciphertext before decrypting each chunk in place.
      acc.0 = unsafe {
        self
          .ek
          .ctr32_decrypt_be_aesni_pclmul_ghash(&ctr_block, buffer, acc.0, h_polyval, self.h_powers_4())
      };
      acc.0 ^= u128::from_be_bytes(length_block);
      // SAFETY: x86 GHASH final multiply because the selected backend establishes PCLMULQDQ.
      acc.0 = unsafe { polyval::x86_clmul128_reduce_inline(acc.0, h_polyval) };
      return Self::verify(&self.encrypt_j0_tag(&j0, acc.0), tag, buffer);
    }

    #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
    if self.backend == AeadBackend::Power8Crypto {
      // SAFETY: backend resolution selected `Power8Crypto` only after runtime detection confirmed
      // POWER8 crypto; the helper leaves `buffer` unchanged when it declines the message shape.
      let short = unsafe {
        self
          .ek
          .gcm_short_ppc::<true>(&j0, aad, buffer, &length_block, self.h_powers_4())
      };
      if let Some(expected) = short {
        return Self::verify(&expected, tag, buffer);
      }
      let h_polyval = self.h_powers_4()[3];
      // SAFETY: POWER8 GHASH AAD path because:
      // 1. Backend resolution selected `Power8Crypto` only after runtime detection confirmed POWER8
      //    crypto.
      // 2. `aad` is a valid byte slice; padding is handled inside the helper.
      let mut acc = GhashAccumulator(unsafe { ghash_update_padded_wide_ppc(0, h_polyval, self.h_powers_4(), aad) });
      // SAFETY: fused POWER AES-GCM open because:
      // 1. Backend resolution selected `Power8Crypto` only after runtime detection confirmed POWER8
      //    crypto.
      // 2. The helper GHASHes ciphertext before decrypting the valid buffer in place.
      acc.0 = unsafe {
        self.ek.ctr32_decrypt_be_ppc_ghash(
          &ctr_block,
          buffer,
          acc.0,
          h_polyval,
          self.h_powers_4(),
          &self.h_powers_rev_8,
        )
      };
      acc.0 ^= u128::from_be_bytes(length_block);
      // SAFETY: POWER8 carryless multiply because backend resolution confirmed POWER8 crypto.
      acc.0 = unsafe { polyval::ppc_clmul128_reduce_inline(acc.0, h_polyval) };
      return Self::verify(&self.encrypt_j0_tag(&j0, acc.0), tag, buffer);
    }

    // Scalar path: authenticate then decrypt.
    let expected = if self.should_use_wide_ghash(aad.len(), buffer.len()) {
      self.compute_tag_wide(&j0, aad, buffer)
    } else {
      self.compute_tag(&j0, aad, buffer)
    };
    Self::verify(&expected.map_err(|_| OpenError::too_large())?, tag, buffer)?;
    self.ek.ctr32_encrypt_be(&ctr_block, buffer);
    Ok(())
  }

  // The wrapper's `AeadGather` method holds this body.
  #[inline(always)]
  fn open_segments(
    &self,
    nonce: &Nonce96,
    aad: &[u8],
    segments: &mut [&mut [u8]],
    tag: &[u8; TAG_SIZE],
  ) -> Result<(), OpenError> {
    if let Some(buffer) = super::segments::contiguous(segments) {
      return self.open(nonce, aad, buffer, tag);
    }
    let len = super::segments::total_len(segments).ok_or_else(OpenError::too_large)?;
    super::open_bounded_length_as_u64(len, MAX_PLAINTEXT_LEN)?;
    let length_block = super::open_bit_lengths(aad.len(), len)?.to_be_bits_block();

    // VAES: the batch kernels open each segment's whole batches and AES-NI its
    // other whole blocks; the short kernel opens the rest and checks the tag.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if self.backend == AeadBackend::X86VaesVpclmul {
      let j0 = m128(nonce_block(nonce.as_bytes(), 1u32.swap_bytes()));
      let tables = self.x86_gcm_tables();
      // SAFETY: the selected backend establishes VPCLMULQDQ and its AVX-512 prerequisites.
      let state =
        MessageState::new(unsafe { ghash_update_padded_wide_x86(0, tables.h_polyval, tables.h_powers_rev, aad) });
      let matched = super::segments::open::<16, _>(
        segments,
        len,
        state,
        |state, data| {
          cfg_select! {
            any(target_os = "linux", target_os = "windows") => {
              // SAFETY: X86VaesVpclmul establishes every kernel feature, and `data` is
              // an exclusive range whose counters the validated length bounds.
              let done = unsafe {
                self.ek.gcm_open_bulk_x86(
                  j0,
                  state.counter,
                  data.as_mut_ptr(),
                  data.len(),
                  &mut state.acc.0,
                  tables,
                )
              }
              .unwrap_or(0);
            }
            _ => {
              let done = 0;
            }
          }
          state.advance(done);
          let rest = &mut data[done..];
          // SAFETY: X86VaesVpclmul establishes AES-NI, PCLMULQDQ, SSE2, and SSSE3.
          state.acc.0 = unsafe {
            self.ek.ctr32_decrypt_be_aesni_pclmul_ghash(
              &counter_block(nonce, state.counter),
              rest,
              state.acc.0,
              tables.h_polyval,
              tables.h_powers_rev,
            )
          };
          state.advance(rest.len());
        },
        |state, rest| {
          // SAFETY: X86VaesVpclmul establishes every kernel feature. `rest` is the
          // exclusive rest of the validated message, and `acc` covers everything before it.
          // This backend's key has the AES-NI schedule; as in the gather seal, a key
          // without it fails closed.
          unsafe {
            self.ek.gcm_open_x86(
              j0,
              state.counter,
              state.acc.0,
              rest.as_mut_ptr(),
              rest.len(),
              m128(u128::from_le_bytes(length_block)),
              tables,
              tag,
            )
          }
          .unwrap_or(false)
        },
      );
      return super::segments::verdict(segments, matched);
    }

    #[cfg(target_arch = "aarch64")]
    if let Some(keys) = self.aarch64_keys() {
      let mut state = MessageState::new(0);
      keys.crypt::<true>(nonce, &mut state, aad, &mut [], None);
      let matched = super::segments::open::<16, _>(
        segments,
        len,
        state,
        |state, data| keys.crypt::<true>(nonce, state, &[], data, None),
        |mut state, rest| {
          keys.crypt::<true>(nonce, &mut state, &[], rest, Some(&length_block));
          ct::fixed_eq(&state.acc.0.to_be_bytes(), tag).declassify()
        },
      );
      return super::segments::verdict(segments, matched);
    }

    let j0 = counter_block(nonce, 1);
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if self.backend == AeadBackend::X86AesniPclmul && len >= X86_AESNI_GCM_MIN_LEN {
      let h_polyval = self.h_powers_4()[3];
      let acc = ghash_update_padded_wide(0, h_polyval, self.h_powers_4(), aad);
      let matched = self.open_segments_fused(
        nonce,
        &j0,
        segments,
        len,
        &length_block,
        acc,
        tag,
        // SAFETY: backend resolution selected X86AesniPclmul after CPUID confirmed
        // AES-NI, PCLMULQDQ, and SSSE3.
        |acc, counter_block, data| unsafe {
          self
            .ek
            .ctr32_decrypt_be_aesni_pclmul_ghash(counter_block, data, acc, h_polyval, self.h_powers_4())
        },
        // SAFETY: the selected backend establishes PCLMULQDQ.
        |acc| unsafe { polyval::x86_clmul128_reduce_inline(acc, h_polyval) },
      );
      return super::segments::verdict(segments, matched);
    }

    #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
    if self.backend == AeadBackend::Power8Crypto {
      let h_polyval = self.h_powers_4()[3];
      // SAFETY: backend resolution selected `Power8Crypto` after runtime detection confirmed POWER8 crypto.
      let acc = unsafe { ghash_update_padded_wide_ppc(0, h_polyval, self.h_powers_4(), aad) };
      let matched = self.open_segments_fused(
        nonce,
        &j0,
        segments,
        len,
        &length_block,
        acc,
        tag,
        // SAFETY: backend resolution confirmed POWER8 crypto; the helper GHASHes
        // ciphertext before it decrypts the range in place.
        |acc, counter_block, data| unsafe {
          self.ek.ctr32_decrypt_be_ppc_ghash(
            counter_block,
            data,
            acc,
            h_polyval,
            self.h_powers_4(),
            &self.h_powers_rev_8,
          )
        },
        // SAFETY: backend resolution confirmed POWER8 crypto.
        |acc| unsafe { polyval::ppc_clmul128_reduce_inline(acc, h_polyval) },
      );
      return super::segments::verdict(segments, matched);
    }

    // GHASH, then CTR, over each range.
    let h_powers_rev = self.h_powers_4();
    let h_polyval = h_powers_rev[3];
    let wide = self.should_use_wide_ghash(aad.len(), len);
    let ghash = |acc, data: &[u8]| {
      if wide {
        ghash_update_padded_wide(acc, h_polyval, h_powers_rev, data)
      } else {
        ghash_update_padded(acc, h_polyval, data)
      }
    };
    let matched = self.open_segments_fused(
      nonce,
      &j0,
      segments,
      len,
      &length_block,
      ghash(0, aad),
      tag,
      |acc, counter_block, data| {
        let acc = ghash(acc, data);
        self.ek.ctr32_encrypt_be(counter_block, data);
        acc
      },
      |acc| polyval::clmul128_reduce(acc, h_polyval),
    );
    super::segments::verdict(segments, matched)
  }

  /// Open `segments` with `fold`, which GHASHes a contiguous ciphertext range
  /// and decrypts it in place from a counter block, and `reduce`, the final
  /// GHASH multiply. Returns whether the tag matched.
  #[expect(
    clippy::too_many_arguments,
    reason = "a message boundary: nonce, segments, lengths, GHASH state, tag, and kernels"
  )]
  #[inline(always)]
  fn open_segments_fused(
    &self,
    nonce: &Nonce96,
    j0: &[u8; 16],
    segments: &mut [&mut [u8]],
    len: usize,
    length_block: &[u8; 16],
    acc: u128,
    tag: &[u8; TAG_SIZE],
    fold: impl Fn(u128, &[u8; 16], &mut [u8]) -> u128,
    reduce: impl FnOnce(u128) -> u128,
  ) -> bool {
    super::segments::open::<16, _>(
      segments,
      len,
      MessageState::new(acc),
      |state, data| {
        state.acc.0 = fold(state.acc.0, &counter_block(nonce, state.counter), data);
        state.advance(data.len());
      },
      |mut state, rest| {
        state.acc.0 =
          fold(state.acc.0, &counter_block(nonce, state.counter), rest) ^ u128::from_be_bytes(*length_block);
        state.acc.0 = reduce(state.acc.0);
        ct::fixed_eq(&self.encrypt_j0_tag(j0, state.acc.0), tag).declassify()
      },
    )
  }

  /// Seal the `plaintext` slices into `out`. `seal` is the wrapper's in-place seal, which serves
  /// each backend without a gather path of its own.
  // The wrapper's `AeadGather` method holds this body, as the per-key-size method did.
  #[inline(always)]
  fn seal_gather<'input, 'output>(
    &self,
    nonce: &Nonce96,
    aad: &[u8],
    plaintext: impl IntoIterator<Item = &'input [u8]>,
    out: &'output mut [core::mem::MaybeUninit<u8>],
    seal: impl FnOnce(&Nonce96, &[u8], &mut [u8]) -> Option<[u8; TAG_SIZE]>,
  ) -> Option<([u8; TAG_SIZE], &'output mut [u8])> {
    let seal = |buffer: &mut [u8]| seal(nonce, aad, buffer);
    #[cfg(target_arch = "aarch64")]
    if let Some(keys) = self.aarch64_keys() {
      let length_block = super::seal_bit_lengths(aad.len(), out.len()).ok()?.to_be_bits_block();
      let mut state = MessageState::new(0);
      #[cfg(any(target_os = "macos", target_os = "linux"))]
      if out.len() >= AARCH64_BULK_MIN_LEN {
        keys.crypt::<false>(nonce, &mut state, aad, &mut [], None);
        return super::gather::seal::<128, _, _>(
          plaintext,
          out,
          state,
          // SAFETY: the driver passes ranges that are valid for `len` bytes and equal or disjoint.
          |state, input, output, len| unsafe { keys.batches::<false>(nonce, state, input, output, len) },
          |mut state, rest| {
            keys.crypt::<false>(nonce, &mut state, &[], rest, Some(&length_block));
            Some(state.acc.0.to_be_bytes())
          },
        );
      }
      return super::gather::seal_copied(plaintext, out, |message| {
        keys.crypt::<false>(nonce, &mut state, aad, message, Some(&length_block));
        Some(state.acc.0.to_be_bytes())
      });
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if self.backend == AeadBackend::X86VaesVpclmul && !out.is_empty() {
      let length_block = m128(u128::from_le_bytes(
        super::seal_bit_lengths(aad.len(), out.len()).ok()?.to_be_bits_block(),
      ));
      let j0 = m128(nonce_block(nonce.as_bytes(), 1u32.swap_bytes()));
      let tables = self.x86_gcm_tables();
      // SAFETY: the selected backend establishes VPCLMULQDQ and its AVX-512 prerequisites.
      let start =
        || MessageState::new(unsafe { ghash_update_padded_wide_x86(0, tables.h_polyval, tables.h_powers_rev, aad) });
      // A TLS record's payload and content type seal like one contiguous
      // message; other shapes take the general driver.
      return super::gather::short_tail(
        plaintext,
        out,
        |head, tail, dst| {
          // SAFETY: X86VaesVpclmul establishes every kernel feature. `head` and
          // `tail` are shared input, disjoint from the exclusive output, whose
          // length the driver checked against the validated message.
          unsafe {
            self.ek.gcm_seal_x86(
              j0,
              2,
              start().acc.0,
              head.as_ptr(),
              head.len(),
              tail,
              dst,
              length_block,
              tables,
            )
          }
        },
        |rest, out| {
          let finish = |state: MessageState, rest: &mut [u8]| {
            let data = rest.as_mut_ptr();
            // SAFETY: X86VaesVpclmul establishes every kernel feature. `rest` is the exclusive
            // rest of the validated message, and `acc` covers everything before it.
            unsafe {
              self.ek.gcm_seal_x86(
                j0,
                state.counter,
                state.acc.0,
                data,
                rest.len(),
                &[],
                data,
                length_block,
                tables,
              )
            }
          };
          #[cfg(any(target_os = "linux", target_os = "windows"))]
          if out.len() >= 256 * super::gather::CALL {
            return super::gather::seal::<256, _, _>(
              rest,
              out,
              start(),
              |state, input, output, len| {
                // SAFETY: X86VaesVpclmul establishes every kernel feature. The driver passes
                // ranges that are valid for `len` bytes and equal or disjoint, and the
                // validated message length bounds their counters.
                let done = unsafe {
                  self
                    .ek
                    .gcm_seal_bulk_x86(j0, state.counter, input, output, len, &mut state.acc.0, tables)
                }
                .unwrap_or(0);
                state.advance(done);
                done
              },
              finish,
            );
          }
          // The AAD hash follows the copies. Before them, it adds 7% to a 1 KiB message.
          super::gather::seal_copied(rest, out, |message| finish(start(), message))
        },
      );
    }
    super::gather::seal_copied(plaintext, out, seal)
  }
}

// The context stores the expanded key and the GHASH key powers, which are secret.
impl<const N: usize> Drop for Gcm<N> {
  fn drop(&mut self) {
    cfg_select! {
      any(
        all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")),
        all(target_arch = "x86_64", target_feature = "sse2")
      ) => {
        self.powers.clear();
      }
      _ => {
        ct::zeroize_words(&mut self.h_powers_rev_8);
      }
    }
    // The key schedule's own Drop clears `ek`.
  }
}

/// The GHASH state and the next block counter of a message that is sealed or opened in parts.
struct MessageState {
  acc: GhashAccumulator,
  counter: u32,
}

impl MessageState {
  /// The state before the first block: `acc` covers the AAD, and J0 holds counter 1.
  #[inline(always)]
  fn new(acc: u128) -> Self {
    Self {
      acc: GhashAccumulator(acc),
      counter: 2,
    }
  }

  /// Count the whole blocks of `len` processed bytes. GCM's inc32 is modulo 2^32,
  /// and the validated message length keeps every counter distinct.
  #[inline(always)]
  fn advance(&mut self, len: usize) {
    let blocks = u32::try_from(len.strict_div(16)).expect("validated GCM length fits the 32-bit counter");
    self.counter = self.counter.wrapping_add(blocks);
  }
}

/// What the Arm64 kernels need of one key, on a CPU with AES-CE and PMULL.
#[cfg(target_arch = "aarch64")]
struct Aarch64Keys<'a, const N: usize> {
  schedule: &'a super::aes::Aarch64Schedule<N>,
  tables: super::aes::Aarch64GcmTables<'a>,
}

#[cfg(target_arch = "aarch64")]
impl<const N: usize> Aarch64Keys<'_, N> {
  /// Seal or open the next `data` of a message in place, after its AAD. With the length block, `data`
  /// is the rest of the message, and the accumulator of `state` becomes the tag. Without it, `data` holds
  /// whole blocks.
  #[inline(always)]
  fn crypt<const OPEN: bool>(
    &self,
    nonce: &Nonce96,
    state: &mut MessageState,
    aad: &[u8],
    data: &mut [u8],
    lengths: Option<&[u8; 16]>,
  ) {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    let (aad, done) = if data.len() >= AARCH64_BULK_MIN_LEN {
      (&[][..], self.bulk::<OPEN>(nonce, state, aad, data))
    } else {
      (aad, 0)
    };
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    let done = 0;
    let counter_block = counter_block(nonce, state.counter);
    // SAFETY: `Gcm::aarch64_keys` makes this value only for a backend with AES-CE and PMULL.
    unsafe {
      super::aes::aarch64_gcm_pass::<N, OPEN>(
        self.schedule,
        self.tables.h_powers_rev_8,
        &counter_block,
        &mut state.acc.0,
        aad,
        data,
        done,
        lengths,
      );
    }
    if lengths.is_none() {
      state.advance(data.len().strict_sub(done));
    }
  }

  /// [`Self::crypt`] of the AAD and the whole 128-byte batches of `data`. Returns their length.
  ///
  /// Out of line, so that a short message does not pay for this frame.
  #[cfg(any(target_os = "macos", target_os = "linux"))]
  #[inline(never)]
  fn bulk<const OPEN: bool>(&self, nonce: &Nonce96, state: &mut MessageState, aad: &[u8], data: &mut [u8]) -> usize {
    self.crypt::<OPEN>(nonce, state, aad, &mut [], None);
    let start = data.as_mut_ptr();
    // SAFETY: `data` is valid for reads and writes of its length.
    unsafe { self.batches::<OPEN>(nonce, state, start, start, data.len()) }
  }

  /// Seal or open the whole 128-byte batches of `len` bytes from `input` into `output`. Returns their
  /// length.
  ///
  /// # Safety
  ///
  /// `input` is valid for `len` reads and `output` for `len` writes, and the two are equal or disjoint.
  #[cfg(any(target_os = "macos", target_os = "linux"))]
  #[inline(always)]
  unsafe fn batches<const OPEN: bool>(
    &self,
    nonce: &Nonce96,
    state: &mut MessageState,
    input: *const u8,
    output: *mut u8,
    len: usize,
  ) -> usize {
    let counter_block = counter_block(nonce, state.counter);
    // SAFETY: `Gcm::aarch64_keys` makes this value only for a backend with AES-CE and PMULL, and the
    // caller establishes both ranges.
    let done = unsafe {
      super::aes::aarch64_gcm_batches::<N, OPEN>(
        self.schedule,
        &self.tables,
        &counter_block,
        &mut state.acc.0,
        input,
        output,
        len,
      )
    };
    state.advance(done);
    done
  }
}

/// The counter block IV || `counter` of a 96-bit IV. Block 1 is J0, and the message starts at
/// block 2 (NIST SP 800-38D, sections 7.1 and 7.2).
///
/// Each block comes from the nonce. A copy of a block that was just written waits until the
/// earlier stores drain.
#[inline(always)]
fn counter_block(nonce: &Nonce96, counter: u32) -> [u8; 16] {
  nonce_block(nonce.as_bytes(), counter.swap_bytes()).to_le_bytes()
}

/// Define one public AES-GCM type over [`Gcm`], with its key and tag types.
macro_rules! define_aes_gcm {
  (
    $(#[$summary:meta])*
    $name:ident($rounds:literal), $variant:literal,
    key: $key:ident($key_len:literal, $key_doc:literal),
    tag: $tag:ident($tag_doc:literal)
  ) => {
    define_aead_key_type!($key, $key_len, $key_doc);

    define_aead_tag_type!($tag, TAG_SIZE, $tag_doc);

    $(#[$summary])*
    ///
    /// # Nonce Uniqueness
    ///
    /// **A nonce must never be reused with the same key.** Nonce reuse under
    /// AES-GCM is catastrophic: it leaks the GHASH authentication key,
    /// enabling both plaintext recovery (via crib-dragging) and universal
    /// forgery of future messages. There is no recovery — the key must be
    /// discarded.
    ///
    /// Choose one nonce construction per key. For random nonces, limit all senders together to 2^32 encryptions per key.
    /// See [NIST SP 800-38D, sections 8.2 and 8.3](https://nvlpubs.nist.gov/nistpubs/legacy/sp/nistspecialpublication800-38d.pdf#page=27).
    ///
    /// - [`crate::aead::NonceCounter`] issues deterministic nonces with a 32-bit prefix.
    ///   This crate's deterministic profile limits each key to 2^48 invocations.
    ///   Each counter enforces the limit for one stream.
    /// - [`Aes256GcmSiv`](crate::Aes256GcmSiv) — nonce-misuse resistant (degrades to deterministic
    ///   encryption on reuse, but never leaks the auth key).
    /// - `XChaCha20Poly1305` supports independent, uniformly random 192-bit nonces.
    ///   At 2^64 messages per key, the nonce collision probability is below 2^-65.
    ///   At 2^96 messages, it is about 39%.
    ///
    /// # Examples
    ///
    #[doc = concat!(
      "```\n",
      "# #[cfg(feature = \"os-entropy\")]\n",
      "# {\n",
      "use rscrypto::{Aead, ", stringify!($name), ", ", stringify!($key), "};\n\n",
      "let key = ", stringify!($key), "::from_bytes([0x42; ", stringify!($key_len), "]);\n",
      "let cipher = ", stringify!($name), "::new(&key);\n\n",
      "let mut buf = *b\"hello\";\n",
      "let (nonce, tag) = cipher.seal_random_in_place(b\"\", &mut buf)?;\n",
      "cipher.decrypt_in_place(&nonce, b\"\", &mut buf, &tag)?;\n",
      "assert_eq!(&buf, b\"hello\");\n",
      "# }\n",
      "# Ok::<(), Box<dyn std::error::Error>>(())\n",
      "```",
    )]
    ///
    /// Tampering is reported as an opaque verification failure.
    ///
    #[doc = concat!(
      "```\n",
      "# #[cfg(feature = \"os-entropy\")]\n",
      "# {\n",
      "use rscrypto::{Aead, ", stringify!($name), ", ", stringify!($key), ", aead::OpenError};\n\n",
      "let key = ", stringify!($key), "::from_bytes([0x42; ", stringify!($key_len), "]);\n",
      "let cipher = ", stringify!($name), "::new(&key);\n\n",
      "let mut sealed = [0u8; 5 + ", stringify!($name), "::TAG_SIZE];\n",
      "let nonce = cipher.seal_random(b\"\", b\"hello\", &mut sealed)?;\n",
      "sealed[0] ^= 1;\n\n",
      "let mut opened = [0u8; 5];\n",
      "assert_eq!(\n",
      "  cipher.decrypt(&nonce, b\"\", &sealed, &mut opened),\n",
      "  Err(OpenError::verification())\n",
      ");\n",
      "# }\n",
      "# Ok::<(), Box<dyn std::error::Error>>(())\n",
      "```",
    )]
    ///
    /// # Security
    ///
    /// On x86_64 (AES-NI), aarch64 (AES-CE), s390x (CPACF), POWER8, and RISC-V
    /// (Zkne / Zvkned), AES operations use dedicated hardware instructions. Without
    /// them, encryption runs the bitsliced fixslice source implementation, which has
    /// no secret-indexed lookup table and no multiplication. These source and ISA
    /// properties are necessary, not sufficient: generated-code timing claims are
    /// configuration- and release-evidence-bound; see `ct.toml`.
    pub struct $name {
      inner: Gcm<$rounds>,
    }

    impl fmt::Debug for $name {
      fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct(stringify!($name)).finish_non_exhaustive()
      }
    }

    impl $name {
      /// Key length in bytes.
      pub const KEY_SIZE: usize = $key_len;

      /// Nonce length in bytes.
      pub const NONCE_SIZE: usize = NONCE_SIZE;

      /// Tag length in bytes.
      pub const TAG_SIZE: usize = TAG_SIZE;

      #[doc = concat!("Construct a new ", $variant, " instance from `key`.")]
      #[inline]
      #[must_use]
      pub fn new(key: &$key) -> Self {
        <Self as Aead>::new(key)
      }

      /// Rebuild a typed tag from raw tag bytes.
      #[inline]
      pub fn tag_from_slice(bytes: &[u8]) -> Result<$tag, AeadBufferError> {
        <Self as Aead>::tag_from_slice(bytes)
      }

      /// Decrypt `buffer` in place and verify the detached authentication tag.
      #[inline]
      pub fn decrypt_in_place(&self, nonce: &Nonce96, aad: &[u8], buffer: &mut [u8], tag: &$tag) -> Result<(), OpenError> {
        <Self as Aead>::decrypt_in_place(self, nonce, aad, buffer, tag)
      }

      /// Decrypt a combined `ciphertext || tag` into `out`.
      #[inline]
      pub fn decrypt(
        &self,
        nonce: &Nonce96,
        aad: &[u8],
        ciphertext_and_tag: &[u8],
        out: &mut [u8],
      ) -> Result<(), OpenError> {
        <Self as Aead>::decrypt(self, nonce, aad, ciphertext_and_tag, out)
      }
    }

    impl crate::traits::RandomNonceAead for $name {}

    impl Aead for $name {
      const KEY_SIZE: usize = $key_len;
      const NONCE_SIZE: usize = NONCE_SIZE;
      const TAG_SIZE: usize = TAG_SIZE;

      type Key = $key;
      type Nonce = Nonce96;
      type Tag = $tag;

      fn new(key: &Self::Key) -> Self {
        Self {
          inner: Gcm::new(key.as_bytes(), AeadPrimitive::$name),
        }
      }

      fn tag_from_slice(bytes: &[u8]) -> Result<Self::Tag, AeadBufferError> {
        let tag: [u8; TAG_SIZE] = bytes.try_into().map_err(|_| AeadBufferError::new())?;
        Ok($tag::from_bytes(tag))
      }

      fn __encrypt_in_place_with_nonce(
        &self,
        nonce: &Self::Nonce,
        aad: &[u8],
        buffer: &mut [u8],
        _token: crate::traits::aead::SealToken,
      ) -> Result<Self::Tag, SealError> {
        self.inner.seal(nonce, aad, buffer).map($tag::from_bytes)
      }

      fn decrypt_in_place(
        &self,
        nonce: &Self::Nonce,
        aad: &[u8],
        buffer: &mut [u8],
        tag: &Self::Tag,
      ) -> Result<(), OpenError> {
        self.inner.open(nonce, aad, buffer, tag.as_bytes())
      }
    }

    impl AeadGather for $name {
      fn __validate_gather_lengths(aad_len: usize, plaintext_len: usize) -> Result<(), SealError> {
        super::seal_bounded_length_as_u64(plaintext_len, MAX_PLAINTEXT_LEN)?;
        super::seal_bit_lengths(aad_len, plaintext_len)?;
        Ok(())
      }

      fn __encrypt_gather_with_nonce<'input, 'output>(
        &self,
        nonce: &Self::Nonce,
        aad: &[u8],
        plaintext: impl IntoIterator<Item = &'input [u8]>,
        out: &'output mut [core::mem::MaybeUninit<u8>],
        token: crate::traits::aead::SealToken,
      ) -> Option<(Self::Tag, &'output mut [u8])> {
        let (tag, ciphertext) = self.inner.seal_gather(nonce, aad, plaintext, out, |nonce, aad, buffer| {
          let tag = self.__encrypt_in_place_with_nonce(nonce, aad, buffer, token).ok()?;
          Some(tag.to_bytes())
        })?;
        Some(($tag::from_bytes(tag), ciphertext))
      }

      fn decrypt_in_place_segments(
        &self,
        nonce: &Self::Nonce,
        aad: &[u8],
        segments: &mut [&mut [u8]],
        tag: &Self::Tag,
      ) -> Result<(), OpenError> {
        self.inner.open_segments(nonce, aad, segments, tag.as_bytes())
      }
    }
  };
}

define_aes_gcm! {
  /// AES-128-GCM AEAD (NIST SP 800-38D).
  ///
  /// The 128-bit-key counterpart of [`Aes256Gcm`](crate::Aes256Gcm), with the
  /// same nonce rules, 96-bit nonce, and combined and detached surfaces.
  Aes128Gcm(11), "AES-128-GCM",
  key: Aes128GcmKey(16, "AES-128-GCM secret key (16 bytes)."),
  tag: Aes128GcmTag("AES-128-GCM authentication tag (16 bytes).")
}

define_aes_gcm! {
  /// AES-256-GCM AEAD (NIST SP 800-38D).
  ///
  /// The standard TLS / interop workhorse.
  Aes256Gcm(15), "AES-256-GCM",
  key: Aes256GcmKey(32, "AES-256-GCM secret key (32 bytes)."),
  tag: Aes256GcmTag("AES-256-GCM authentication tag (16 bytes).")
}

// A context's power table has interior mutability on x86-64 and AArch64. Its auto traits are
// public API.
const _: () = {
  const fn shared<T: Send + Sync + core::panic::UnwindSafe + core::panic::RefUnwindSafe>() {}
  shared::<Aes128Gcm>();
  shared::<Aes256Gcm>();
};

#[cfg(test)]
mod tests {
  use super::*;
  use crate::aead::{
    expert::AeadWithNonce,
    test_vectors::{hex_vec, hex12, hex16, hex32},
  };

  #[track_caller]
  fn assert_vector<A: Aead<Nonce = Nonce96>>(
    cipher: &A,
    nonce: &str,
    aad: &str,
    plaintext: &str,
    sealed: &str,
    tag: &str,
  ) {
    let nonce = Nonce96::from_bytes(hex12(nonce));
    let aad = hex_vec(aad);
    let plaintext = hex_vec(plaintext);
    let mut buffer = plaintext.clone();
    let computed = cipher
      .encrypt_in_place(&nonce, &aad, &mut buffer)
      .expect("NIST AES-GCM vector must seal");
    assert_eq!(buffer, hex_vec(sealed), "ciphertext");
    assert_eq!(computed.as_ref(), hex16(tag), "tag");
    cipher
      .decrypt_in_place(&nonce, &aad, &mut buffer, &computed)
      .expect("NIST AES-GCM vector must open");
    assert_eq!(buffer, plaintext, "plaintext");
  }

  const PLAINTEXT_60: &str = "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39";
  const PLAINTEXT_64: &str = "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b391aafd255";
  const AAD_20: &str = "feedfacedeadbeeffeedfacedeadbeefabaddad2";
  const NONCE: &str = "cafebabefacedbaddecaf888";

  /// NIST SP 800-38D test cases 1 to 4.
  #[test]
  fn aes128gcm_nist_vectors() {
    let zero = Aes128Gcm::new(&Aes128GcmKey::from_bytes([0u8; 16]));
    assert_vector(
      &zero,
      "000000000000000000000000",
      "",
      "",
      "",
      "58e2fccefa7e3061367f1d57a4e7455a",
    );
    assert_vector(
      &zero,
      "000000000000000000000000",
      "",
      "00000000000000000000000000000000",
      "0388dace60b6a392f328c2b971b2fe78",
      "ab6e47d42cec13bdf53a67b21257bddf",
    );
    let cipher = Aes128Gcm::new(&Aes128GcmKey::from_bytes(hex16("feffe9928665731c6d6a8f9467308308")));
    assert_vector(
      &cipher,
      NONCE,
      "",
      PLAINTEXT_64,
      "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091473f5985",
      "4d5c2af327cd64a62cf35abd2ba6fab4",
    );
    assert_vector(
      &cipher,
      NONCE,
      AAD_20,
      PLAINTEXT_60,
      "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091",
      "5bc94fbc3221a5db94fae95ae7121a47",
    );
  }

  /// NIST SP 800-38D test cases 13 to 16.
  #[test]
  fn aes256gcm_nist_vectors() {
    let zero = Aes256Gcm::new(&Aes256GcmKey::from_bytes([0u8; 32]));
    assert_vector(
      &zero,
      "000000000000000000000000",
      "",
      "",
      "",
      "530f8afbc74536b9a963b4f1c4cb738b",
    );
    assert_vector(
      &zero,
      "000000000000000000000000",
      "",
      "00000000000000000000000000000000",
      "cea7403d4d606b6e074ec5d3baf39d18",
      "d0d1c8a799996bf0265b98b5d48ab919",
    );
    let cipher = Aes256Gcm::new(&Aes256GcmKey::from_bytes(hex32(
      "feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308",
    )));
    assert_vector(
      &cipher,
      NONCE,
      "",
      PLAINTEXT_64,
      "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662898015ad",
      "b094dac5d93471bdec1a502270e3cc6c",
    );
    assert_vector(
      &cipher,
      NONCE,
      AAD_20,
      PLAINTEXT_60,
      "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662",
      "76fc6ece0f4e1768cddf8853bb2d551b",
    );
  }

  #[track_caller]
  fn assert_rejects_wrong_nonce_and_tag_length<A: Aead<Nonce = Nonce96>>(cipher: &A) {
    let nonce = Nonce96::from_bytes([0x07; 12]);
    let mut buffer = *b"hello gcm";
    let tag = cipher
      .encrypt_in_place(&nonce, b"aad", &mut buffer)
      .expect("AES-GCM fixture must seal");
    assert_eq!(
      cipher.decrypt_in_place(&Nonce96::from_bytes([0x08; 12]), b"aad", &mut buffer, &tag),
      Err(OpenError::verification())
    );

    for len in [0, 15, 17] {
      assert_eq!(A::tag_from_slice(&[0u8; 17][..len]).err(), Some(AeadBufferError::new()));
    }
    let tag = A::tag_from_slice(&[0x5a; TAG_SIZE]).expect("a 16-byte AES-GCM tag must be accepted");
    assert_eq!(tag.as_ref(), [0x5a; TAG_SIZE]);
  }

  #[test]
  fn rejects_wrong_nonce_and_tag_length() {
    assert_rejects_wrong_nonce_and_tag_length(&Aes128Gcm::new(&Aes128GcmKey::from_bytes([0x42; 16])));
    assert_rejects_wrong_nonce_and_tag_length(&Aes256Gcm::new(&Aes256GcmKey::from_bytes([0x42; 32])));
  }
}

#[cfg(all(
  test,
  feature = "full",
  feature = "parallel",
  feature = "os-entropy",
  any(unix, windows),
  not(miri)
))]
pub(crate) mod ct_tests;
