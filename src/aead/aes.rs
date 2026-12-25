//! Portable table-free AES block-cipher core with hardware dispatch.
//!
//! This module provides AES-128 and AES-256 key expansion and single-block
//! encryption for use by AES-based AEAD constructions (GCM, GCM-SIV). The Rust
//! source uses fixed operation schedules and no secret-indexed table lookups;
//! generated-code timing claims remain bound to `ct.toml` release evidence.
//!
//! The hardware path (AES-NI, AES-CE, CPACF, POWER8 crypto, or RISC-V scalar or
//! vector AES) is selected at key-expansion time, and each hardware backend
//! expands the key with its own instructions. Every other target runs the
//! table-free bitsliced fixslice cipher.

/// AES block size in bytes.
pub(crate) const BLOCK_SIZE: usize = 16;

/// AES-256 key size in bytes.
pub(crate) const KEY_SIZE: usize = 32;

/// AES-128 key size in bytes.
pub(crate) const KEY_SIZE_128: usize = 16;

// x86_64 AES-NI backend

#[cfg(target_arch = "aarch64")]
#[path = "aes/aarch64_ce.rs"]
mod ce;
#[cfg(all(
  target_arch = "aarch64",
  feature = "aes-gcm",
  any(target_os = "macos", target_os = "linux")
))]
pub(super) use ce::gcm_batches as aarch64_gcm_batches;
#[cfg(all(target_arch = "aarch64", feature = "aes-gcm"))]
pub(super) use ce::{CeRoundKeys as Aarch64Schedule, gcm_pass as aarch64_gcm_pass};
#[cfg(all(target_arch = "aarch64", feature = "aes-gcm-siv"))]
pub(super) use ce::{
  encrypt_block_core as aarch64_encrypt_block, encrypt_ctr32_le_xor_4blocks_core as aarch64_ctr32_le_xor_4blocks,
  encrypt_ctr32_le_xor_8blocks_core as aarch64_ctr32_le_xor_8blocks, expand_key as aarch64_expand_key,
  gcmsiv_derive_keys as aarch64_gcmsiv_derive_keys,
};
#[cfg(feature = "aes-gcm")]
#[path = "aes/inverse.rs"]
mod inverse;
#[cfg(feature = "aes-gcm")]
pub(crate) use inverse::{Aes128DecKey, aes128_decrypt_block, aes128_expand_decrypt_key};
#[path = "aes/fixslice64.rs"]
mod fixslice64;
#[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
#[path = "aes/s390x_km.rs"]
mod km;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[path = "aes/x86_64_ni.rs"]
mod ni;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm"))]
pub(super) use ni::{NiRoundKeys as X86Schedule, gcm_pass as x86_gcm_pass};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm-siv"))]
pub(super) use ni::{
  ctr32_le_xor as x86_ctr32_le_xor_aesni, encrypt_state as x86_encrypt_state, expand_key as x86_expand_key,
  gcmsiv_derive_keys as x86_gcmsiv_derive_keys, gcmsiv_derive_keys_aesni as x86_gcmsiv_derive_keys_aesni,
};
#[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
#[path = "aes/powerpc64_ppc.rs"]
mod ppc;
#[cfg(all(target_arch = "powerpc64", not(feature = "portable-only"), feature = "aes-gcm"))]
pub(super) use ppc::PpcRoundKeys as PpcSchedule;
#[cfg(all(target_arch = "powerpc64", not(feature = "portable-only"), feature = "aes-gcm-siv"))]
pub(super) use ppc::{
  encrypt_4blocks_core as ppc_encrypt_4blocks, encrypt_block_core as ppc_encrypt_block, expand_key as ppc_expand_key,
};
#[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
#[path = "aes/riscv64_aes.rs"]
mod rv_aes;
#[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
#[path = "aes/riscv64_scalar_aes.rs"]
mod rv_scalar_aes;
#[cfg(all(
  all(target_arch = "x86_64", target_feature = "sse2"),
  any(target_os = "linux", target_os = "windows"),
  any(feature = "aes-gcm", feature = "aes-gcm-siv")
))]
#[path = "aes/x86_64/asm.rs"]
mod x86_64_asm;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm"))]
#[path = "aes/x86_64_short.rs"]
mod x86_short;

/// Linux messages longer than this take the assembly batch kernels for their
/// whole 256-byte batches; shorter ones run the intrinsic passes alone, without
/// the kernels' table setup.
#[cfg(all(
  target_arch = "x86_64",
  target_feature = "sse2",
  any(target_os = "linux", target_os = "windows"),
  feature = "aes-gcm"
))]
const X86_GCM_BATCH_MIN: usize = 512;

/// One Linux VAES-512 seal or open kernel.
#[cfg(all(
  target_arch = "x86_64",
  target_feature = "sse2",
  any(target_os = "linux", target_os = "windows"),
  feature = "aes-gcm"
))]
type X86GcmKernel =
  unsafe extern "sysv64" fn(*const u8, *const u8, *mut u8, usize, *const u128, *mut x86_64_asm::AesGcmX86State);

/// The Linux VAES-512 seal or open kernels of one key size, by batch width.
/// They are constants, so each batch calls its kernel directly.
#[cfg(all(
  target_arch = "x86_64",
  target_feature = "sse2",
  any(target_os = "linux", target_os = "windows"),
  feature = "aes-gcm"
))]
trait X86GcmKernels {
  const X16: X86GcmKernel;
  const X64: X86GcmKernel;
  const X128: X86GcmKernel;
}

/// Pick the AES-128 or the AES-256 item, as the round-key count `N` selects.
#[cfg(all(
  target_arch = "x86_64",
  target_feature = "sse2",
  any(target_os = "linux", target_os = "windows"),
  feature = "aes-gcm"
))]
const fn by_key_size<const N: usize, T: Copy>(aes128: T, aes256: T) -> T {
  assert!(N == 11 || N == 15, "an AES-128 or AES-256 schedule");
  if N == 11 { aes128 } else { aes256 }
}

/// The VAES-512 seal kernels of the key size with `N` round keys.
#[cfg(all(
  target_arch = "x86_64",
  target_feature = "sse2",
  any(target_os = "linux", target_os = "windows"),
  feature = "aes-gcm"
))]
struct X86Seal<const N: usize>;

#[cfg(all(
  target_arch = "x86_64",
  target_feature = "sse2",
  any(target_os = "linux", target_os = "windows"),
  feature = "aes-gcm"
))]
impl<const N: usize> X86GcmKernels for X86Seal<N> {
  const X16: X86GcmKernel = by_key_size::<N, X86GcmKernel>(
    x86_64_asm::rscrypto_aes128_gcm_seal_16x_vaes512_x86_64_sysv,
    x86_64_asm::rscrypto_aes256_gcm_seal_16x_vaes512_x86_64_sysv,
  );
  const X64: X86GcmKernel = by_key_size::<N, X86GcmKernel>(
    x86_64_asm::rscrypto_aes128_gcm_seal_64x_vaes512_x86_64_sysv,
    x86_64_asm::rscrypto_aes256_gcm_seal_64x_vaes512_x86_64_sysv,
  );
  const X128: X86GcmKernel = by_key_size::<N, X86GcmKernel>(
    x86_64_asm::rscrypto_aes128_gcm_seal_128x_vaes512_x86_64_sysv,
    x86_64_asm::rscrypto_aes256_gcm_seal_128x_vaes512_x86_64_sysv,
  );
}

/// The VAES-512 open kernels of the key size with `N` round keys.
#[cfg(all(
  target_arch = "x86_64",
  target_feature = "sse2",
  any(target_os = "linux", target_os = "windows"),
  feature = "aes-gcm"
))]
struct X86Open<const N: usize>;

#[cfg(all(
  target_arch = "x86_64",
  target_feature = "sse2",
  any(target_os = "linux", target_os = "windows"),
  feature = "aes-gcm"
))]
impl<const N: usize> X86GcmKernels for X86Open<N> {
  const X16: X86GcmKernel = by_key_size::<N, X86GcmKernel>(
    x86_64_asm::rscrypto_aes128_gcm_open_16x_vaes512_x86_64_sysv,
    x86_64_asm::rscrypto_aes256_gcm_open_16x_vaes512_x86_64_sysv,
  );
  const X64: X86GcmKernel = by_key_size::<N, X86GcmKernel>(
    x86_64_asm::rscrypto_aes128_gcm_open_64x_vaes512_x86_64_sysv,
    x86_64_asm::rscrypto_aes256_gcm_open_64x_vaes512_x86_64_sysv,
  );
  const X128: X86GcmKernel = by_key_size::<N, X86GcmKernel>(
    x86_64_asm::rscrypto_aes128_gcm_open_128x_vaes512_x86_64_sysv,
    x86_64_asm::rscrypto_aes256_gcm_open_128x_vaes512_x86_64_sysv,
  );
}

/// Process every whole 256-byte batch of `len` bytes from `input` into `output`
/// with the widest applicable kernels of `K`: 128-block batches over the 2048-byte
/// prefix of at least 4096 bytes, then 64- or 16-block batches. Returns the
/// bytes processed and folds their ciphertext into `acc`.
///
/// # Safety
/// The caller must establish AES, SSE2, AVX-512F/VL/BW/DQ, VAES, VPCLMULQDQ, and
/// PCLMULQDQ. `round_keys` addresses the key size's initialized AES-NI schedule,
/// `j0` holds the nonce, `input` is valid for `len` reads, `output`
/// for `len` writes, the two are equal or disjoint, and the message's counters
/// fit in 32 bits.
#[cfg(all(
  target_arch = "x86_64",
  target_feature = "sse2",
  any(target_os = "linux", target_os = "windows"),
  feature = "aes-gcm"
))]
#[expect(
  clippy::too_many_arguments,
  reason = "a kernel boundary: key, nonce, counter, GHASH state, ranges and tables"
)]
#[inline]
unsafe fn x86_gcm_bulk_asm<K: X86GcmKernels>(
  round_keys: *const u8,
  j0: core::arch::x86_64::__m128i,
  mut counter: u32,
  input: *const u8,
  output: *mut u8,
  len: usize,
  acc: &mut u128,
  tables: X86GcmTables<'_>,
) -> usize {
  let mut done = 0usize;
  loop {
    let rest = len.strict_sub(done);
    if rest < 256 {
      break;
    }
    let wide = rest.strict_sub(rest.strict_rem(2048));
    let batch_len = if wide >= 4096 { wide } else { rest };
    // SAFETY: the caller's contract covers the kernel features and the key,
    // counter, and range pointers. Bytes `done..done + batch_len` lie inside
    // both ranges. Each kernel receives its matching H-power table, processes
    // only whole batches, reports them, and restores its aligned scratch stack.
    let processed = unsafe {
      let mut state = x86_64_asm::AesGcmX86State::new(*acc, counter, input.add(done));
      let nonce = core::ptr::from_ref(&j0).cast();
      let out = output.add(done);
      let scratch = core::ptr::from_mut(&mut state);
      // Each width calls its kernel in its own branch; one call through a
      // selected kernel would be an indirect call. A window that another
      // thread is still computing selects the next narrower kernel, and no
      // window leaves the range to the caller.
      if wide >= 4096
        && let Some(powers) = tables.powers.batch_window::<128>()
      {
        (K::X128)(round_keys, nonce, out, batch_len, powers.as_ptr(), scratch);
      } else if rest >= 1024
        && let Some(powers) = tables.powers.batch_window::<64>()
      {
        (K::X64)(round_keys, nonce, out, batch_len, powers.as_ptr(), scratch);
      } else if let Some(powers) = tables.powers.batch_window::<32>() {
        (K::X16)(round_keys, nonce, out, batch_len, powers.as_ptr(), scratch);
      }
      *acc = state.acc();
      counter = state.ctr;
      state.processed
    };
    if processed == 0 || processed > batch_len {
      break;
    }
    done = done.strict_add(processed);
  }
  done
}

impl<const N: usize> AesEncKey<N> {
  /// Seal the rest of a message with the VAES kernels, from the block `counter`
  /// on: plaintext `src[..src_len]` followed by the short `tail`, ciphertext
  /// into `dst`. Returns the tag, or `None` when the key does not use the
  /// AES-NI schedule.
  ///
  /// # Safety
  /// The caller must establish AES, SSE2, SSSE3, AVX-512F/VL/BW/DQ, VAES,
  /// VPCLMULQDQ, and PCLMULQDQ. `src` is valid for `src_len` reads; `dst` is
  /// valid for writes of the rest of the message and either equals `src` or
  /// does not overlap it or the tail. The message is within GCM's length
  /// bound, `acc` is GHASH over the AAD and any ciphertext before `dst`, and
  /// `length_block` encodes both bit lengths of the whole message.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm"))]
  #[expect(
    clippy::too_many_arguments,
    reason = "a message boundary: key, nonce, GHASH state, ranges and tables"
  )]
  #[target_feature(enable = "aes,sse2,ssse3,avx512f,avx512vl,avx512bw,avx512dq,vaes,vpclmulqdq,pclmulqdq")]
  pub(crate) unsafe fn gcm_seal_x86(
    &self,
    j0: core::arch::x86_64::__m128i,
    counter: u32,
    acc: u128,
    src: *const u8,
    src_len: usize,
    tail: &[u8],
    dst: *mut u8,
    length_block: core::arch::x86_64::__m128i,
    tables: X86GcmTables<'_>,
  ) -> Option<[u8; BLOCK_SIZE]> {
    let KeyInner::X86AesNi(rk) = &self.inner else {
      return None;
    };
    cfg_select! {
      any(target_os = "linux", target_os = "windows") => {
        let (mut acc, mut done) = (acc, 0usize);
      }
      _ => {
        let done = 0usize;
      }
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if src_len.strict_add(tail.len()) > X86_GCM_BATCH_MIN {
      // SAFETY: the caller's contract covers the features and both ranges;
      // the batches cover only `src`, never the tail.
      done = unsafe { self.gcm_seal_bulk_x86(j0, counter, src, dst, src_len, &mut acc, tables) }?;
    }
    let first = u32::try_from(done.strict_div(BLOCK_SIZE)).ok()?.checked_add(counter)?;
    // SAFETY: the rest starts `done` bytes into both ranges.
    Some(unsafe {
      x86_short::seal::<N>(
        rk.round_keys(),
        j0,
        first,
        acc,
        src.add(done),
        src_len.strict_sub(done),
        tail,
        dst.add(done),
        length_block,
        tables.h_powers_rev_16,
      )
    })
  }

  /// Open the rest of a message in place with the VAES kernels: `data[..len]`
  /// from the block `counter` on, then the tag.
  ///
  /// Returns `None` when the key does not use the AES-NI schedule, and
  /// otherwise whether the tag matched. On a mismatch every byte of `data` is
  /// zero.
  ///
  /// # Safety
  /// The caller must establish the features of the seal function, `data`
  /// valid for `len` reads and writes within GCM's length bound, `acc` GHASH
  /// over the AAD and any ciphertext before `data`, and `length_block`
  /// encoding both bit lengths of the whole message.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm"))]
  #[expect(
    clippy::too_many_arguments,
    reason = "a message boundary: key, nonce, GHASH state, ranges and tables"
  )]
  #[target_feature(enable = "aes,sse2,ssse3,avx512f,avx512vl,avx512bw,avx512dq,vaes,vpclmulqdq,pclmulqdq")]
  pub(crate) unsafe fn gcm_open_x86(
    &self,
    j0: core::arch::x86_64::__m128i,
    counter: u32,
    acc: u128,
    data: *mut u8,
    len: usize,
    length_block: core::arch::x86_64::__m128i,
    tables: X86GcmTables<'_>,
    expected: &[u8; BLOCK_SIZE],
  ) -> Option<bool> {
    let KeyInner::X86AesNi(rk) = &self.inner else {
      return None;
    };
    cfg_select! {
      any(target_os = "linux", target_os = "windows") => {
        let (mut acc, mut done) = (acc, 0usize);
      }
      _ => {
        let done = 0usize;
      }
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if len > X86_GCM_BATCH_MIN {
      // SAFETY: the caller's contract covers the features and the range.
      done = unsafe { self.gcm_open_bulk_x86(j0, counter, data, len, &mut acc, tables) }?;
    }
    let first = u32::try_from(done.strict_div(BLOCK_SIZE)).ok()?.checked_add(counter)?;
    // SAFETY: the rest starts `done` bytes into `data`.
    let matched = unsafe {
      x86_short::open::<N>(
        rk.round_keys(),
        j0,
        first,
        acc,
        data.add(done),
        len.strict_sub(done),
        length_block,
        tables.h_powers_rev_16,
        expected,
      )
    };
    if !matched {
      // The short kernel zeroed its range; clear the opened batches before it.
      // SAFETY: `data` is valid for `done <= len` writes and no other borrow of it is live.
      crate::traits::ct::zeroize(unsafe { core::slice::from_raw_parts_mut(data, done) });
    }
    Some(matched)
  }

  /// Seal every whole 256-byte batch of `len` bytes from `input` into `output`
  /// with the VAES kernels, from the block `counter` on, and fold the
  /// ciphertext into `acc`. Returns the bytes sealed, or `None` when the key
  /// does not use the AES-NI schedule.
  ///
  /// # Safety
  /// The caller must establish the features of the seal function, `input` valid
  /// for `len` reads and `output` for `len` writes, equal or disjoint, and the
  /// counters of the range within GCM's 32-bit counter range.
  #[cfg(all(
    target_arch = "x86_64",
    target_feature = "sse2",
    any(target_os = "linux", target_os = "windows"),
    feature = "aes-gcm"
  ))]
  #[expect(
    clippy::too_many_arguments,
    reason = "a kernel boundary: key, nonce, counter, GHASH state, ranges and tables"
  )]
  #[target_feature(enable = "aes,sse2,ssse3,avx512f,avx512vl,avx512bw,avx512dq,vaes,vpclmulqdq,pclmulqdq")]
  pub(crate) unsafe fn gcm_seal_bulk_x86(
    &self,
    j0: core::arch::x86_64::__m128i,
    counter: u32,
    input: *const u8,
    output: *mut u8,
    len: usize,
    acc: &mut u128,
    tables: X86GcmTables<'_>,
  ) -> Option<usize> {
    let KeyInner::X86AesNi(rk) = &self.inner else {
      return None;
    };
    // SAFETY: the caller's contract covers the features and both ranges.
    Some(unsafe { x86_gcm_bulk_asm::<X86Seal<N>>(rk.as_ptr(), j0, counter, input, output, len, acc, tables) })
  }

  /// Decrypt every whole 256-byte batch of `data[..len]` in place with the
  /// VAES kernels, from the block `counter` on, and fold its ciphertext into
  /// `acc`. Returns the bytes processed, or `None` when the key does not use
  /// the AES-NI schedule.
  ///
  /// # Safety
  /// The caller must establish the features of the seal function, `data`
  /// valid for `len` reads and writes, and the counters of `data` within
  /// GCM's 32-bit counter range.
  #[cfg(all(
    target_arch = "x86_64",
    target_feature = "sse2",
    any(target_os = "linux", target_os = "windows"),
    feature = "aes-gcm"
  ))]
  #[target_feature(enable = "aes,sse2,ssse3,avx512f,avx512vl,avx512bw,avx512dq,vaes,vpclmulqdq,pclmulqdq")]
  pub(crate) unsafe fn gcm_open_bulk_x86(
    &self,
    j0: core::arch::x86_64::__m128i,
    counter: u32,
    data: *mut u8,
    len: usize,
    acc: &mut u128,
    tables: X86GcmTables<'_>,
  ) -> Option<usize> {
    let KeyInner::X86AesNi(rk) = &self.inner else {
      return None;
    };
    // SAFETY: the caller's contract covers the features and the range.
    Some(unsafe { x86_gcm_bulk_asm::<X86Open<N>>(rk.as_ptr(), j0, counter, data, data, len, acc, tables) })
  }
}

#[cfg(all(target_arch = "aarch64", feature = "aes-gcm"))]
pub(crate) struct Aarch64GcmTables<'a> {
  pub(crate) h_powers_rev_8: &'a [u128; 8],
  /// The key's table, which computes the window of the 16-block kernels on first use.
  #[cfg(any(target_os = "macos", target_os = "linux"))]
  pub(crate) powers: &'a super::polyval::GcmPowers,
}

/// The paired middle words of a pair-packed table: its last eight words hold 16 contiguous
/// initialized u64 mids on the little-endian ARM targets of the assembly backend.
#[cfg(all(
  target_arch = "aarch64",
  feature = "aes-gcm",
  any(target_os = "macos", target_os = "linux")
))]
#[inline]
fn aarch64_mid_powers(pair: &[u128; 24]) -> *const u64 {
  pair.as_chunks::<8>().0[2].as_ptr().cast()
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm"))]
#[derive(Clone, Copy)]
pub(crate) struct X86GcmTables<'a> {
  pub(crate) h_powers_rev: &'a [u128; 4],
  pub(crate) h_powers_rev_16: &'a [u128; 16],
  /// The key's table, which computes each batch kernel's window on first use.
  #[cfg(any(target_os = "linux", target_os = "windows"))]
  pub(crate) powers: &'a super::polyval::GcmPowers,
}

/// The block of at most 16 `bytes` and zero padding, as a big-endian number.
///
/// The two loads of each case overlap, and equal bits do not change an OR. A call of `memcpy` could
/// save secret registers of the caller.
#[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv", feature = "aes-siv"))]
#[inline(always)]
pub(super) fn padded_block(bytes: &[u8]) -> u128 {
  let bits = bytes.len().strict_mul(8);
  let (high, low) = if bytes.len() > 8
    && let (Some(first), Some(last)) = (bytes.first_chunk(), bytes.last_chunk())
  {
    let low = u64::from_be_bytes(*last) << 128usize.strict_sub(bits);
    (u64::from_be_bytes(*first), low)
  } else if let (Some(first), Some(last)) = (bytes.first_chunk(), bytes.last_chunk()) {
    let [first, last] = [first, last].map(|bytes| u64::from(u32::from_be_bytes(*bytes)));
    ((first << 32) | (last << 64usize.strict_sub(bits)), 0)
  } else {
    let high = |word, byte: &u8| (word >> 8) | (u64::from(*byte) << 56);
    (bytes.iter().rev().fold(0, high), 0)
  };
  (u128::from(high) << 64) | u128::from(low)
}

// AesEncKey: enum-dispatched key storage

// The storage of a fixslice schedule (704 or 960 bytes). Where a smaller hardware schedule shares
// the key enum and an allocator exists, the schedule is on the heap, so a key that hardware serves
// stays small. Otherwise the schedule is inline, and a key costs no allocation.
cfg_select! {
  all(
    feature = "alloc",
    any(
      all(target_arch = "x86_64", target_feature = "sse2"),
      target_arch = "aarch64",
      all(
        any(target_arch = "powerpc64", target_arch = "riscv64", target_arch = "s390x"),
        not(feature = "portable-only")
      )
    )
  ) => {
    type FixsliceSlot<T> = alloc::boxed::Box<T>;

    /// Storage for a schedule that the caller then expands in place, so no stack copy of it remains.
    #[inline]
    fn fixslice_slot<T>(zero: T) -> FixsliceSlot<T> {
      alloc::boxed::Box::new(zero)
    }
  }
  _ => {
    type FixsliceSlot<T> = T;

    /// Storage for a schedule that the caller then expands in place.
    #[inline(always)]
    fn fixslice_slot<T>(zero: T) -> FixsliceSlot<T> {
      zero
    }
  }
}

/// Expanded AES round keys for the key size with `N` round keys: 11 for AES-128 and 15 for
/// AES-256.
///
/// On x86_64 with AES-NI, stores round keys as `__m128i`; on aarch64 with
/// AES-CE, stores round keys as `uint8x16_t`; on s390x with MSA, stores the
/// raw key for the KM instruction; on powerpc64 with POWER8 crypto,
/// stores round keys as 128-bit vectors. Otherwise stores the bitsliced
/// fixslice schedule. Each schedule clears itself on drop.
pub(crate) struct AesEncKey<const N: usize> {
  inner: KeyInner<N>,
}

/// AES-128 expanded round keys: 11 round keys, 176 bytes.
pub(crate) type Aes128EncKey = AesEncKey<11>;
/// AES-256 expanded round keys: 15 round keys, 240 bytes.
pub(crate) type Aes256EncKey = AesEncKey<15>;

enum KeyInner<const N: usize> {
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  X86AesNi(ni::NiRoundKeys<N>),
  #[cfg(target_arch = "aarch64")]
  Aarch64Aes(ce::CeRoundKeys<N>),
  #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
  S390xMsa(km::KmKey<N>),
  #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
  Power8Crypto(ppc::PpcRoundKeys<N>),
  #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
  ScalarCrypto(rv_scalar_aes::RvScalarRoundKeys<N>),
  #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
  VectorCrypto(rv_aes::RvRoundKeys<N>),
  /// The table-free fixslice schedule: the backend of each target without AES hardware.
  Fixslice(FixsliceSlot<fixslice64::RoundKeys<N>>),
}

/// The capabilities of the AES-NI backend: `aesenc`, and `pshufb` for the key schedule.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
const X86_AES: crate::platform::Caps = crate::platform::caps::x86::AESNI.union(crate::platform::caps::x86::SSSE3);

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
impl<const N: usize> AesEncKey<N> {
  /// Expand `key` into the AES-NI schedule.
  ///
  /// # Safety
  /// The CPU must support AES-NI and SSSE3.
  #[target_feature(enable = "aes,ssse3")]
  #[inline]
  fn expand_x86(key: &[u8]) -> Self {
    Self {
      // SAFETY: this function enables AES-NI and SSSE3.
      inner: KeyInner::X86AesNi(unsafe { ni::expand_key(ni::load_key::<N>(key)) }),
    }
  }

  /// The AES-NI schedule, or `None` for the software schedule.
  #[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
  #[inline]
  pub(super) fn x86_schedule(&self) -> Option<&ni::NiRoundKeys<N>> {
    match &self.inner {
      KeyInner::X86AesNi(keys) => Some(keys),
      KeyInner::Fixslice(_) => None,
    }
  }
}

#[cfg(target_arch = "aarch64")]
impl<const N: usize> AesEncKey<N> {
  /// Expand `key` into the AES-CE schedule.
  ///
  /// # Safety
  /// The CPU must support AES and PMULL.
  #[target_feature(enable = "aes,neon")]
  #[inline]
  fn expand_aarch64(key: &[u8]) -> Self {
    Self {
      // SAFETY: this function enables AES-CE and NEON.
      inner: KeyInner::Aarch64Aes(unsafe { ce::expand_key(ce::load_key::<N>(key)) }),
    }
  }

  /// The AES-CE schedule, or `None` for the software schedule.
  #[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
  #[inline]
  pub(super) fn aarch64_schedule(&self) -> Option<&ce::CeRoundKeys<N>> {
    match &self.inner {
      KeyInner::Aarch64Aes(keys) => Some(keys),
      KeyInner::Fixslice(_) => None,
    }
  }
}

#[cfg(all(target_arch = "powerpc64", not(feature = "portable-only"), feature = "aes-gcm"))]
impl<const N: usize> AesEncKey<N> {
  /// The POWER8 schedule, or `None` for the software schedule.
  #[inline]
  pub(super) fn ppc_schedule(&self) -> Option<&ppc::PpcRoundKeys<N>> {
    match &self.inner {
      KeyInner::Power8Crypto(keys) => Some(keys),
      KeyInner::Fixslice(_) => None,
    }
  }
}

/// The raw key of one AES key size.
pub(super) trait AesKey {
  /// `[u8; 16]` or `[u8; 32]`.
  type Bytes: Copy + Default + AsRef<[u8]> + AsMut<[u8]>;
}

impl AesKey for Aes128EncKey {
  type Bytes = [u8; KEY_SIZE_128];
}

impl AesKey for Aes256EncKey {
  type Bytes = [u8; KEY_SIZE];
}

impl<const N: usize> AesEncKey<N> {
  /// The software backend, without a key.
  #[inline]
  fn vacant_software() -> Self {
    Self {
      inner: KeyInner::Fixslice(fixslice_slot(fixslice64::RoundKeys::ZERO)),
    }
  }

  /// The best available backend, without a key.
  #[inline]
  pub(super) fn vacant() -> Self {
    cfg_select! {
      all(target_arch = "x86_64", target_feature = "sse2") => {
        if crate::platform::caps().has(X86_AES) {
          return Self {
            inner: KeyInner::X86AesNi(ni::NiRoundKeys::ZERO),
          };
        }
      }
      target_arch = "aarch64" => {
        if crate::platform::caps().has(crate::platform::caps::aarch64::AES) {
          return Self {
            inner: KeyInner::Aarch64Aes(ce::CeRoundKeys::ZERO),
          };
        }
      }
      all(target_arch = "s390x", not(feature = "portable-only")) => {
        if crate::platform::caps().has(crate::platform::caps::s390x::MSA) {
          return Self {
            inner: KeyInner::S390xMsa(km::KmKey::ZERO),
          };
        }
      }
      all(target_arch = "powerpc64", not(feature = "portable-only")) => {
        if crate::platform::caps().has(crate::platform::caps::power::POWER8_CRYPTO) {
          return Self {
            inner: KeyInner::Power8Crypto(ppc::PpcRoundKeys::ZERO),
          };
        }
      }
      all(target_arch = "riscv64", not(feature = "portable-only")) => {
        let caps = crate::platform::caps();
        if caps.has(crate::platform::caps::riscv::ZVKNED) {
          return Self {
            inner: KeyInner::VectorCrypto(rv_aes::RvRoundKeys::ZERO),
          };
        }
        if caps.has(crate::platform::caps::riscv::ZKNE) {
          return Self {
            inner: KeyInner::ScalarCrypto(rv_scalar_aes::RvScalarRoundKeys::ZERO),
          };
        }
      }
      _ => {}
    }
    Self::vacant_software()
  }
}

impl<const N: usize> AesEncKey<N>
where
  Self: AesKey,
{
  /// Expand `key` into the schedule of the best available backend.
  ///
  /// Out of line, so a hardware schedule goes from registers to the caller's storage, and a caller
  /// needs no stack frame for the software path.
  #[inline(never)]
  pub(super) fn expand(key: &<Self as AesKey>::Bytes) -> Self {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if crate::platform::caps().has(X86_AES) {
      // SAFETY: the capability test establishes AES-NI and SSSE3.
      return unsafe { Self::expand_x86(key.as_ref()) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::platform::caps().has(crate::platform::caps::aarch64::AES) {
      // SAFETY: the capability test establishes AES-CE. NEON is the AArch64 baseline.
      return unsafe { Self::expand_aarch64(key.as_ref()) };
    }
    let mut ek = Self::vacant();
    let _scrub = BlockStackScrub;
    ek.rekey(key);
    ek
  }

  /// Write the schedule of `key` over this one. The backend does not change.
  ///
  /// Out of line, as a worker of the caller's [`BlockStackScrub`].
  #[inline(never)]
  pub(super) fn rekey(&mut self, key: &<Self as AesKey>::Bytes) {
    let key = key.as_ref();
    match &mut self.inner {
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      KeyInner::X86AesNi(keys) => {
        // SAFETY: this variant is only constructed after runtime detection confirms AES-NI and SSSE3.
        *keys = unsafe { ni::expand_key(ni::load_key::<N>(key)) };
      }
      #[cfg(target_arch = "aarch64")]
      KeyInner::Aarch64Aes(keys) => {
        // SAFETY: this variant is only constructed after runtime detection confirms AES-CE.
        *keys = unsafe { ce::expand_key(ce::load_key::<N>(key)) };
      }
      #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
      KeyInner::S390xMsa(owner) => *owner = km::KmKey::new(key),
      #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
      KeyInner::Power8Crypto(keys) => {
        // SAFETY: this variant is only constructed after runtime detection confirms POWER8 crypto.
        *keys = unsafe { ppc::expand_key(key) };
      }
      #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
      KeyInner::ScalarCrypto(keys) => {
        // SAFETY: this variant is only constructed after runtime detection confirms Zkne.
        *keys = unsafe { rv_scalar_aes::expand_key(key) };
      }
      #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
      KeyInner::VectorCrypto(keys) => {
        // SAFETY: this variant is only constructed after runtime detection confirms Zvkned.
        *keys = unsafe { rv_aes::expand_key(key) };
      }
      KeyInner::Fixslice(keys) => keys.expand(key),
    }
  }
}

#[cfg(all(target_arch = "s390x", not(feature = "portable-only"), feature = "aes-gcm-siv"))]
impl<const N: usize> AesEncKey<N>
where
  Self: AesKey,
{
  /// Encrypt one block with KM and a raw key, without a key schedule.
  ///
  /// # Safety
  /// The CPU must support MSA.
  #[inline(always)]
  pub(super) unsafe fn s390x_encrypt_block_raw(key: &<Self as AesKey>::Bytes, block: &mut [u8; BLOCK_SIZE]) {
    // SAFETY: the caller establishes MSA, and `FUNCTION` takes a raw key of this size.
    unsafe { km::encrypt_block_raw(km::KmKey::<N>::FUNCTION, key.as_ref().as_ptr(), block) }
  }

  /// Encrypt the first `count` blocks of `blocks` with KM and a raw key.
  ///
  /// # Safety
  /// The CPU must support MSA, and `blocks` must hold exactly `count` blocks.
  #[inline(always)]
  pub(super) unsafe fn s390x_encrypt_blocks_raw(key: &<Self as AesKey>::Bytes, blocks: &mut [u8], count: usize) {
    // SAFETY: the caller establishes MSA and the block count, and `FUNCTION` takes a raw key of this
    // size.
    unsafe { km::encrypt_blocks_raw(km::KmKey::<N>::FUNCTION, key.as_ref().as_ptr(), blocks, count) }
  }
}

#[cfg(feature = "aes-gcm")]
impl<const N: usize> AesEncKey<N>
where
  Self: AesKey,
{
  /// Expand `key` into `slot`, and pass the GHASH key, the encryption of the zero block, to
  /// `init_powers` in the POLYVAL domain.
  ///
  /// Each path makes its own call, so that the hardware path keeps the GHASH key in a vector register.
  #[inline]
  pub(super) fn expand_gcm(
    slot: &mut core::mem::MaybeUninit<Self>,
    key: &<Self as AesKey>::Bytes,
    init_powers: impl FnOnce(u128),
  ) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if crate::platform::caps().has(X86_AES) {
      // SAFETY: the capability test establishes AES-NI and SSSE3.
      return init_powers(crate::backend::from_m128(unsafe { Self::expand_gcm_x86(slot, key) }));
    }
    #[cfg(target_arch = "aarch64")]
    if crate::platform::caps().has(crate::platform::caps::aarch64::AES) {
      // SAFETY: the capability test establishes AES-CE. NEON is the AArch64 baseline.
      return unsafe { Self::expand_gcm_aarch64(slot, key, init_powers) };
    }
    let ek = slot.write(Self::vacant());
    let _scrub = BlockStackScrub;
    ek.rekey_gcm(key, init_powers);
  }

  /// [`Self::expand_gcm`] over this schedule, without a fused key setup.
  ///
  /// Out of line, as a worker of the caller's [`BlockStackScrub`].
  #[inline(never)]
  fn rekey_gcm(&mut self, key: &<Self as AesKey>::Bytes, init_powers: impl FnOnce(u128)) {
    self.rekey(key);
    let mut h = [0u8; BLOCK_SIZE];
    self.encrypt_block(&mut h);
    init_powers(super::ghash::h_to_polyval(&h));
    crate::traits::ct::zeroize(&mut h);
  }

  /// Expand `key` into `slot` with AES-NI, and return the GHASH key in the POLYVAL domain. Both stay
  /// in registers until the schedule goes to `slot`.
  ///
  /// # Safety
  /// The CPU must support AES-NI and SSSE3.
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[target_feature(enable = "aes,ssse3")]
  fn expand_gcm_x86(
    slot: &mut core::mem::MaybeUninit<Self>,
    key: &<Self as AesKey>::Bytes,
  ) -> core::arch::x86_64::__m128i {
    // SAFETY: this function enables AES-NI and SSSE3.
    let (keys, h) = unsafe {
      let keys = ni::expand_key(ni::load_key::<N>(key.as_ref()));
      let h = ni::encrypt_state(&keys, core::arch::x86_64::_mm_setzero_si128());
      (keys, h)
    };
    slot.write(Self {
      inner: KeyInner::X86AesNi(keys),
    });
    super::ghash::h_to_polyval_x86(h)
  }

  /// Expand `key` into `slot` with AES-CE, and pass the GHASH key in the POLYVAL domain to
  /// `init_powers`. Both stay in registers until they go to their final place.
  ///
  /// # Safety
  /// The CPU must support AES and PMULL.
  #[cfg(target_arch = "aarch64")]
  #[target_feature(enable = "aes,neon")]
  fn expand_gcm_aarch64(
    slot: &mut core::mem::MaybeUninit<Self>,
    key: &<Self as AesKey>::Bytes,
    init_powers: impl FnOnce(u128),
  ) {
    use core::arch::aarch64::{vdupq_n_u8, vreinterpretq_p128_u8};

    // SAFETY: this function enables AES-CE and NEON.
    let (keys, h) = unsafe {
      let keys = ce::expand_key(ce::load_key::<N>(key.as_ref()));
      let h = ce::encrypt_state_core(&keys, vdupq_n_u8(0));
      (keys, h)
    };
    slot.write(Self {
      inner: KeyInner::Aarch64Aes(keys),
    });
    init_powers(super::ghash::h_to_polyval(&vreinterpretq_p128_u8(h).to_le_bytes()));
  }
}

#[cfg(feature = "aes-gcm-siv")]
impl<const N: usize> AesEncKey<N>
where
  Self: AesKey,
{
  /// Derive the RFC 8452 section 4 per-nonce keys: the authentication key and an encryption key
  /// of this size. One batch encrypts every counter block, which is one KM call on IBM Z.
  #[inline]
  pub(super) fn gcmsiv_derive_keys(&self, nonce: &[u8; 12]) -> ([u8; 16], <Self as AesKey>::Bytes) {
    // Two blocks give the authentication key, and each 8 bytes of the encryption key one more.
    let mut storage = [[0u8; BLOCK_SIZE]; 6];
    let blocks = &mut storage[..2usize.strict_add(core::mem::size_of::<<Self as AesKey>::Bytes>().strict_div(8))];
    for (counter, block) in (0u32..).zip(blocks.iter_mut()) {
      block[..4].copy_from_slice(&counter.to_le_bytes());
      block[4..].copy_from_slice(nonce);
    }
    self.encrypt_blocks_ecb(blocks);

    let mut auth_key = [0u8; 16];
    let mut enc_key = <Self as AesKey>::Bytes::default();
    let halves = auth_key
      .as_chunks_mut::<8>()
      .0
      .iter_mut()
      .chain(enc_key.as_mut().as_chunks_mut::<8>().0);
    for (half, block) in halves.zip(blocks.iter()) {
      half.copy_from_slice(&block[..8]);
    }
    crate::traits::ct::zeroize(blocks.as_flattened_mut());
    (auth_key, enc_key)
  }
}

// aarch64: block-batch helpers inside one AES-CE target scope

/// Encrypt multiple AES blocks inside one AES-CE target scope.
///
/// Out of line, so that no caller has to save the round keys, which this function holds in registers.
///
/// # Safety
/// Caller must ensure AES-CE is available.
#[cfg(all(
  target_arch = "aarch64",
  any(
    test,
    feature = "aes-gcm",
    feature = "aes-gcm-siv",
    feature = "aes-siv",
    feature = "aegis256"
  )
))]
#[target_feature(enable = "aes,neon")]
#[inline(never)]
unsafe fn aarch64_encrypt_blocks<const N: usize>(keys: &ce::CeRoundKeys<N>, blocks: &mut [[u8; BLOCK_SIZE]]) {
  let mut offset = 0usize;
  while offset.strict_add(4) <= blocks.len() {
    let batch_slice = &mut blocks[offset..offset.strict_add(4)];
    // SAFETY: exact four-block AES batch because:
    // 1. `batch_slice` was sliced to length 4 immediately above.
    // 2. `[[u8; 16]]` elements are contiguous and have no padding.
    // 3. The mutable borrow is limited to this loop iteration.
    let batch = unsafe { &mut *batch_slice.as_mut_ptr().cast::<[[u8; BLOCK_SIZE]; 4]>() };
    // SAFETY: AES-CE batch encryption because:
    // 1. This function's caller must guarantee AES-CE availability.
    // 2. `batch` is a valid mutable reference to four initialized AES blocks.
    unsafe { ce::encrypt_4blocks_core(keys, batch) };
    offset = offset.strict_add(4);
  }

  while offset < blocks.len() {
    // SAFETY: AES-CE block encryption because:
    // 1. This function's caller must guarantee AES-CE availability.
    // 2. `blocks[offset]` is a valid mutable `[u8; 16]` inside the caller-owned slice.
    unsafe { ce::encrypt_block_core(keys, &mut blocks[offset]) };
    offset = offset.strict_add(1);
  }
}

// powerpc64: block-batch helpers inside one POWER crypto target scope

/// Encrypt multiple AES blocks inside one POWER crypto target scope.
///
/// # Safety
/// Caller must ensure POWER8 crypto is available.
#[cfg(all(
  target_arch = "powerpc64",
  not(feature = "portable-only"),
  any(
    test,
    feature = "aes-gcm",
    feature = "aes-gcm-siv",
    feature = "aes-siv",
    feature = "aegis256"
  )
))]
#[target_feature(enable = "altivec,vsx,power8-vector,power8-crypto")]
#[inline]
unsafe fn ppc_encrypt_blocks_inline<const N: usize>(keys: &ppc::PpcRoundKeys<N>, blocks: &mut [[u8; BLOCK_SIZE]]) {
  let mut offset = 0usize;
  while offset.strict_add(4) <= blocks.len() {
    let batch_slice = &mut blocks[offset..offset.strict_add(4)];
    // SAFETY: exact four-block POWER AES batch because:
    // 1. `batch_slice` was sliced to length 4 immediately above.
    // 2. `[[u8; 16]]` elements are contiguous and have no padding.
    // 3. This function's caller guarantees POWER8 crypto availability.
    let batch = unsafe { &mut *batch_slice.as_mut_ptr().cast::<[[u8; BLOCK_SIZE]; 4]>() };
    // SAFETY: POWER8 four-block AES because:
    // 1. This function's caller must guarantee POWER8 crypto availability.
    // 2. `batch` is a valid mutable reference to four initialized AES blocks.
    unsafe { ppc::encrypt_4blocks_core(keys, batch) };
    offset = offset.strict_add(4);
  }

  while offset < blocks.len() {
    // SAFETY: POWER8 AES block encryption because:
    // 1. This function's caller must guarantee POWER8 crypto availability.
    // 2. `blocks[offset]` is a valid mutable `[u8; 16]` inside the caller-owned slice.
    unsafe { ppc::encrypt_block_core(keys, &mut blocks[offset]) };
    offset = offset.strict_add(1);
  }
}

/// Seal (`OPEN = false`) or open (`OPEN = true`) the next `data` of a message in place on POWER, and
/// hash `aad` and the ciphertext after `acc`, each with its zero padding.
///
/// `counter_block` belongs to the first block of `data`. With the length block, `data` is the rest of
/// the message, and `acc` becomes the tag. Without it, `data` holds whole blocks.
///
/// Out of line, as a worker of the caller's [`BlockStackScrub`].
///
/// # Safety
/// The CPU must support POWER8 crypto.
#[cfg(all(target_arch = "powerpc64", not(feature = "portable-only"), feature = "aes-gcm"))]
#[target_feature(enable = "altivec,vsx,power8-vector,power8-crypto")]
#[inline(never)]
pub(super) unsafe fn ppc_gcm_pass<const N: usize, const OPEN: bool>(
  keys: &ppc::PpcRoundKeys<N>,
  h_powers_rev: &[u128; 8],
  counter_block: &[u8; BLOCK_SIZE],
  acc: &mut u128,
  aad: &[u8],
  data: &mut [u8],
  lengths: Option<&[u8; BLOCK_SIZE]>,
) {
  use super::{ghash::ghash_update_padded_wide_ppc as ghash, polyval};

  let powers = &h_powers_rev.as_chunks::<4>().0[1];
  let mut j0 = *counter_block;
  j0[12..].copy_from_slice(&1u32.to_be_bytes());

  // The end of a message with at most three more blocks. One four-block AES call gives the keystream
  // and E(J0), and the hash takes one reduction.
  let (aad_blocks, data_blocks) = (aad.len().div_ceil(BLOCK_SIZE), data.len().div_ceil(BLOCK_SIZE));
  if let Some(lengths) = lengths
    && let Some(unused) = 3usize.checked_sub(aad_blocks.strict_add(data_blocks))
  {
    let mut keystream_storage = crate::secret::ZeroizingBytes::<{ 4 * BLOCK_SIZE }>::zeroed();
    let keystream = keystream_storage
      .as_mut_array()
      .as_chunks_mut::<BLOCK_SIZE>()
      .0
      .first_chunk_mut::<4>()
      .expect("four AES counter blocks");
    for (index, block) in (0u32..).zip(&mut keystream[..3]) {
      *block = gcm_counter(counter_block, index);
    }
    keystream[3] = j0;
    // SAFETY: this function enables POWER8 crypto, and `keystream` holds four initialized blocks.
    unsafe { ppc::encrypt_4blocks_core(keys, keystream) };

    // The hash of zero blocks is zero, so the transcript ends the window.
    let mut transcript = [0u128; 4];
    let mut absorb = |part: &[u8], at: usize| {
      for (slot, block) in transcript[at..].iter_mut().zip(part.chunks(BLOCK_SIZE)) {
        *slot = padded_block(block);
      }
    };
    absorb(aad, unused);
    let data_at = unused.strict_add(aad_blocks);
    if OPEN {
      absorb(data, data_at);
    }
    for (byte, stream) in data.iter_mut().zip(keystream.as_flattened()) {
      *byte ^= *stream;
    }
    if !OPEN {
      absorb(data, data_at);
    }
    transcript[3] = u128::from_be_bytes(*lengths);
    transcript[unused] ^= *acc;
    // SAFETY: this function enables POWER8 crypto.
    *acc = unsafe { polyval::ppc_aggregate_4blocks_inline(0, powers, &transcript) } ^ u128::from_be_bytes(keystream[3]);
    return;
  }

  // SAFETY: this function enables POWER8 crypto, which each kernel below needs.
  unsafe {
    *acc = ghash(*acc, powers, aad);
    let (chunks, rest) = data.as_chunks_mut::<128>();
    *acc = ppc::gcm_ctr32_ghash_8x::<N, OPEN>(keys, counter_block, chunks, *acc, h_powers_rev);
    let done = u32::try_from(chunks.len().strict_mul(8)).expect("validated GCM length fits the 32-bit counter");
    if OPEN {
      *acc = ghash(*acc, powers, rest);
    }
    // Four blocks take as long as one, so a tail takes a whole batch.
    ctr32_xor(
      |index| gcm_counter(counter_block, done.wrapping_add(index)),
      rest,
      |blocks, _| ppc::encrypt_4blocks_core(keys, blocks),
    );
    if !OPEN {
      *acc = ghash(*acc, powers, rest);
    }
    if let Some(lengths) = lengths {
      *acc = polyval::ppc_clmul128_reduce_inline(*acc ^ u128::from_be_bytes(*lengths), powers[3]);
      ppc::encrypt_block_core(keys, &mut j0);
      *acc ^= u128::from_be_bytes(j0);
      crate::traits::ct::zeroize(&mut j0);
    }
  }
}

// s390x: KM block-batch helpers

/// Encrypt multiple AES blocks with KM (batch), guaranteed to inline.
///
/// # Safety
/// Caller must ensure MSA is available.
#[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
#[inline(always)]
pub(super) unsafe fn s390x_encrypt_blocks_inline<const N: usize>(key: &km::KmKey<N>, blocks: &mut [u8], count: usize) {
  // SAFETY: s390x KM AES block batch because:
  // 1. The caller guarantees MSA/CPACF availability.
  // 2. `blocks` is valid for at least `count * 16` writable bytes.
  // 3. `key` is an initialized AES KM key descriptor.
  unsafe { km::encrypt_blocks(key, blocks, count) }
}

// Block encryption

impl<const N: usize> AesEncKey<N> {
  /// Encrypt a single 16-byte block with AES.
  ///
  /// Dispatches to AES-NI (x86_64), AES-CE (aarch64), CPACF KM (s390x), POWER8
  /// vcipher, RV64 scalar/vector crypto, or the table-free fixslice fallback
  /// when the relevant capability is absent.
  #[inline]
  pub(crate) fn encrypt_block(&self, block: &mut [u8; BLOCK_SIZE]) {
    match &self.inner {
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      KeyInner::X86AesNi(ni_rk) => {
        // SAFETY: X86AesNi variant is only constructed after runtime detection confirms AES-NI.
        unsafe { ni::encrypt_block(ni_rk, block) }
      }
      #[cfg(target_arch = "aarch64")]
      KeyInner::Aarch64Aes(ce_rk) => {
        // SAFETY: Aarch64Aes variant is only constructed after runtime detection confirms AES-CE.
        unsafe { ce::encrypt_block(ce_rk, block) }
      }
      #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
      KeyInner::S390xMsa(km_key) => {
        // SAFETY: S390xMsa variant is only constructed after runtime detection confirms MSA/CPACF.
        unsafe { km::encrypt_block(km_key, block) }
      }
      #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
      KeyInner::Power8Crypto(ppc_rk) => {
        // SAFETY: Power8Crypto variant is only constructed after runtime detection confirms POWER8 crypto.
        unsafe { ppc::encrypt_block(ppc_rk, block) }
      }
      #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
      KeyInner::ScalarCrypto(rv_rk) => {
        // SAFETY: ScalarCrypto is only constructed after runtime detection confirms Zkne.
        unsafe { rv_scalar_aes::encrypt_block(rv_rk, block) }
      }
      #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
      KeyInner::VectorCrypto(rv_rk) => {
        // SAFETY: VectorCrypto is only constructed after runtime detection confirms Zvkned.
        unsafe { rv_aes::encrypt_block(rv_rk, block) }
      }
      KeyInner::Fixslice(rk) => fixslice64::encrypt_block(rk, block),
    }
  }
}

impl<const N: usize> AesEncKey<N> {
  /// Encrypt one block with AES and return only its first five bytes.
  ///
  /// Hardware AES backends keep the unused output bytes in registers. Portable
  /// and other target backends retain the authoritative block implementation and
  /// clear its operation-local output before returning.
  ///
  /// Out of line: an inlined copy rebuilds the five bytes one by one where its paths join.
  #[cfg(feature = "aes-gcm")]
  #[inline(never)]
  pub(crate) fn encrypt_block_prefix_5(&self, block: &[u8; BLOCK_SIZE]) -> [u8; 5] {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let KeyInner::X86AesNi(ni_rk) = &self.inner {
      // SAFETY: this variant is constructed only after runtime detection confirms AES-NI.
      return unsafe { ni::encrypt_block_prefix_5(ni_rk, block) };
    }

    #[cfg(target_arch = "aarch64")]
    if let KeyInner::Aarch64Aes(ce_rk) = &self.inner {
      // SAFETY: this variant is constructed only after runtime detection confirms AES-CE.
      return unsafe { ce::encrypt_block_prefix_5(ce_rk, block) };
    }

    let _scrub = BlockStackScrub;
    self.encrypt_block_prefix_5_in_memory(block)
  }

  /// The prefix of [`Self::encrypt_block`], whose complete output is cleared.
  ///
  /// Out of line, as a worker of the caller's [`BlockStackScrub`].
  #[cfg(feature = "aes-gcm")]
  #[inline(never)]
  fn encrypt_block_prefix_5_in_memory(&self, block: &[u8; BLOCK_SIZE]) -> [u8; 5] {
    let mut output = *block;
    self.encrypt_block(&mut output);
    let prefix = [output[0], output[1], output[2], output[3], output[4]];
    crate::traits::ct::zeroize(&mut output);
    prefix
  }
}

/// A sequence of AES-128 block encryptions that runs in one backend scope.
#[cfg(any(feature = "aes-gcm", feature = "aes-siv"))]
pub(crate) trait Aes128Serial {
  /// The sequence's result.
  type Output;

  /// Run the sequence with `encrypt`, which returns the encryption of the XOR of two blocks under
  /// the caller's key.
  ///
  /// Blocks pass by value so that the fused backends keep them in vector registers.
  fn run(self, encrypt: impl FnMut([u8; BLOCK_SIZE], [u8; BLOCK_SIZE]) -> [u8; BLOCK_SIZE]) -> Self::Output;
}

/// Run `work` with single-block AES-128 encryption under `ek`.
///
/// On AES-NI and AES-CE the whole sequence runs inside one target-feature function, so the block
/// encryption inlines into `work` and the round keys and blocks stay in registers between blocks.
/// Other backends run `work` in a worker of the caller's [`AesEncKey::scrub`], with one
/// [`AesEncKey::encrypt_block`] call per block.
#[cfg(any(feature = "aes-gcm", feature = "aes-siv"))]
#[inline]
pub(crate) fn aes128_serial<W: Aes128Serial>(ek: &Aes128EncKey, work: W) -> W::Output {
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  if let KeyInner::X86AesNi(ni_rk) = &ek.inner {
    // SAFETY: this variant is constructed only after runtime detection confirms AES-NI.
    return unsafe { ni::serial_128(ni_rk, work) };
  }

  #[cfg(target_arch = "aarch64")]
  if let KeyInner::Aarch64Aes(ce_rk) = &ek.inner {
    // SAFETY: this variant is constructed only after runtime detection confirms AES-CE.
    return unsafe { ce::serial_128(ce_rk, work) };
  }

  aes128_serial_worker(ek, work)
}

// Without a fused kernel, the compiler can store round keys, hash keys, and blocks outside their named
// owners. Out-of-line workers keep that work in frames that are dead when they return, and the caller
// then overwrites those frames. The caller selects the backends and allocates the schedule before, so
// a worker only computes, and its depth has a bound. `just stack-frames` checks on each reviewed target
// that each linked worker fits in this scrub.
const BLOCK_STACK_SCRUB_WORDS: usize = 384;

/// Overwrites the dead frames of the caller's workers when the caller's scope ends.
pub(super) struct BlockStackScrub;

impl Drop for BlockStackScrub {
  fn drop(&mut self) {
    crate::backend::stack::scrub_dead_stack::<BLOCK_STACK_SCRUB_WORDS>();
  }
}

impl<const N: usize> AesEncKey<N> {
  /// The scrub that the caller of a worker holds, or `None` for a backend with fused kernels, which
  /// keep the key and the blocks in registers.
  #[cfg(any(feature = "aes-gcm", feature = "aes-siv"))]
  #[inline]
  pub(super) fn scrub(&self) -> Option<BlockStackScrub> {
    match &self.inner {
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      KeyInner::X86AesNi(_) => None,
      #[cfg(target_arch = "aarch64")]
      KeyInner::Aarch64Aes(_) => None,
      _ => Some(BlockStackScrub),
    }
  }
}

/// Run `work` with one [`AesEncKey::encrypt_block`] call per block.
///
/// It runs out of line, so the compiler's copies of the blocks of `work` stay in this frame and the
/// frames below it, which the caller's [`BlockStackScrub`] overwrites. The block copy that the
/// cipher writes is cleared before its result returns.
#[cfg(any(feature = "aes-gcm", feature = "aes-siv"))]
#[inline(never)]
fn aes128_serial_worker<W: Aes128Serial>(ek: &Aes128EncKey, work: W) -> W::Output {
  work.run(|left, right| {
    let mut block = (u128::from_ne_bytes(left) ^ u128::from_ne_bytes(right)).to_ne_bytes();
    ek.encrypt_block(&mut block);
    let output = block;
    crate::traits::ct::zeroize(&mut block);
    output
  })
}

impl<const N: usize> AesEncKey<N> {
  /// Encrypt multiple independent 16-byte blocks with AES ECB.
  ///
  /// Each backend takes its batch kernel: one KM instruction for all `blocks` on s390x, four or
  /// sixteen blocks in each call on AES-NI, and the AArch64, POWER, RV64, or fixslice batch kernel
  /// elsewhere. Live callers are the CTR modes of AES-GCM, AES-GCM-SIV, and AES-SIV, AES-GCM-SIV key
  /// derivation, and the differential tests below.
  #[cfg(any(test, feature = "aes-gcm", feature = "aes-gcm-siv", feature = "aes-siv"))]
  #[inline]
  pub(crate) fn encrypt_blocks_ecb(&self, blocks: &mut [[u8; BLOCK_SIZE]]) {
    match &self.inner {
      #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
      KeyInner::X86AesNi(ni_rk) => {
        if !blocks.is_empty() {
          if blocks.len() >= 16 && crate::platform::caps().has(crate::platform::caps::x86::VAES_READY) {
            // SAFETY: the key variant proves AES-NI availability, `VAES_READY` proves the required
            // VAES/AVX-512 CPU and OS state, and `blocks` contains complete disjoint AES blocks.
            unsafe { ni::encrypt_blocks_vaes512(ni_rk, blocks) };
          } else {
            // SAFETY: the key variant proves AES-NI availability, and `blocks` contains complete,
            // disjoint, initialized AES blocks.
            unsafe { ni::encrypt_blocks(ni_rk, blocks) };
          }
        }
      }
      #[cfg(target_arch = "aarch64")]
      KeyInner::Aarch64Aes(ce_rk) => {
        if !blocks.is_empty() {
          // SAFETY: AES-CE AES batch encryption because:
          // 1. The `Aarch64Aes` key variant is only constructed after runtime detection confirms AES-CE.
          // 2. `blocks` is a mutable slice of initialized 16-byte AES blocks.
          unsafe { aarch64_encrypt_blocks(ce_rk, blocks) };
        }
      }
      #[cfg(all(target_arch = "powerpc64", not(feature = "portable-only")))]
      KeyInner::Power8Crypto(ppc_rk) => {
        if !blocks.is_empty() {
          // SAFETY: POWER8 AES batch encryption because:
          // 1. The `Power8Crypto` key variant is only constructed after runtime detection confirms POWER8
          //    crypto.
          // 2. `blocks` is a mutable slice of initialized 16-byte AES blocks.
          unsafe { ppc_encrypt_blocks_inline(ppc_rk, blocks) };
        }
      }
      #[cfg(all(target_arch = "s390x", not(feature = "portable-only")))]
      KeyInner::S390xMsa(km_key) => {
        let count = blocks.len();
        if count > 0 {
          // SAFETY: `[[u8; 16]]` is layout-compatible with a contiguous `[u8]` of `count*16`.
          // S390xMsa variant is only constructed after MSA is confirmed.
          let flat =
            unsafe { core::slice::from_raw_parts_mut(blocks.as_mut_ptr().cast::<u8>(), count.strict_mul(BLOCK_SIZE)) };
          // SAFETY: MSA verified by the S390xMsa variant constructor. `flat` is valid for `count*16` bytes.
          unsafe { s390x_encrypt_blocks_inline(km_key, flat, count) };
        }
      }
      #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
      KeyInner::VectorCrypto(rk) => {
        let mut offset = 0usize;
        while offset.strict_add(4) <= blocks.len() {
          let batch_slice = &mut blocks[offset..offset.strict_add(4)];
          debug_assert_eq!(batch_slice.len(), 4);
          // SAFETY: exact four-block RISC-V Zvkned AES batch because:
          // 1. `batch_slice` is sliced to exactly four contiguous `[u8; 16]` elements.
          // 2. `VectorCrypto` is only constructed after runtime detection confirms Zvkned.
          // 3. The mutable borrow is scoped to this loop iteration.
          let batch: &mut [[u8; BLOCK_SIZE]; 4] =
            unsafe { &mut *batch_slice.as_mut_ptr().cast::<[[u8; BLOCK_SIZE]; 4]>() };
          // SAFETY: `VectorCrypto` proves Zvkned availability for this key.
          unsafe { rv_aes::encrypt_4blocks(rk, batch) };
          offset = offset.strict_add(4);
        }
        while offset < blocks.len() {
          // SAFETY: same Zvkned availability guarantee as the wide path above.
          unsafe { rv_aes::encrypt_block(rk, &mut blocks[offset]) };
          offset = offset.strict_add(1);
        }
      }
      #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
      KeyInner::ScalarCrypto(rk) => {
        let mut offset = 0usize;
        while offset.strict_add(4) <= blocks.len() {
          let batch_slice = &mut blocks[offset..offset.strict_add(4)];
          debug_assert_eq!(batch_slice.len(), 4);
          // SAFETY: exact four-block RISC-V Zkne AES batch because:
          // 1. `batch_slice` is sliced to exactly four contiguous `[u8; 16]` elements.
          // 2. `ScalarCrypto` is only constructed after runtime detection confirms Zkne.
          // 3. The mutable borrow is scoped to this loop iteration.
          let batch: &mut [[u8; BLOCK_SIZE]; 4] =
            unsafe { &mut *batch_slice.as_mut_ptr().cast::<[[u8; BLOCK_SIZE]; 4]>() };
          // SAFETY: `ScalarCrypto` proves Zkne availability for this key.
          unsafe { rv_scalar_aes::encrypt_4blocks(rk, batch) };
          offset = offset.strict_add(4);
        }
        while offset < blocks.len() {
          // SAFETY: same Zkne availability guarantee as the wide path above.
          unsafe { rv_scalar_aes::encrypt_block(rk, &mut blocks[offset]) };
          offset = offset.strict_add(1);
        }
      }
      KeyInner::Fixslice(rk) => fixslice64::encrypt_blocks(rk, blocks),
    }
  }
}

// AES-CTR with a 32-bit counter

/// XOR an AES counter stream into `data`, four blocks at a time.
///
/// `counter` returns the counter block of a block index; both wrap modulo 2^32. `encrypt` encrypts the
/// leading blocks of a batch in place, as many as its second argument says, and can change the others.
/// One owner holds the keystream and clears it on return.
#[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
#[inline(always)]
pub(super) fn ctr32_xor(
  counter: impl Fn(u32) -> [u8; BLOCK_SIZE],
  data: &mut [u8],
  mut encrypt: impl FnMut(&mut [[u8; BLOCK_SIZE]; 4], usize),
) {
  let mut keystream_storage = crate::secret::ZeroizingBytes::<{ 4 * BLOCK_SIZE }>::zeroed();
  let keystream = keystream_storage
    .as_mut_array()
    .as_chunks_mut::<BLOCK_SIZE>()
    .0
    .first_chunk_mut::<4>()
    .expect("four AES counter blocks");
  let mut index = 0u32;
  for chunk in data.chunks_mut(4 * BLOCK_SIZE) {
    for (lane, block) in (0u32..).zip(keystream.iter_mut()) {
      *block = counter(index.wrapping_add(lane));
    }
    encrypt(keystream, chunk.len().div_ceil(BLOCK_SIZE));

    let (blocks, tail) = chunk.as_chunks_mut::<BLOCK_SIZE>();
    let (streams, rest) = keystream.split_at(blocks.len());
    for (block, stream) in blocks.iter_mut().zip(streams) {
      *block = (u128::from_ne_bytes(*block) ^ u128::from_ne_bytes(*stream)).to_ne_bytes();
    }
    for (byte, stream) in tail.iter_mut().zip(rest.as_flattened()) {
      *byte ^= *stream;
    }
    index = index.wrapping_add(4);
  }
}

/// The AES-GCM-SIV counter block `index` blocks after `first`: the counter is the little-endian word in
/// its first 4 bytes (RFC 8452 section 4).
#[cfg(feature = "aes-gcm-siv")]
#[inline(always)]
pub(super) fn gcm_siv_counter(first: &[u8; BLOCK_SIZE], index: u32) -> [u8; BLOCK_SIZE] {
  let mut block = *first;
  let counter = u32::from_le_bytes([first[0], first[1], first[2], first[3]]).wrapping_add(index);
  block[..4].copy_from_slice(&counter.to_le_bytes());
  block
}

/// The AES-GCM counter block `index` blocks after `first`: the counter is the big-endian word in its
/// last 4 bytes (NIST SP 800-38D section 6.2).
#[cfg(feature = "aes-gcm")]
#[inline(always)]
fn gcm_counter(first: &[u8; BLOCK_SIZE], index: u32) -> [u8; BLOCK_SIZE] {
  let mut block = *first;
  let counter = u32::from_be_bytes([first[12], first[13], first[14], first[15]]).wrapping_add(index);
  block[12..].copy_from_slice(&counter.to_be_bytes());
  block
}

impl<const N: usize> AesEncKey<N> {
  /// AES-CTR for GCM-SIV, from the counter block `initial_counter`; see [`gcm_siv_counter`].
  #[cfg(feature = "aes-gcm-siv")]
  #[inline]
  pub(crate) fn ctr32_encrypt(&self, initial_counter: &[u8; BLOCK_SIZE], data: &mut [u8]) {
    ctr32_xor(
      |index| gcm_siv_counter(initial_counter, index),
      data,
      |blocks, count| self.encrypt_blocks_ecb(&mut blocks[..count]),
    );
  }

  /// AES-CTR for GCM, from the counter block `initial_counter`; see [`gcm_counter`].
  ///
  /// Out of line, as a worker of the caller's [`BlockStackScrub`].
  #[cfg(feature = "aes-gcm")]
  #[inline(never)]
  pub(crate) fn ctr32_encrypt_be(&self, initial_counter: &[u8; BLOCK_SIZE], data: &mut [u8]) {
    ctr32_xor(
      |index| gcm_counter(initial_counter, index),
      data,
      |blocks, count| self.encrypt_blocks_ecb(&mut blocks[..count]),
    );
  }
}

#[cfg(all(
  target_arch = "x86_64",
  target_feature = "sse2",
  any(target_os = "linux", target_os = "windows"),
  feature = "aes-gcm-siv"
))]
#[inline(always)]
const fn usize_low_u32(value: usize) -> u32 {
  let bytes = value.to_le_bytes();
  u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// AES-GCM-SIV CTR from the block `counter` on, for any length: the 16-block assembly kernel on
/// Linux and Windows, then one VAES operation for each four blocks. The counter is the first word
/// of the block, little-endian, and wraps modulo 2^32 (RFC 8452 section 4).
///
/// # Safety
/// Caller must ensure AES-NI, SSE2, AVX-512F, AVX-512VL, AVX-512BW, and VAES are available.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "aes-gcm-siv"))]
#[target_feature(enable = "aes,sse2,avx512f,avx512vl,avx512bw,vaes")]
#[inline]
pub(super) unsafe fn x86_ctr32_le_xor<const N: usize>(
  keys: &ni::NiRoundKeys<N>,
  mut counter: core::arch::x86_64::__m128i,
  #[cfg_attr(
    not(any(target_os = "linux", target_os = "windows")),
    expect(unused_mut, reason = "only the assembly kernel shortens the data")
  )]
  mut data: &mut [u8],
) {
  use core::arch::x86_64::*;
  const { assert!(N == 11 || N == 15, "an AES-128 or AES-256 schedule") };

  // SAFETY: GCM-SIV CTR because:
  // 1. The target features above enable every instruction used.
  // 2. The assembly kernel reads the round keys and the counter block. It writes only whole blocks
  //    of `data`, and returns the count of their bytes.
  // 3. Each whole load and store covers a 64-byte array, and the masked ones access only the bytes
  //    of `rest`.
  unsafe {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if data.len() >= 256 {
      let (rk, first, out, len) = (
        keys.as_ptr(),
        core::ptr::from_ref(&counter).cast(),
        data.as_mut_ptr(),
        data.len(),
      );
      let processed = if N == 11 {
        x86_64_asm::rscrypto_aes128_gcmsiv_ctr_16x_vaes512_x86_64_sysv(rk, first, out, len)
      } else {
        x86_64_asm::rscrypto_aes256_gcmsiv_ctr_16x_vaes512_x86_64_sysv(rk, first, out, len)
      };
      let blocks = usize_low_u32(processed.strict_div(BLOCK_SIZE));
      counter = _mm_add_epi32(counter, _mm_cvtsi32_si128(blocks.cast_signed()));
      data = &mut data[processed..];
    }
    let (chunks, rest) = data.as_chunks_mut::<64>();
    for chunk in chunks {
      let keystream = ni::encrypt_4blocks(keys, ni::gcmsiv_counter_blocks(counter));
      let at = chunk.as_mut_ptr().cast();
      _mm512_storeu_si512(at, _mm512_xor_si512(_mm512_loadu_si512(at), keystream));
      counter = _mm_add_epi32(counter, _mm_cvtsi32_si128(4));
    }
    if !rest.is_empty() {
      let mask = u64::MAX >> 64usize.strict_sub(rest.len());
      let keystream = ni::encrypt_4blocks(keys, ni::gcmsiv_counter_blocks(counter));
      let at = rest.as_mut_ptr().cast();
      _mm512_mask_storeu_epi8(at, mask, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mask, at), keystream));
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// NIST FIPS 197 Appendix C.1: AES-128 encryption test vector.
  ///
  /// Key:  000102030405060708090a0b0c0d0e0f
  /// PT:   00112233445566778899aabbccddeeff
  /// CT:   69c4e0d86a7b0430d8cdb78070b4c55a
  #[test]
  fn aes128_encrypt_nist_appendix_c1() {
    let key: [u8; 16] = [
      0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
    ];
    let plaintext: [u8; 16] = [
      0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
    ];
    let expected: [u8; 16] = [
      0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a,
    ];

    let ek = Aes128EncKey::expand(&key);
    let mut block = plaintext;
    ek.encrypt_block(&mut block);
    assert_eq!(block, expected);
  }

  /// AES-128 with all-zero key and plaintext.
  #[test]
  fn aes128_encrypt_zero_key_zero_plaintext() {
    let key = [0u8; 16];
    let plaintext = [0u8; 16];
    // Known answer for AES-128(zero_key, zero_block).
    let expected: [u8; 16] = [
      0x66, 0xe9, 0x4b, 0xd4, 0xef, 0x8a, 0x2c, 0x3b, 0x88, 0x4c, 0xfa, 0x59, 0xca, 0x34, 0x2b, 0x2e,
    ];

    let ek = Aes128EncKey::expand(&key);
    let mut block = plaintext;
    ek.encrypt_block(&mut block);
    assert_eq!(block, expected);
  }

  /// NIST FIPS 197 Appendix C.3: AES-256 encryption test vector.
  #[test]
  fn aes256_encrypt_nist_appendix_c3() {
    let key: [u8; 32] = [
      0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10, 0x11, 0x12,
      0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f,
    ];
    let plaintext: [u8; 16] = [
      0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
    ];
    let expected: [u8; 16] = [
      0x8e, 0xa2, 0xb7, 0xca, 0x51, 0x67, 0x45, 0xbf, 0xea, 0xfc, 0x49, 0x90, 0x4b, 0x49, 0x60, 0x89,
    ];

    let ek = Aes256EncKey::expand(&key);
    let mut block = plaintext;
    ek.encrypt_block(&mut block);
    assert_eq!(block, expected);
  }

  /// Additional AES-256 test: all-zero key and all-zero plaintext.
  #[test]
  fn aes256_encrypt_zero_key_zero_plaintext() {
    let key = [0u8; 32];
    let plaintext = [0u8; 16];
    // Known answer for AES-256(zero_key, zero_block).
    let expected: [u8; 16] = [
      0xdc, 0x95, 0xc0, 0x78, 0xa2, 0x40, 0x89, 0x89, 0xad, 0x48, 0xa2, 0x14, 0x92, 0x84, 0x20, 0x87,
    ];

    let ek = Aes256EncKey::expand(&key);
    let mut block = plaintext;
    ek.encrypt_block(&mut block);
    assert_eq!(block, expected);
  }

  /// AES-256 CTR mode: round-trip (encrypt then decrypt = identity).
  #[cfg(feature = "aes-gcm-siv")]
  #[test]
  fn aes256_ctr32_round_trip() {
    let key = [0x42u8; 32];
    let ek = Aes256EncKey::expand(&key);
    let iv = [0x01u8; 16];

    let plaintext = b"Hello, AES-CTR mode test with multiple blocks of data!!";
    let mut buf = plaintext.to_vec();

    // Encrypt.
    ek.ctr32_encrypt(&iv, &mut buf);
    assert_ne!(&buf[..], &plaintext[..]);

    // Decrypt (CTR is symmetric).
    ek.ctr32_encrypt(&iv, &mut buf);
    assert_eq!(&buf[..], &plaintext[..]);
  }

  /// Compare CTR keystream blocks with individual AES block encryption,
  /// including the little-endian counter increment.
  #[cfg(feature = "aes-gcm-siv")]
  #[test]
  fn aes256_ctr32_matches_block_encryption() {
    let key = [0x42u8; 32];
    let ek = Aes256EncKey::expand(&key);
    let iv = [0u8; 16];

    // Encrypt 32 zero bytes (2 full blocks).
    let mut buf = [0u8; 32];
    ek.ctr32_encrypt(&iv, &mut buf);

    // First 16 bytes = AES(key, iv) — the keystream for block 0.
    let mut expected_block0 = iv;
    ek.encrypt_block(&mut expected_block0);
    assert_eq!(&buf[..16], &expected_block0, "CTR block 0 keystream mismatch");

    // Second 16 bytes = AES(key, iv+1).
    let mut iv_plus_1 = iv;
    iv_plus_1[0] = 1; // counter increments LE32
    let mut expected_block1 = iv_plus_1;
    ek.encrypt_block(&mut expected_block1);
    assert_eq!(&buf[16..32], &expected_block1, "CTR block 1 keystream mismatch");
  }

  #[cfg(feature = "aes-gcm")]
  #[test]
  fn aes128_ctr32_be_known_answer() {
    let key = [0x12u8; 16];
    let ek = Aes128EncKey::expand(&key);
    let mut iv = [0u8; 16];
    iv[..12].copy_from_slice(b"GCM nonce IV");
    iv[12..16].copy_from_slice(&3u32.to_be_bytes());

    let mut buf = [0u8; 80];
    ek.ctr32_encrypt_be(&iv, &mut buf);

    for (block_idx, actual) in (0u32..5).zip(buf.as_chunks::<BLOCK_SIZE>().0) {
      let mut expected = iv;
      let ctr = 3u32.wrapping_add(block_idx);
      expected[12..16].copy_from_slice(&ctr.to_be_bytes());
      ek.encrypt_block(&mut expected);
      assert_eq!(actual, &expected, "AES-128 CTR-BE block {block_idx} keystream mismatch");
    }
  }

  #[cfg(feature = "aes-gcm")]
  #[test]
  fn aes128_ctr32_be_counter_wraps() {
    let key = [0x4du8; KEY_SIZE_128];
    let ek = Aes128EncKey::expand(&key);
    let mut iv = [0u8; 16];
    iv[..12].copy_from_slice(b"wrap nonce12");
    let start_ctr = u32::MAX - 2;
    iv[12..16].copy_from_slice(&start_ctr.to_be_bytes());

    let mut buf = [0u8; 80];
    ek.ctr32_encrypt_be(&iv, &mut buf);

    for (block_idx, actual) in (0u32..5).zip(buf.as_chunks::<BLOCK_SIZE>().0) {
      let mut expected = iv;
      let ctr = start_ctr.wrapping_add(block_idx);
      expected[12..16].copy_from_slice(&ctr.to_be_bytes());
      ek.encrypt_block(&mut expected);
      assert_eq!(
        actual, &expected,
        "AES-128 CTR-BE wrap block {block_idx} keystream mismatch"
      );
    }
  }

  #[cfg(feature = "aes-gcm")]
  #[test]
  fn aes256_ctr32_be_known_answer() {
    let key = [0x24u8; 32];
    let ek = Aes256EncKey::expand(&key);
    let mut iv = [0u8; 16];
    iv[..12].copy_from_slice(b"GCM nonce IV");
    iv[12..16].copy_from_slice(&7u32.to_be_bytes());

    let mut buf = [0u8; 80];
    ek.ctr32_encrypt_be(&iv, &mut buf);

    for (block_idx, actual) in (0u32..5).zip(buf.as_chunks::<BLOCK_SIZE>().0) {
      let mut expected = iv;
      let ctr = 7u32.wrapping_add(block_idx);
      expected[12..16].copy_from_slice(&ctr.to_be_bytes());
      ek.encrypt_block(&mut expected);
      assert_eq!(actual, &expected, "CTR-BE block {block_idx} keystream mismatch");
    }
  }

  #[cfg(feature = "aes-gcm")]
  #[test]
  fn aes256_ctr32_be_counter_wraps() {
    let key = [0x7eu8; 32];
    let ek = Aes256EncKey::expand(&key);
    let mut iv = [0u8; 16];
    iv[..12].copy_from_slice(b"wrap nonce12");
    let start_ctr = u32::MAX - 2;
    iv[12..16].copy_from_slice(&start_ctr.to_be_bytes());

    let mut buf = [0u8; 80];
    ek.ctr32_encrypt_be(&iv, &mut buf);

    for (block_idx, actual) in (0u32..5).zip(buf.as_chunks::<BLOCK_SIZE>().0) {
      let mut expected = iv;
      let ctr = start_ctr.wrapping_add(block_idx);
      expected[12..16].copy_from_slice(&ctr.to_be_bytes());
      ek.encrypt_block(&mut expected);
      assert_eq!(
        actual, &expected,
        "AES-256 CTR-BE wrap block {block_idx} keystream mismatch"
      );
    }
  }

  #[cfg(all(all(target_arch = "x86_64", target_feature = "sse2"), feature = "aes-gcm"))]
  fn x86_z512_gcm_caps_available() -> bool {
    let required = crate::platform::caps::x86::VAES_READY
      | crate::platform::caps::x86::VPCLMUL_READY
      | crate::platform::caps::x86::AESNI;
    crate::platform::caps().has(required)
  }

  #[cfg(all(all(target_arch = "x86_64", target_feature = "sse2"), feature = "aes-gcm"))]
  fn fill_x86_gcm_test_plaintext(out: &mut [u8]) {
    let mut i = 0usize;
    while i < out.len() {
      let index = i.to_le_bytes()[0];
      let group = (i >> 3).to_le_bytes()[0];
      out[i] = index.wrapping_mul(0x3d).wrapping_add(0x47) ^ group.wrapping_mul(0x91);
      i = i.strict_add(1);
    }
  }

  /// The VAES message functions against the portable CTR keystream, GHASH, and
  /// tag. The lengths reach every chain: the short kernel alone, 16- and
  /// 64-block batches, the 128-block prefix, and each finishing tail. Each seal
  /// runs in place, into separate output, and as a payload span plus a one-byte
  /// tail; each open runs with the correct tag and with a corrupted one.
  #[cfg(all(all(target_arch = "x86_64", target_feature = "sse2"), feature = "aes-gcm"))]
  macro_rules! x86_gcm_message_test {
    ($name:ident, $key:expr, $schedule:ident) => {
      #[test]
      fn $name() {
        if !x86_z512_gcm_caps_available() {
          return;
        }
        let ek = $schedule::expand(&$key);
        let mut j0 = [0u8; 16];
        j0[..12].copy_from_slice(b"chained ctr!");
        j0[15] = 1;
        let mut counter = j0;
        counter[15] = 2;
        let mut tag_mask = j0;
        ek.encrypt_block(&mut tag_mask);
        let j0 = crate::backend::m128(u128::from_le_bytes(j0));
        let mut slot = alloc::boxed::Box::new(core::mem::MaybeUninit::uninit());
        let clmul = crate::aead::polyval::Clmul::select();
        let powers =
          &*crate::aead::polyval::GcmPowers::init(&mut slot, clmul, 0x1287_3d5b_fedc_ba09_7654_3210_f0e1_d2c3);
        let tables = || X86GcmTables {
          h_powers_rev: powers.window::<4>(),
          h_powers_rev_16: powers.window::<16>(),
          #[cfg(any(target_os = "linux", target_os = "windows"))]
          powers,
        };
        let seed_acc = 0x1123_5813_2134_5589_1442_3337_6109_8715u128;
        let lengths = [
          0usize, 1, 15, 16, 17, 63, 64, 65, 239, 240, 241, 255, 256, 257, 271, 272, 495, 496, 497, 1023, 1024, 1025,
          1057, 1280, 1536, 2048, 2305, 4095, 4096, 4097, 6000, 6143, 8192, 16_368, 16_385,
        ];
        for len in lengths {
          let mut plaintext = std::vec![0u8; len];
          fill_x86_gcm_test_plaintext(&mut plaintext);
          let mut expected = plaintext.clone();
          ek.ctr32_encrypt_be(&counter, &mut expected);
          let mut length_block = [0u8; 16];
          length_block[..8].copy_from_slice(&104u64.to_be_bytes());
          length_block[8..].copy_from_slice(&u64::try_from(len).unwrap().strict_mul(8).to_be_bytes());
          let acc =
            super::super::ghash::ghash(clmul, seed_acc, powers.window::<4>(), &[], &expected, Some(&length_block));
          let expected_tag = (acc ^ u128::from_be_bytes(tag_mask)).to_be_bytes();
          let length_block = crate::backend::m128(u128::from_le_bytes(length_block));

          let seal = |src: &[u8], tail: &[u8], dst: *mut u8| {
            // SAFETY: runtime caps confirmed every kernel feature; `src`, the
            // tail, and `dst` cover the whole message and are disjoint or equal.
            unsafe {
              ek.gcm_seal_x86(j0, 2, seed_acc, src.as_ptr(), src.len(), tail, dst, length_block, tables(),
              )
            }
            .expect("AES-NI schedule")
          };
          let mut in_place = plaintext.clone();
          let pointer = in_place.as_mut_ptr();
          // SAFETY: `in_place` is readable and writable for `len` bytes and sealed in place.
          let tag = unsafe {
            ek.gcm_seal_x86(j0, 2, seed_acc, pointer, len, &[], pointer, length_block, tables(),
            )
          }
          .expect("AES-NI schedule");
          assert_eq!((in_place.as_slice(), tag), (expected.as_slice(), expected_tag), "in place, len={len}");
          let mut separate = std::vec![0xa5u8; len];
          assert_eq!(seal(&plaintext, &[], separate.as_mut_ptr()), expected_tag, "separate, len={len}");
          assert_eq!(separate, expected, "separate, len={len}");
          if let Some((last, head)) = plaintext.split_last() {
            let mut gathered = std::vec![0xa5u8; len];
            let last = [*last];
            assert_eq!(seal(head, &last, gathered.as_mut_ptr()), expected_tag, "tail, len={len}");
            assert_eq!(gathered, expected, "tail, len={len}");
          }

          for corrupt in [false, true] {
            let mut opened = expected.clone();
            let mut tag = expected_tag;
            if corrupt {
              tag[len % 16] ^= 0x10;
            }
            // SAFETY: `opened` is readable and writable for `len` bytes.
            let matched = unsafe {
              ek.gcm_open_x86(j0, 2, seed_acc, opened.as_mut_ptr(), len, length_block, tables(), &tag,
              )
            }
            .expect("AES-NI schedule");
            assert_eq!(matched, !corrupt, "open, len={len}");
            if corrupt {
              assert!(opened.iter().all(|&byte| byte == 0), "rejected open, len={len}");
            } else {
              assert_eq!(opened, plaintext, "open, len={len}");
            }
          }
        }
      }
    };
  }

  #[cfg(all(all(target_arch = "x86_64", target_feature = "sse2"), feature = "aes-gcm"))]
  x86_gcm_message_test!(
    x86_aes128_gcm_message_kernels_match_scalar,
    [0x17u8; KEY_SIZE_128],
    Aes128EncKey
  );
  #[cfg(all(all(target_arch = "x86_64", target_feature = "sse2"), feature = "aes-gcm"))]
  x86_gcm_message_test!(
    x86_aes256_gcm_message_kernels_match_scalar,
    [0x29u8; KEY_SIZE],
    Aes256EncKey
  );

  #[test]
  fn aes128_encrypt_blocks_ecb_matches_scalar_dispatch() {
    let key = [0xC3u8; KEY_SIZE_128];
    let ek = Aes128EncKey::expand(&key);
    let mut blocks = [[0u8; BLOCK_SIZE]; 6];

    for (i, block) in (0u8..).zip(&mut blocks) {
      for (j, byte) in (0u8..).zip(block) {
        *byte = i.wrapping_mul(13) ^ j.wrapping_mul(31) ^ 0xA3;
      }
    }

    let mut expected = blocks;
    for block in &mut expected {
      ek.encrypt_block(block);
    }

    ek.encrypt_blocks_ecb(&mut blocks);
    assert_eq!(blocks, expected);
  }

  #[test]
  fn aes256_encrypt_blocks_ecb_matches_scalar_dispatch() {
    let key = [0xA5u8; 32];
    let ek = Aes256EncKey::expand(&key);
    let mut blocks = [[0u8; BLOCK_SIZE]; 6];

    for (i, block) in (0u8..).zip(&mut blocks) {
      for (j, byte) in (0u8..).zip(block) {
        *byte = i.wrapping_mul(17) ^ j.wrapping_mul(29) ^ 0x5C;
      }
    }

    let mut expected = blocks;
    for block in &mut expected {
      ek.encrypt_block(block);
    }

    ek.encrypt_blocks_ecb(&mut blocks);
    assert_eq!(blocks, expected);
  }

  #[cfg(all(target_arch = "s390x", not(feature = "portable-only"), feature = "aes-gcm-siv"))]
  #[test]
  fn s390x_km_parameter_blocks_and_batches_match_fixslice64() {
    if !crate::platform::caps().has(crate::platform::caps::s390x::MSA) {
      return;
    }

    for key_seed in [0u8, 0x5a, 0xff] {
      let key_128 = core::array::from_fn(|i| key_seed.wrapping_add(i.to_le_bytes()[0].wrapping_mul(0x3d)));
      let key_256 = core::array::from_fn(|i| key_seed.wrapping_add(i.to_le_bytes()[0].wrapping_mul(0x67)));
      let km_128 = km::KmKey::<11>::new(&key_128);
      let km_256 = km::KmKey::<15>::new(&key_256);
      let mut fix_128 = fixslice64::RoundKeys::<11>::ZERO;
      fix_128.expand(&key_128);
      let mut fix_256 = fixslice64::RoundKeys::<15>::ZERO;
      fix_256.expand(&key_256);

      for offset in 0usize..8 {
        // KM copies at most eight blocks per batch; cross one, two, and four batch boundaries.
        for count in (1usize..=17).chain([31, 32, 33]) {
          let len = count.strict_mul(BLOCK_SIZE);
          let mut input = std::vec![0u8; offset.strict_add(len)];
          for (i, byte) in input[offset..].iter_mut().enumerate() {
            *byte = key_seed ^ i.to_le_bytes()[0].wrapping_mul(0x91) ^ count.to_le_bytes()[0].wrapping_mul(0x2b);
          }

          let mut expected_128 = input[offset..].to_vec();
          for block in expected_128.as_chunks_mut::<BLOCK_SIZE>().0 {
            fixslice64::encrypt_block(&fix_128, block);
          }
          let mut actual_128 = input.clone();
          // SAFETY: runtime capability detection above confirmed MSA/CPACF; the selected slice is
          // exactly `count` initialized AES blocks and may begin at every tested byte alignment.
          unsafe { km::encrypt_blocks(&km_128, &mut actual_128[offset..], count) };
          assert_eq!(
            &actual_128[offset..],
            expected_128,
            "AES-128 offset={offset} count={count}"
          );

          let mut expected_256 = input[offset..].to_vec();
          for block in expected_256.as_chunks_mut::<BLOCK_SIZE>().0 {
            fixslice64::encrypt_block(&fix_256, block);
          }
          let mut actual_256 = input.clone();
          // SAFETY: same MSA and initialized, exact-length, alignment-independent block proof as
          // the AES-128 call above, with an initialized AES-256 KM parameter block.
          unsafe { km::encrypt_blocks(&km_256, &mut actual_256[offset..], count) };
          assert_eq!(
            &actual_256[offset..],
            expected_256,
            "AES-256 offset={offset} count={count}"
          );

          let mut raw_128 = input.clone();
          // SAFETY: same MSA and block proof as above; the raw key is the 16-byte KM parameter block.
          unsafe { Aes128EncKey::s390x_encrypt_blocks_raw(&key_128, &mut raw_128[offset..], count) };
          assert_eq!(
            &raw_128[offset..],
            expected_128,
            "raw AES-128 offset={offset} count={count}"
          );
          let mut raw_256 = input;
          // SAFETY: same MSA and block proof as above; the raw key is the 32-byte KM parameter block.
          unsafe { Aes256EncKey::s390x_encrypt_blocks_raw(&key_256, &mut raw_256[offset..], count) };
          assert_eq!(
            &raw_256[offset..],
            expected_256,
            "raw AES-256 offset={offset} count={count}"
          );
        }
      }
    }
  }

  #[cfg(all(target_arch = "s390x", not(feature = "portable-only"), feature = "aes-gcm-siv"))]
  #[test]
  fn s390x_km_and_fixslice64_ctr_match_across_lengths_and_alignments() {
    if !crate::platform::caps().has(crate::platform::caps::s390x::MSA) {
      return;
    }

    let key_128 = core::array::from_fn(|i| i.to_le_bytes()[0].wrapping_mul(0x35).wrapping_add(0x17));
    let key_256 = core::array::from_fn(|i| i.to_le_bytes()[0].wrapping_mul(0x53).wrapping_add(0xa1));
    let counter = [
      0xfe, 0xff, 0xff, 0xff, 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0x01, 0x23, 0x45, 0x80,
    ];

    for offset in 0usize..8 {
      for len in [0usize, 1, 15, 16, 17, 47, 48, 63, 64, 65, 127, 128, 129] {
        let input = std::vec![0x6du8; offset.strict_add(len)];

        let mut fix_128 = Aes128EncKey::vacant_software();
        fix_128.rekey(&key_128);
        let km_128 = Aes128EncKey {
          inner: KeyInner::S390xMsa(km::KmKey::new(&key_128)),
        };
        let mut expected_128 = input.clone();
        let mut actual_128 = input.clone();
        fix_128.ctr32_encrypt(&counter, &mut expected_128[offset..]);
        km_128.ctr32_encrypt(&counter, &mut actual_128[offset..]);
        assert_eq!(actual_128, expected_128, "AES-128 CTR offset={offset} len={len}");

        let mut fix_256 = Aes256EncKey::vacant_software();
        fix_256.rekey(&key_256);
        let km_256 = Aes256EncKey {
          inner: KeyInner::S390xMsa(km::KmKey::new(&key_256)),
        };
        let mut expected_256 = input.clone();
        let mut actual_256 = input;
        fix_256.ctr32_encrypt(&counter, &mut expected_256[offset..]);
        km_256.ctr32_encrypt(&counter, &mut actual_256[offset..]);
        assert_eq!(actual_256, expected_256, "AES-256 CTR offset={offset} len={len}");
      }
    }
  }

  /// FIPS 197 Appendices C.1 and C.3 through the RV64 scalar (Zkne) backend, where the CPU has it.
  #[cfg(all(target_arch = "riscv64", not(feature = "portable-only")))]
  #[test]
  fn riscv_zkne_matches_fips_197_c1_and_c3() {
    if !crate::platform::caps().has(crate::platform::caps::riscv::ZKNE) {
      return;
    }
    let key256: [u8; 32] = core::array::from_fn(|i| u8::try_from(i).expect("small index"));
    let key128: [u8; 16] = core::array::from_fn(|i| u8::try_from(i).expect("small index"));
    let plaintext: [u8; 16] = [
      0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
    ];
    let expected128: [u8; 16] = [
      0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a,
    ];
    let expected256: [u8; 16] = [
      0x8e, 0xa2, 0xb7, 0xca, 0x51, 0x67, 0x45, 0xbf, 0xea, 0xfc, 0x49, 0x90, 0x4b, 0x49, 0x60, 0x89,
    ];

    // SAFETY: Zkne availability checked above.
    let keys128 = unsafe { rv_scalar_aes::expand_key::<11>(&key128) };
    let mut block = plaintext;
    // SAFETY: Zkne availability checked above.
    unsafe { rv_scalar_aes::encrypt_block(&keys128, &mut block) };
    assert_eq!(block, expected128, "AES-128 single block");
    let mut blocks = [plaintext; 4];
    // SAFETY: Zkne availability checked above.
    unsafe { rv_scalar_aes::encrypt_4blocks(&keys128, &mut blocks) };
    assert_eq!(blocks, [expected128; 4], "AES-128 four blocks");

    // SAFETY: Zkne availability checked above.
    let keys256 = unsafe { rv_scalar_aes::expand_key::<15>(&key256) };
    let mut block = plaintext;
    // SAFETY: Zkne availability checked above.
    unsafe { rv_scalar_aes::encrypt_block(&keys256, &mut block) };
    assert_eq!(block, expected256, "AES-256 single block");
    let mut blocks = [plaintext; 4];
    // SAFETY: Zkne availability checked above.
    unsafe { rv_scalar_aes::encrypt_4blocks(&keys256, &mut blocks) };
    assert_eq!(blocks, [expected256; 4], "AES-256 four blocks");
  }

  /// FIPS 197 Appendix C.1 against the table-free fixslice AES-128 path.
  #[test]
  fn fixslice64_matches_nist_aes128_vector() {
    let key: [u8; 16] = [
      0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
    ];
    let plaintext: [u8; 16] = [
      0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
    ];
    let expected: [u8; 16] = [
      0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a,
    ];

    let mut rk = fixslice64::RoundKeys::<11>::ZERO;
    rk.expand(&key);
    let mut block = plaintext;
    fixslice64::encrypt_block(&rk, &mut block);
    assert_eq!(block, expected);
  }

  /// A deterministic stream of distinct bytes for keys and blocks.
  fn generated<const N: usize>(state: &mut u64) -> [u8; N] {
    core::array::from_fn(|_| {
      *state ^= *state << 13;
      *state ^= *state >> 7;
      *state ^= *state << 17;
      state.to_le_bytes()[0]
    })
  }

  /// The fixslice key schedules and batch kernels match an independent AES on generated keys,
  /// for every batch length from 0 to 9 blocks, so each count of tail blocks occurs.
  #[test]
  fn fixslice64_matches_independent_aes_on_generated_inputs() {
    use aes::cipher::{Array, BlockCipherEncrypt as _, KeyInit as _};

    let mut state = 0x6669_7873_6c69_6365u64;
    for _ in 0..32 {
      let key_128: [u8; KEY_SIZE_128] = generated(&mut state);
      let key_256: [u8; KEY_SIZE] = generated(&mut state);
      let oracle_128 = aes::Aes128::new(&Array::from(key_128));
      let oracle_256 = aes::Aes256::new(&Array::from(key_256));
      let mut fixslice_128 = fixslice64::RoundKeys::<11>::ZERO;
      fixslice_128.expand(&key_128);
      let mut fixslice_256 = fixslice64::RoundKeys::<15>::ZERO;
      fixslice_256.expand(&key_256);
      for count in 0..10 {
        let input: alloc::vec::Vec<[u8; BLOCK_SIZE]> = (0..count).map(|_| generated(&mut state)).collect();
        let mut blocks_128 = input.clone();
        fixslice64::encrypt_blocks(&fixslice_128, &mut blocks_128);
        let mut blocks_256 = input.clone();
        fixslice64::encrypt_blocks(&fixslice_256, &mut blocks_256);
        for ((plaintext, actual_128), actual_256) in input.iter().zip(&blocks_128).zip(&blocks_256) {
          let mut expected_128 = Array::from(*plaintext);
          oracle_128.encrypt_block(&mut expected_128);
          assert_eq!(
            *actual_128,
            <[u8; BLOCK_SIZE]>::from(expected_128),
            "AES-128, {count} blocks"
          );
          let mut expected_256 = Array::from(*plaintext);
          oracle_256.encrypt_block(&mut expected_256);
          assert_eq!(
            *actual_256,
            <[u8; BLOCK_SIZE]>::from(expected_256),
            "AES-256, {count} blocks"
          );
        }
      }
    }
  }

  #[test]
  fn fixslice64_matches_nist_aes256_vector() {
    let key: [u8; 32] = [
      0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10, 0x11, 0x12,
      0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f,
    ];
    let plaintext: [u8; 16] = [
      0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
    ];
    let expected: [u8; 16] = [
      0x8e, 0xa2, 0xb7, 0xca, 0x51, 0x67, 0x45, 0xbf, 0xea, 0xfc, 0x49, 0x90, 0x4b, 0x49, 0x60, 0x89,
    ];

    let mut rk = fixslice64::RoundKeys::<15>::ZERO;
    rk.expand(&key);
    let mut block = plaintext;
    fixslice64::encrypt_block(&rk, &mut block);
    assert_eq!(block, expected);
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
pub(super) mod ct_tests {
  use super::*;
  #[inline]
  pub(in crate::aead) fn aes128_expand_key_forced_portable(key: &[u8; KEY_SIZE_128]) -> Aes128EncKey {
    let mut ek = Aes128EncKey::vacant_software();
    ek.rekey(key);
    ek
  }
}
