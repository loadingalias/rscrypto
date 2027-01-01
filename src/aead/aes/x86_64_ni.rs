#[cfg(any(test, feature = "aes-gcm", feature = "aes-gcm-siv", feature = "aes-siv"))]
use core::arch::asm;
use core::arch::x86_64::*;

#[cfg(feature = "aes-gcm")]
use super::super::polyval::{X86Polyval, x86_absorb, x86_reverse_bytes as reverse_bytes};
#[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
use crate::aead::{padded_block, write_head};
#[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
use crate::backend::{from_m128, m128};

/// AES round keys stored as `N` × 128-bit values for AES-NI: 11 for AES-128 and 15 for AES-256.
#[repr(C, align(16))]
pub(in crate::aead) struct NiRoundKeys<const N: usize> {
  rk: [__m128i; N],
}

/// The AES-128 schedule: 11 round keys, 10 rounds.
#[cfg(any(feature = "aes-gcm", feature = "aes-siv"))]
pub(in crate::aead) type Ni128RoundKeys = NiRoundKeys<11>;

impl<const N: usize> NiRoundKeys<N> {
  /// The storage that a key expansion fills.
  pub(super) const ZERO: Self = Self {
    // SAFETY: a vector of integers can hold zero.
    rk: [unsafe { core::mem::zeroed() }; N],
  };

  /// The blocks of a key of this size. A key of `4k` words starts its schedule with its `k` blocks
  /// and has `4k + 6` rounds.
  const KEY_BLOCKS: usize = N.strict_sub(7).strict_div(4);

  #[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    any(feature = "aes-gcm", feature = "aes-gcm-siv")
  ))]
  #[inline]
  pub(super) fn as_ptr(&self) -> *const u8 {
    self.rk.as_ptr().cast()
  }

  /// The round keys, for kernels outside this module.
  #[cfg(feature = "aes-gcm")]
  #[inline]
  pub(super) fn round_keys(&self) -> &[__m128i; N] {
    &self.rk
  }
}

impl<const N: usize> Drop for NiRoundKeys<N> {
  #[inline(always)]
  fn drop(&mut self) {
    // SAFETY: `self.rk` is a valid, aligned, fully-initialized [__m128i; N].
    // Reinterpreting as a byte slice for zeroization is sound.
    let bytes = unsafe { core::slice::from_raw_parts_mut(self.rk.as_mut_ptr().cast::<u8>(), N.strict_mul(16)) };
    crate::traits::ct::zeroize(bytes);
  }
}

/// The blocks of an AES-128 (`N` = 11) or AES-256 (`N` = 15) key, for [`expand_key`]. The second
/// block of an AES-128 key is zero.
#[inline(always)]
pub(super) fn load_key<const N: usize>(key: &[u8]) -> [__m128i; 2] {
  assert_eq!(key.len(), NiRoundKeys::<N>::KEY_BLOCKS.strict_mul(16));
  let (blocks, _) = key.as_chunks::<16>();
  // SAFETY: SSE2 is the x86-64 baseline, and each load covers 16 bytes.
  unsafe {
    let load = |block: &[u8; 16]| _mm_loadu_si128(block.as_ptr().cast());
    // The compiler can turn a loop over the blocks into a `memcpy` to the stack.
    [
      load(&blocks[0]),
      blocks.get(1).map_or_else(|| _mm_setzero_si128(), load),
    ]
  }
}

/// Expand an AES-128 (`N` = 11) or AES-256 (`N` = 15) key into its round keys (FIPS 197 section 5.2).
/// `key` holds its blocks, and AES-128 ignores the second one.
///
/// `aesenclast` applies `SubWord` to a word that fills all four columns, where its ShiftRows moves
/// nothing, and then adds its key operand. `aeskeygenassist` also gives that word, but takes about 13
/// cycles on Intel CPUs.
///
/// # Safety
/// The caller must establish AES-NI and SSSE3, and enable them for itself: this function inlines, so
/// that the schedule goes from registers to its final place.
#[inline(always)]
pub(in crate::aead) unsafe fn expand_key<const N: usize>(key: [__m128i; 2]) -> NiRoundKeys<N> {
  const RCON: [i32; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];
  let blocks = NiRoundKeys::<N>::KEY_BLOCKS;

  // SAFETY: the caller establishes the features.
  unsafe {
    // A round key is the substituted last word of the key before it, in each column, plus the
    // prefix XOR of the key `blocks` rounds earlier: each word with the words before it.
    let prefix_xor = |key: __m128i| {
      let pairs = _mm_xor_si128(key, _mm_slli_si128::<4>(key));
      _mm_xor_si128(pairs, _mm_slli_si128::<8>(pairs))
    };
    let mut rk = [_mm_setzero_si128(); N];
    rk[..blocks].copy_from_slice(&key[..blocks]);
    for (round, rcon) in (blocks..N).step_by(blocks).zip(RCON) {
      let rcon = _mm_set1_epi32(rcon);
      // `RotWord` of the last word, in each column.
      let rotated = _mm_shuffle_epi8(rk[round.strict_sub(1)], _mm_set1_epi32(0x0c0f_0e0d));
      let prefix = prefix_xor(rk[round.strict_sub(blocks)]);
      if blocks == 1 {
        // Both parts come from the last key, and the prefix takes longer.
        rk[round] = _mm_xor_si128(prefix, _mm_aesenclast_si128(rotated, rcon));
      } else {
        rk[round] = _mm_aesenclast_si128(rotated, _mm_xor_si128(prefix, rcon));
        if round.strict_add(1) < N {
          let last = _mm_shuffle_epi32::<0xff>(rk[round]);
          rk[round.strict_add(1)] = _mm_aesenclast_si128(last, prefix_xor(rk[round.strict_sub(1)]));
        }
      }
    }
    NiRoundKeys { rk }
  }
}

/// Encrypt 4 blocks in parallel using VAES-512.
///
/// Takes 4 pre-loaded 128-bit blocks in a `__m512i`, broadcasts each
/// round key, and applies `N - 1` VAES rounds. Returns the encrypted blocks.
///
/// # Safety
/// Caller must ensure AVX-512F + AVX-512VL + VAES + AES + SSE2.
#[cfg(feature = "aes-gcm-siv")]
#[target_feature(enable = "aes,sse2,avx512f,avx512vl,vaes")]
#[inline]
pub(super) unsafe fn encrypt_4blocks<const N: usize>(keys: &NiRoundKeys<N>, blocks: __m512i) -> __m512i {
  let k = &keys.rk;
  let mut state = _mm512_xor_si512(blocks, _mm512_broadcast_i32x4(k[0]));
  for &rk in &k[1..N.strict_sub(1)] {
    state = _mm512_aesenc_epi128(state, _mm512_broadcast_i32x4(rk));
  }
  _mm512_aesenclast_epi128(state, _mm512_broadcast_i32x4(k[N.strict_sub(1)]))
}

/// Define the encryption of `$count` independent states with AES-NI.
///
/// Assembly leaves each round key in its schedule until its round. The compiler has too few registers
/// for the states and all round keys: from intrinsics, it copies round keys to its stack frame, where
/// nothing clears them.
#[cfg(any(test, feature = "aes-gcm", feature = "aes-gcm-siv", feature = "aes-siv"))]
macro_rules! define_encrypt_sse {
  ($name:ident, $count:literal, $($state:ident)+) => {
    /// Encrypt independent states. The instructions have the SSE encoding, which is slow in code that
    /// uses AVX.
    ///
    /// # Safety
    /// The CPU must support AES-NI.
    #[target_feature(enable = "aes,sse2")]
    #[inline]
    fn $name<const N: usize>(keys: &NiRoundKeys<N>, [$(mut $state),+]: [__m128i; $count]) -> [__m128i; $count] {
      // SAFETY: this function enables the instructions. They read the `N` round keys, which are
      // aligned to 16 bytes, and write only registers.
      unsafe {
        asm!(
          "movdqa {key}, xmmword ptr [{keys}]",
          $(concat!("pxor {", stringify!($state), "}, {key}"),)+
          ".irp offset, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208",
          ".if \\offset < {last}",
          "movdqa {key}, xmmword ptr [{keys} + \\offset]",
          $(concat!("aesenc {", stringify!($state), "}, {key}"),)+
          ".endif",
          ".endr",
          "movdqa {key}, xmmword ptr [{keys} + {last}]",
          $(concat!("aesenclast {", stringify!($state), "}, {key}"),)+
          keys = in(reg) keys.rk.as_ptr(),
          key = out(xmm_reg) _,
          last = const 16 * (N - 1),
          $($state = inout(xmm_reg) $state,)+
          options(pure, readonly, nostack, preserves_flags),
        );
      }
      [$($state),+]
    }
  };
}

#[cfg(any(test, feature = "aes-gcm", feature = "aes-gcm-siv", feature = "aes-siv"))]
define_encrypt_sse!(encrypt_1_sse, 1, a);
#[cfg(any(test, feature = "aes-gcm", feature = "aes-gcm-siv", feature = "aes-siv"))]
define_encrypt_sse!(encrypt_4_sse, 4, a b c d);
#[cfg(feature = "aes-gcm-siv")]
define_encrypt_sse!(encrypt_6_sse, 6, a b c d e f);

/// Encrypt 16 blocks as four independent VAES-512 dependency chains.
///
/// # Safety
/// Caller must ensure AVX-512F + AVX-512VL + VAES + AES + SSE2.
#[cfg(any(test, feature = "aes-gcm", feature = "aes-gcm-siv", feature = "aes-siv"))]
#[target_feature(enable = "aes,sse2,avx512f,avx512vl,vaes")]
#[inline]
pub(super) unsafe fn encrypt_16blocks<const N: usize>(
  keys: &NiRoundKeys<N>,
  b0: __m512i,
  b1: __m512i,
  b2: __m512i,
  b3: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i) {
  let k = &keys.rk;
  let rk0 = _mm512_broadcast_i32x4(k[0]);
  let mut s0 = _mm512_xor_si512(b0, rk0);
  let mut s1 = _mm512_xor_si512(b1, rk0);
  let mut s2 = _mm512_xor_si512(b2, rk0);
  let mut s3 = _mm512_xor_si512(b3, rk0);

  for &rk in &k[1..N.strict_sub(1)] {
    let rk = _mm512_broadcast_i32x4(rk);
    s0 = _mm512_aesenc_epi128(s0, rk);
    s1 = _mm512_aesenc_epi128(s1, rk);
    s2 = _mm512_aesenc_epi128(s2, rk);
    s3 = _mm512_aesenc_epi128(s3, rk);
  }

  let last = _mm512_broadcast_i32x4(k[N.strict_sub(1)]);
  (
    _mm512_aesenclast_epi128(s0, last),
    _mm512_aesenclast_epi128(s1, last),
    _mm512_aesenclast_epi128(s2, last),
    _mm512_aesenclast_epi128(s3, last),
  )
}

/// Encrypts one AES state with the expanded AES-NI schedule.
///
/// # Safety
///
/// The caller must ensure the CPU supports the x86 `aes` and `sse2` features.
#[target_feature(enable = "aes,sse2")]
#[inline]
pub(in crate::aead) unsafe fn encrypt_state<const N: usize>(keys: &NiRoundKeys<N>, mut state: __m128i) -> __m128i {
  let k = &keys.rk;
  state = _mm_xor_si128(state, k[0]);
  for &rk in &k[1..N.strict_sub(1)] {
    state = _mm_aesenc_si128(state, rk);
  }
  _mm_aesenclast_si128(state, k[N.strict_sub(1)])
}

/// Encrypt a single 16-byte block with AES-NI.
///
/// # Safety
/// Caller must ensure the CPU supports AES-NI (`target_feature = "aes"`).
#[target_feature(enable = "aes,sse2")]
pub(super) unsafe fn encrypt_block<const N: usize>(keys: &NiRoundKeys<N>, block: &mut [u8; 16]) {
  // SAFETY: target_feature gate guarantees AES-NI + SSE2. The fixed-size block
  // supplies one complete unaligned load and store.
  unsafe {
    let state = encrypt_state(keys, _mm_loadu_si128(block.as_ptr().cast()));
    _mm_storeu_si128(block.as_mut_ptr().cast(), state);
  }
}

#[cfg(feature = "aes-gcm")]
/// Encrypt one block and return only its first five bytes.
///
/// The unused eleven output bytes remain in the SIMD state and are never
/// materialized in addressable memory.
///
/// # Safety
/// Caller must ensure the CPU supports AES-NI (`target_feature = "aes"`).
#[target_feature(enable = "aes,sse2")]
pub(super) unsafe fn encrypt_block_prefix_5<const N: usize>(keys: &NiRoundKeys<N>, block: &[u8; 16]) -> [u8; 5] {
  // SAFETY: target_feature gate guarantees AES-NI + SSE2. The fixed-size input
  // supplies one complete unaligned block load; lane extraction reads only the
  // low eight bytes of the initialized encrypted state.
  unsafe {
    let state = encrypt_state(keys, _mm_loadu_si128(block.as_ptr().cast()));
    let prefix = _mm_cvtsi128_si64(state).cast_unsigned().to_le_bytes();
    [prefix[0], prefix[1], prefix[2], prefix[3], prefix[4]]
  }
}

/// The four AES-GCM-SIV counter blocks from `counter` on. The counter is the first word of a block,
/// little-endian, and wraps modulo 2^32 (RFC 8452 section 4).
///
/// # Safety
/// The CPU must support AVX-512F.
#[cfg(feature = "aes-gcm-siv")]
#[target_feature(enable = "avx512f")]
#[inline]
pub(super) fn gcmsiv_counter_blocks(counter: __m128i) -> __m512i {
  let increments = _mm512_set_epi32(0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0);
  _mm512_add_epi32(_mm512_broadcast_i32x4(counter), increments)
}

/// Derive the keys of one nonce (RFC 8452 section 4) in registers: the message authentication key,
/// and the blocks of the message encryption key for [`expand_key`].
///
/// `nonce` holds the nonce and four zero bytes.
///
/// # Safety
/// Caller must ensure AVX-512F + AVX-512VL + VAES + AES + SSE2.
#[cfg(feature = "aes-gcm-siv")]
#[target_feature(enable = "aes,sse2,avx512f,avx512vl,vaes")]
#[inline]
pub(in crate::aead) unsafe fn gcmsiv_derive_keys<const N: usize>(
  master: &NiRoundKeys<N>,
  nonce: __m128i,
) -> (__m128i, [__m128i; 2]) {
  // SAFETY: this function enables every target feature of `encrypt_4blocks`.
  let encrypt = |counter| unsafe { encrypt_4blocks(master, gcmsiv_counter_blocks(counter)) };
  let counter = _mm_slli_si128::<4>(nonce);
  let first = encrypt(counter);
  // Only AES-256 takes key words from blocks 4 and 5.
  let second = if N == 15 {
    encrypt(_mm_or_si128(counter, _mm_cvtsi32_si128(4)))
  } else {
    first
  };
  // The low half of each block, in order.
  let keys = _mm512_permutex2var_epi64(first, _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0), second);
  let encryption_key = [
    _mm512_extracti32x4_epi32::<1>(keys),
    _mm512_extracti32x4_epi32::<2>(keys),
  ];
  (_mm512_castsi512_si128(keys), encryption_key)
}

/// [`gcmsiv_derive_keys`] with AES-NI alone.
///
/// # Safety
/// The CPU must support AES-NI.
#[cfg(feature = "aes-gcm-siv")]
#[target_feature(enable = "aes,sse2")]
#[inline]
pub(in crate::aead) fn gcmsiv_derive_keys_aesni<const N: usize>(
  master: &NiRoundKeys<N>,
  nonce: __m128i,
) -> (__m128i, [__m128i; 2]) {
  let counter = _mm_slli_si128::<4>(nonce);
  let block = |index| _mm_or_si128(counter, _mm_cvtsi32_si128(index));
  let low_halves = |a, b| _mm_unpacklo_epi64(a, b);
  // Only AES-256 takes key words from blocks 4 and 5.
  if N == 15 {
    let [a, b, c, d, e, f] = encrypt_6_sse(master, [0, 1, 2, 3, 4, 5].map(block));
    (low_halves(a, b), [low_halves(c, d), low_halves(e, f)])
  } else {
    let [a, b, c, d] = encrypt_4_sse(master, [0, 1, 2, 3].map(block));
    (low_halves(a, b), [low_halves(c, d), _mm_setzero_si128()])
  }
}

/// The counter `blocks` blocks after `counter`, whose low word counts modulo 2^32.
#[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
#[inline(always)]
fn ahead(counter: __m128i, blocks: i32) -> __m128i {
  // SAFETY: SSE2 is the x86-64 baseline.
  unsafe { _mm_add_epi32(counter, _mm_cvtsi32_si128(blocks)) }
}

/// XOR `stream` into `bytes`. Returns the block before and after.
#[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
#[inline(always)]
fn xor_block(bytes: &mut [u8; 16], stream: __m128i) -> (__m128i, __m128i) {
  let input = m128(u128::from_ne_bytes(*bytes));
  // SAFETY: SSE2 is the x86-64 baseline.
  let output = unsafe { _mm_xor_si128(input, stream) };
  *bytes = from_m128(output).to_ne_bytes();
  (input, output)
}

/// XOR the AES stream of the counters from `counter` on into `rest`, which has less than 64 bytes.
///
/// `block` makes the AES input of a counter. `each` takes every block of `rest` before and after, the
/// last one with zero padding.
///
/// # Safety
/// The caller must establish AES-NI, and enable it for itself: this function inlines.
#[cfg(any(feature = "aes-gcm", feature = "aes-gcm-siv"))]
#[inline(always)]
unsafe fn ctr32_xor_rest<const N: usize>(
  keys: &NiRoundKeys<N>,
  mut counter: __m128i,
  rest: &mut [u8],
  block: impl Fn(__m128i) -> __m128i,
  mut each: impl FnMut((__m128i, __m128i)),
) {
  // SAFETY: the caller establishes AES-NI, and SSE2 is the x86-64 baseline.
  unsafe {
    // The states do not depend on each other, so an out-of-order CPU overlaps them.
    let (blocks, tail) = rest.as_chunks_mut::<16>();
    for bytes in blocks {
      let [stream] = encrypt_1_sse(keys, [block(counter)]);
      each(xor_block(bytes, stream));
      counter = ahead(counter, 1);
    }
    if !tail.is_empty() {
      let [stream] = encrypt_1_sse(keys, [block(counter)]);
      // The unused stream stays in its register.
      let len = _mm_set1_epi8(tail.len().to_le_bytes()[0].cast_signed());
      let used = _mm_cmpgt_epi8(len, _mm_set_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0));
      let input = m128(padded_block(tail).swap_bytes());
      let output = _mm_xor_si128(input, _mm_and_si128(stream, used));
      // A loop over the bytes of the vector stores it on the stack without SSE4.1.
      write_head(&from_m128(output).to_ne_bytes(), tail.as_mut_ptr(), tail.len());
      each((input, output));
    }
  }
}

/// AES-GCM-SIV CTR from the block `counter` on with AES-NI, for any length. The counter is the first
/// word of the block, little-endian, and wraps modulo 2^32 (RFC 8452 section 4).
///
/// # Safety
/// The CPU must support AES-NI.
#[cfg(feature = "aes-gcm-siv")]
#[target_feature(enable = "aes,sse2")]
#[inline]
pub(in crate::aead) fn ctr32_le_xor<const N: usize>(keys: &NiRoundKeys<N>, mut counter: __m128i, data: &mut [u8]) {
  let (groups, rest) = data.as_chunks_mut::<64>();
  for group in groups {
    let streams = encrypt_4_sse(keys, [0, 1, 2, 3].map(|lane| ahead(counter, lane)));
    for (bytes, stream) in group.as_chunks_mut::<16>().0.iter_mut().zip(streams) {
      xor_block(bytes, stream);
    }
    counter = ahead(counter, 4);
  }
  // SAFETY: this function enables AES-NI.
  unsafe { ctr32_xor_rest(keys, counter, rest, |counter| counter, |_| {}) };
}

/// Seal or open `data` in place with AES-NI and PCLMULQDQ, in one pass.
///
/// This folds the padded `aad` and then the padded ciphertext into the GHASH value `acc`, a big-endian
/// number. The length block, if given, ends the message, and `acc` then becomes the tag.
/// `counter_block` is the block of the first counter, and `h_powers_rev` is `[H^4, H^3, H^2, H]`.
///
/// Out of line, because code with AVX must not hold its SSE instructions. Review its emitted code for
/// spills on each target.
///
/// # Safety
/// The CPU must support AES-NI, PCLMULQDQ, and SSSE3.
#[cfg(feature = "aes-gcm")]
#[target_feature(enable = "aes,pclmulqdq,sse2,ssse3")]
#[inline(never)]
pub(in crate::aead) fn gcm_pass<const N: usize, const OPEN: bool>(
  keys: &NiRoundKeys<N>,
  h_powers_rev: &[u128; 4],
  counter_block: &[u8; 16],
  acc: &mut u128,
  aad: &[u8],
  data: &mut [u8],
  lengths: Option<&[u8; 16]>,
) {
  // Both GHASH and the counter take a block as a big-endian number.
  let reverse = |block| reverse_bytes(block);
  let number = |block: &[u8; 16]| reverse(m128(u128::from_ne_bytes(*block)));
  let mut counter = number(counter_block);

  let mut ghash = X86Polyval::new(h_powers_rev, x86_absorb::<true>(m128(*acc), h_powers_rev, aad, None), 0);
  let (groups, rest) = data.as_chunks_mut::<64>();
  for index in 0..groups.len() {
    let streams = encrypt_4_sse(keys, [0, 1, 2, 3].map(|lane| reverse(ahead(counter, lane))));
    counter = ahead(counter, 4);
    if OPEN {
      ghash.absorb_group::<true>(&groups[index]);
    }
    for (bytes, stream) in groups[index].as_chunks_mut::<16>().0.iter_mut().zip(streams) {
      xor_block(bytes, stream);
    }
    // The ciphertext of this group waits for AES, and its GHASH would wait with it and fill the
    // scheduler of the CPU. The ciphertext of the group before is ready.
    if !OPEN && index > 0 {
      ghash.absorb_group::<true>(&groups[index.strict_sub(1)]);
    }
  }

  // The mask of the tag comes before the last blocks. After their GHASH, it would delay the tag.
  let mut mask = _mm_setzero_si128();
  if lengths.is_some() {
    let first = _mm_castps_si128(_mm_move_ss(
      _mm_castsi128_ps(counter),
      _mm_castsi128_ps(_mm_cvtsi32_si128(1)),
    ));
    let [block] = encrypt_1_sse(keys, [reverse(first)]);
    mask = reverse(block);
  }
  if !OPEN && let Some(group) = groups.last() {
    ghash.absorb_group::<true>(group);
  }
  let blocks = rest.len().div_ceil(16).strict_add(usize::from(lengths.is_some()));
  let mut ghash = X86Polyval::new(h_powers_rev, ghash.finish(), blocks);
  // SAFETY: this function enables AES-NI.
  unsafe {
    ctr32_xor_rest(keys, counter, rest, reverse, |(input, output)| {
      ghash.absorb(reverse(if OPEN { input } else { output }));
    });
  }
  if let Some(lengths) = lengths {
    ghash.absorb(number(lengths));
  }
  *acc = from_m128(_mm_xor_si128(ghash.finish(), mask));
}

/// Run a sequence of AES-128 blocks inside the AES-NI target-feature scope.
///
/// # Safety
/// Caller must ensure the CPU supports AES-NI (`target_feature = "aes"`).
#[cfg(any(feature = "aes-gcm", feature = "aes-siv"))]
#[target_feature(enable = "aes,sse2")]
pub(super) unsafe fn serial_128<W: super::Aes128Serial>(keys: &Ni128RoundKeys, work: W) -> W::Output {
  // SAFETY: the closure inherits this function's AES-NI + SSE2 scope. Each unaligned load and
  // store covers one complete 16-byte block value.
  work.run(|left, right| unsafe {
    let mut output = [0u8; 16];
    let block = _mm_xor_si128(
      _mm_loadu_si128(left.as_ptr().cast()),
      _mm_loadu_si128(right.as_ptr().cast()),
    );
    let [state] = encrypt_1_sse(keys, [block]);
    _mm_storeu_si128(output.as_mut_ptr().cast(), state);
    output
  })
}

/// Expand an AES-128 key into the schedule of the equivalent inverse cipher (FIPS 197 section 5.3.5).
///
/// The schedule is the encryption schedule reversed, with InvMixColumns applied to the nine middle
/// round keys, which is the form that `aesdec` consumes.
///
/// # Safety
/// The CPU must support AES-NI and SSSE3.
#[cfg(feature = "aes-gcm")]
#[target_feature(enable = "aes,ssse3")]
pub(super) fn expand_decrypt_key_128(key: &[u8; 16]) -> Ni128RoundKeys {
  // SAFETY: this function enables AES-NI and SSSE3.
  let mut keys: Ni128RoundKeys = unsafe { expand_key(load_key::<11>(key)) };
  keys.rk.reverse();
  for round_key in &mut keys.rk[1..10] {
    *round_key = _mm_aesimc_si128(*round_key);
  }
  keys
}

/// Decrypt a single 16-byte block using AES-128 with AES-NI.
///
/// # Safety
/// Caller must ensure the CPU supports AES-NI (`target_feature = "aes"`), and `keys` must come
/// from [`expand_decrypt_key_128`].
#[cfg(feature = "aes-gcm")]
#[target_feature(enable = "aes,sse2")]
pub(super) unsafe fn decrypt_block_128(keys: &Ni128RoundKeys, block: &mut [u8; 16]) {
  // SAFETY: target_feature gate guarantees AES-NI + SSE2. The fixed-size block
  // supplies one complete unaligned load and store.
  unsafe {
    let k = &keys.rk;
    let mut state = _mm_xor_si128(_mm_loadu_si128(block.as_ptr().cast()), k[0]);
    state = _mm_aesdec_si128(state, k[1]);
    state = _mm_aesdec_si128(state, k[2]);
    state = _mm_aesdec_si128(state, k[3]);
    state = _mm_aesdec_si128(state, k[4]);
    state = _mm_aesdec_si128(state, k[5]);
    state = _mm_aesdec_si128(state, k[6]);
    state = _mm_aesdec_si128(state, k[7]);
    state = _mm_aesdec_si128(state, k[8]);
    state = _mm_aesdec_si128(state, k[9]);
    state = _mm_aesdeclast_si128(state, k[10]);
    _mm_storeu_si128(block.as_mut_ptr().cast(), state);
  }
}

/// Encrypt independent AES blocks in four-way AES-NI batches.
///
/// Out of line, because code with AVX must not hold its SSE instructions.
///
/// # Safety
/// Caller must ensure the CPU supports AES-NI (`target_feature = "aes"`).
#[cfg(any(test, feature = "aes-gcm", feature = "aes-gcm-siv", feature = "aes-siv"))]
#[target_feature(enable = "aes,sse2")]
#[inline(never)]
pub(super) unsafe fn encrypt_blocks<const N: usize>(keys: &NiRoundKeys<N>, blocks: &mut [[u8; 16]]) {
  // SAFETY: AES-NI + SSE2 are enabled. Every load and store is through a complete initialized
  // block reference, and four-block batches hold disjoint mutable elements.
  unsafe {
    let (batches, remainder) = blocks.as_chunks_mut::<4>();
    for batch in batches {
      let states = batch.each_ref().map(|block| _mm_loadu_si128(block.as_ptr().cast()));
      for (block, state) in batch.iter_mut().zip(encrypt_4_sse(keys, states)) {
        _mm_storeu_si128(block.as_mut_ptr().cast(), state);
      }
    }
    for block in remainder {
      let [state] = encrypt_1_sse(keys, [_mm_loadu_si128(block.as_ptr().cast())]);
      _mm_storeu_si128(block.as_mut_ptr().cast(), state);
    }
  }
}

/// Encrypt independent AES blocks in sixteen-way VAES-512 batches.
///
/// # Safety
/// Caller must ensure the CPU and OS support AES-NI, VAES, AVX-512F, and AVX-512VL.
#[cfg(any(test, feature = "aes-gcm", feature = "aes-gcm-siv", feature = "aes-siv"))]
#[target_feature(enable = "aes,sse2,avx512f,avx512vl,vaes")]
pub(super) unsafe fn encrypt_blocks_vaes512<const N: usize>(keys: &NiRoundKeys<N>, blocks: &mut [[u8; 16]]) {
  // SAFETY: required target features are enabled. Each 256-byte batch contains sixteen complete,
  // initialized, disjoint blocks; the four unaligned vector loads and stores stay within it.
  unsafe {
    let (batches, remainder) = blocks.as_chunks_mut::<16>();
    for batch in batches {
      let ptr = batch.as_mut_ptr().cast::<u8>();
      let b0 = _mm512_loadu_si512(ptr.cast());
      let b1 = _mm512_loadu_si512(ptr.add(64).cast());
      let b2 = _mm512_loadu_si512(ptr.add(128).cast());
      let b3 = _mm512_loadu_si512(ptr.add(192).cast());
      let (b0, b1, b2, b3) = encrypt_16blocks(keys, b0, b1, b2, b3);
      _mm512_storeu_si512(ptr.cast(), b0);
      _mm512_storeu_si512(ptr.add(64).cast(), b1);
      _mm512_storeu_si512(ptr.add(128).cast(), b2);
      _mm512_storeu_si512(ptr.add(192).cast(), b3);
    }
    encrypt_blocks(keys, remainder);
  }
}
