use core::arch::x86_64::*;

/// AES round keys stored as `N` × 128-bit values for AES-NI: 11 for AES-128 and 15 for AES-256.
#[repr(C, align(16))]
pub(in crate::aead) struct NiRoundKeys<const N: usize> {
  rk: [__m128i; N],
}

/// The AES-128 schedule: 11 round keys, 10 rounds.
#[cfg(any(feature = "aes-gcm", feature = "aes-siv"))]
pub(in crate::aead) type Ni128RoundKeys = NiRoundKeys<11>;

impl<const N: usize> NiRoundKeys<N> {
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

  /// Clear all round keys with `ct::zeroize`.
  pub(super) fn zeroize(&mut self) {
    // SAFETY: `self.rk` is a valid, aligned, fully-initialized [__m128i; N].
    // Reinterpreting as a byte slice for zeroization is sound.
    let bytes = unsafe { core::slice::from_raw_parts_mut(self.rk.as_mut_ptr().cast::<u8>(), N.strict_mul(16)) };
    crate::traits::ct::zeroize(bytes);
  }
}

impl<const N: usize> Drop for NiRoundKeys<N> {
  fn drop(&mut self) {
    self.zeroize();
  }
}

/// The blocks of an AES-128 (`N` = 11) or AES-256 (`N` = 15) key, for [`expand_key`]. The second
/// block of an AES-128 key is zero.
#[inline(always)]
pub(super) fn load_key<const N: usize>(key: &[u8]) -> [__m128i; 2] {
  assert_eq!(key.len(), NiRoundKeys::<N>::KEY_BLOCKS.strict_mul(16));
  // SAFETY: SSE2 is the x86-64 baseline, and each load covers 16 bytes.
  unsafe {
    let mut blocks = [_mm_setzero_si128(); 2];
    for (block, bytes) in blocks.iter_mut().zip(key.as_chunks::<16>().0) {
      *block = _mm_loadu_si128(bytes.as_ptr().cast());
    }
    blocks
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

/// Encrypt 4 blocks in parallel using classic AES-NI.
///
/// # Safety
/// Caller must ensure AES-NI and SSE2 are available.
#[cfg(any(test, feature = "aes-gcm", feature = "aes-gcm-siv", feature = "aes-siv"))]
#[target_feature(enable = "aes,sse2")]
#[inline]
pub(super) unsafe fn encrypt_4blocks_aesni<const N: usize>(
  keys: &NiRoundKeys<N>,
  b0: __m128i,
  b1: __m128i,
  b2: __m128i,
  b3: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
  let k = &keys.rk;
  let rk0 = k[0];
  let mut s0 = _mm_xor_si128(b0, rk0);
  let mut s1 = _mm_xor_si128(b1, rk0);
  let mut s2 = _mm_xor_si128(b2, rk0);
  let mut s3 = _mm_xor_si128(b3, rk0);

  for &rk in &k[1..N.strict_sub(1)] {
    s0 = _mm_aesenc_si128(s0, rk);
    s1 = _mm_aesenc_si128(s1, rk);
    s2 = _mm_aesenc_si128(s2, rk);
    s3 = _mm_aesenc_si128(s3, rk);
  }

  let last = k[N.strict_sub(1)];
  (
    _mm_aesenclast_si128(s0, last),
    _mm_aesenclast_si128(s1, last),
    _mm_aesenclast_si128(s2, last),
    _mm_aesenclast_si128(s3, last),
  )
}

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

/// Run a sequence of dependent AES-128 blocks inside the AES-NI target-feature scope.
///
/// # Safety
/// Caller must ensure the CPU supports AES-NI (`target_feature = "aes"`).
#[cfg(feature = "aes-gcm")]
#[target_feature(enable = "aes,sse2")]
pub(super) unsafe fn serial_128<W: super::Aes128Serial>(keys: &Ni128RoundKeys, work: W) -> W::Output {
  // SAFETY: the closure inherits this function's AES-NI + SSE2 scope. Each unaligned load and
  // store covers one complete 16-byte block value.
  work.run(|block| unsafe {
    let mut output = [0u8; 16];
    _mm_storeu_si128(
      output.as_mut_ptr().cast(),
      encrypt_state(keys, _mm_loadu_si128(block.as_ptr().cast())),
    );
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
/// # Safety
/// Caller must ensure the CPU supports AES-NI (`target_feature = "aes"`).
#[cfg(any(test, feature = "aes-gcm", feature = "aes-gcm-siv", feature = "aes-siv"))]
#[target_feature(enable = "aes,sse2")]
pub(super) unsafe fn encrypt_blocks<const N: usize>(keys: &NiRoundKeys<N>, blocks: &mut [[u8; 16]]) {
  // SAFETY: AES-NI + SSE2 are enabled. Every load and store is through a complete initialized
  // block reference, and four-block batches hold disjoint mutable elements.
  unsafe {
    let (batches, remainder) = blocks.as_chunks_mut::<4>();
    for batch in batches {
      let b0 = _mm_loadu_si128(batch[0].as_ptr().cast());
      let b1 = _mm_loadu_si128(batch[1].as_ptr().cast());
      let b2 = _mm_loadu_si128(batch[2].as_ptr().cast());
      let b3 = _mm_loadu_si128(batch[3].as_ptr().cast());
      let (b0, b1, b2, b3) = encrypt_4blocks_aesni(keys, b0, b1, b2, b3);
      _mm_storeu_si128(batch[0].as_mut_ptr().cast(), b0);
      _mm_storeu_si128(batch[1].as_mut_ptr().cast(), b1);
      _mm_storeu_si128(batch[2].as_mut_ptr().cast(), b2);
      _mm_storeu_si128(batch[3].as_mut_ptr().cast(), b3);
    }
    for block in remainder {
      let state = encrypt_state(keys, _mm_loadu_si128(block.as_ptr().cast()));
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

/// XOR a serial block stream into `state` and AES-128-encrypt after every block.
///
/// # Safety
/// Caller must ensure the CPU supports AES-NI (`target_feature = "aes"`).
#[cfg(feature = "aes-siv")]
#[target_feature(enable = "aes,sse2")]
pub(super) unsafe fn xor_encrypt_blocks_128(keys: &Ni128RoundKeys, state: &mut [u8; 16], blocks: &[[u8; 16]]) {
  // SAFETY: AES-NI + SSE2 are enabled. Inputs are complete initialized blocks; the only write is
  // the final fixed-size state store. The loop count depends solely on public input length.
  unsafe {
    let mut chain = _mm_loadu_si128(state.as_ptr().cast());
    for block in blocks {
      chain = _mm_xor_si128(chain, _mm_loadu_si128(block.as_ptr().cast()));
      chain = encrypt_state(keys, chain);
    }
    _mm_storeu_si128(state.as_mut_ptr().cast(), chain);
  }
}
