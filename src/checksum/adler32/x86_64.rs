//! x86-64 Adler-32 kernels: SSSE3, AVX2, and AVX-512 VNNI.
//!
//! Every kernel keeps the block sums of [`super::blocks`] in vector lanes: `bytes` from `psadbw`,
//! and `weighted` from `pmaddubsw` and `pmaddwd`, or from `vpdpbusd`. On long inputs the VNNI
//! kernel takes the blocks in pairs and aligns its loads ([`adler32_avx512_vnni_pairs`]).
//!
//! # Safety
//!
//! Each kernel is a `#[target_feature]` function; callers must establish its features. The
//! `_safe` wrappers rely on the dispatcher to select them only on CPUs that have those features:
//! [`KERNELS`] pairs each one with the capabilities that it requires.

use core::arch::x86_64::*;

use super::Adler32Fn;
use super::{
  blocks::{BLOCK, CHUNK_BLOCKS, Step, WEIGHTS, finish, fold},
  portable,
};
use crate::platform::{Caps, caps::x86};

/// One x86-64 kernel: its required capabilities, entry point, and canonical name.
pub(in crate::checksum) struct Kernel {
  pub(in crate::checksum) requires: Caps,
  /// Callable only on a CPU whose cached detection reports `requires`.
  pub(in crate::checksum) update: Adler32Fn,
  pub(in crate::checksum) name: &'static str,
}

/// The x86-64 kernels, fastest first. Each `requires` holds every capability whose instructions
/// its kernel's `#[target_feature]` set enables; detection reports a capability only with the
/// features that it implies.
pub(in crate::checksum) const KERNELS: [Kernel; 3] = [
  Kernel {
    requires: x86::AVX512F.union(x86::AVX512BW).union(x86::AVX512VNNI),
    update: adler32_avx512_vnni_safe,
    name: "x86_64/avx512-vnni",
  },
  Kernel {
    requires: x86::AVX2,
    update: adler32_avx2_safe,
    name: "x86_64/avx2",
  },
  Kernel {
    requires: x86::SSSE3,
    update: adler32_ssse3_safe,
    name: "x86_64/ssse3",
  },
];

/// The fastest kernel that a CPU with `caps` can run, or `None` without SSSE3.
#[inline]
pub(in crate::checksum) fn select(caps: Caps) -> Option<&'static Kernel> {
  KERNELS.iter().find(|kernel| caps.has(kernel.requires))
}

/// The `bytes` and `prefix` lanes are 64-bit and cannot overflow. A 32-bit `weighted` lane gains
/// at most `255·616` per block: SSSE3 adds four products of a 16-byte vector to each lane, whose
/// largest weights are 64 to 61, 48 to 45, 32 to 29, and 16 to 13, which total 616. `pmaddubsw`
/// adds two adjacent products of at most `255·(64 + 63) = 32385`, below `i16::MAX`.
const _: () = assert!(255 * 616 * CHUNK_BLOCKS <= i32::MAX as usize);

/// Inputs below this length take [`adler32_avx2_short`] on every AVX2 and VNNI CPU. It folds its
/// lanes without chunks, in 32 bits: such an input's byte sum stays below `255·192` and its
/// weighted sum below `255·Σ (n - j) < 2^23`, so `b` stays below 2^25 from any reduced start.
/// The 256-bit and 512-bit chunk setup and reductions cost more than these few blocks.
const SHORT_LEN: usize = 4 * BLOCK;

/// The halves of [`WEIGHTS`] for 32-byte vectors.
fn weight_halves() -> &'static [[u8; 32]] {
  WEIGHTS.as_chunks::<32>().0
}

/// The quarters of [`WEIGHTS`] for 16-byte vectors.
fn weight_quarters() -> &'static [[u8; 16]] {
  WEIGHTS.as_chunks::<16>().0
}

// SSSE3

/// # Safety
/// Calling outside an SSSE3-enabled function requires SSSE3 support.
#[inline]
#[target_feature(enable = "ssse3")]
fn load128(bytes: &[u8; 16]) -> __m128i {
  // SAFETY: `bytes` is 16 readable bytes, and this load has no alignment requirement.
  unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
}

/// # Safety
/// Calling outside an SSSE3-enabled function requires SSSE3 support.
#[inline]
#[target_feature(enable = "ssse3")]
fn load_weights128(weights: &[u8; 16]) -> __m128i {
  // SAFETY: `weights` is 16 readable bytes, and this load has no alignment requirement.
  unsafe { _mm_loadu_si128(weights.as_ptr().cast()) }
}

/// The sums of the 64-bit lanes of `bytes` and of `weighted`.
///
/// # Safety
/// Calling outside an SSSE3-enabled function requires SSSE3 support.
#[inline]
#[target_feature(enable = "ssse3")]
fn sum_lanes128(bytes: __m128i, weighted: __m128i) -> (u64, u64) {
  let sums = _mm_add_epi64(_mm_unpacklo_epi64(bytes, weighted), _mm_unpackhi_epi64(bytes, weighted));
  (
    _mm_cvtsi128_si64(sums).cast_unsigned(),
    _mm_cvtsi128_si64(_mm_unpackhi_epi64(sums, sums)).cast_unsigned(),
  )
}

/// Widen the four 32-bit lanes of `v` into two 64-bit sums of lane pairs.
///
/// # Safety
/// Calling outside an SSSE3-enabled function requires SSSE3 support.
#[inline]
#[target_feature(enable = "ssse3")]
fn widen_u32x4(v: __m128i) -> __m128i {
  _mm_add_epi64(_mm_srli_epi64::<32>(v), _mm_and_si128(v, _mm_set1_epi64x(0xffff_ffff)))
}

/// The byte sum and the weighted sum of the whole 16-byte steps of a tail, for [`finish`]. Every
/// x86-64 kernel takes this step: a tail has at most three of them.
///
/// `pmaddubsw` adds two adjacent products of at most `255·(48 + 47)`, below `i16::MAX`.
///
/// # Safety
/// Calling outside an SSSE3-enabled function requires SSSE3 support.
#[inline]
#[target_feature(enable = "ssse3")]
fn step_sums128(steps: &[Step], weights: &[Step]) -> (u32, u32) {
  let zero = _mm_setzero_si128();
  let ones = _mm_set1_epi16(1);
  let (mut bytes, mut weighted) = (zero, zero);
  for (step, weight) in steps.iter().zip(weights) {
    let v = load128(step);
    bytes = _mm_add_epi64(bytes, _mm_sad_epu8(v, zero));
    weighted = _mm_add_epi32(
      weighted,
      _mm_madd_epi16(_mm_maddubs_epi16(v, load_weights128(weight)), ones),
    );
  }
  let (bytes, weighted) = sum_lanes128(bytes, widen_u32x4(weighted));
  (
    u32::try_from(bytes).expect("a tail's byte sum fits in 32 bits"),
    u32::try_from(weighted).expect("a tail's weighted sum fits in 32 bits"),
  )
}

/// [`finish`] with [`step_sums128`], out of line for every x86-64 kernel.
///
/// # Safety
/// Calling outside an SSSE3-enabled function requires SSSE3 support.
#[inline(never)]
#[target_feature(enable = "ssse3")]
fn finish128(adler: u32, tail: &[u8]) -> u32 {
  finish(adler, tail, |steps, weights| step_sums128(steps, weights))
}

/// # Safety
/// Calling outside an SSSE3-enabled function requires SSSE3 support.
#[target_feature(enable = "ssse3")]
fn adler32_ssse3(mut adler: u32, data: &[u8]) -> u32 {
  let (blocks, tail) = data.as_chunks::<BLOCK>();
  let quarters = weight_quarters();
  let weights = [
    load_weights128(&quarters[0]),
    load_weights128(&quarters[1]),
    load_weights128(&quarters[2]),
    load_weights128(&quarters[3]),
  ];
  let zero = _mm_setzero_si128();
  let ones = _mm_set1_epi16(1);
  for chunk in blocks.chunks(CHUNK_BLOCKS) {
    let mut bytes = zero;
    let mut prefix = zero;
    let mut weighted = zero;
    for block in chunk {
      prefix = _mm_add_epi64(prefix, bytes);
      let (mut block_bytes, mut block_weighted) = (zero, zero);
      for (quarter, &weight) in block.as_chunks::<16>().0.iter().zip(&weights) {
        let v = load128(quarter);
        block_bytes = _mm_add_epi64(block_bytes, _mm_sad_epu8(v, zero));
        block_weighted = _mm_add_epi32(block_weighted, _mm_madd_epi16(_mm_maddubs_epi16(v, weight), ones));
      }
      bytes = _mm_add_epi64(bytes, block_bytes);
      weighted = _mm_add_epi32(weighted, block_weighted);
    }
    let weighted = _mm_add_epi64(_mm_slli_epi64::<6>(prefix), widen_u32x4(weighted));
    adler = fold(adler, chunk.len().strict_mul(BLOCK), sum_lanes128(bytes, weighted));
  }
  if tail.is_empty() { adler } else { finish128(adler, tail) }
}

/// Safe wrapper for the SSSE3 kernel.
#[inline]
pub(in crate::checksum) fn adler32_ssse3_safe(adler: u32, data: &[u8]) -> u32 {
  // SAFETY: The dispatcher selects this kernel only when cached detection reports SSSE3.
  unsafe { adler32_ssse3(adler, data) }
}

// AVX2

/// # Safety
/// Calling outside an AVX2-enabled function requires AVX2 support.
#[inline]
#[target_feature(enable = "avx2")]
fn load256(bytes: &[u8; 32]) -> __m256i {
  // SAFETY: `bytes` is 32 readable bytes, and this load has no alignment requirement.
  unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) }
}

/// # Safety
/// Calling outside an AVX2-enabled function requires AVX2 support.
#[inline]
#[target_feature(enable = "avx2")]
fn load_weights256(weights: &[u8; 32]) -> __m256i {
  // SAFETY: `weights` is 32 readable bytes, and this load has no alignment requirement.
  unsafe { _mm256_loadu_si256(weights.as_ptr().cast()) }
}

/// The sums of the 64-bit lanes of `bytes` and of `weighted`.
///
/// # Safety
/// Calling outside an AVX2-enabled function requires AVX2 support.
#[inline]
#[target_feature(enable = "avx2")]
fn sum_lanes256(bytes: __m256i, weighted: __m256i) -> (u64, u64) {
  let sums = _mm256_add_epi64(
    _mm256_unpacklo_epi64(bytes, weighted),
    _mm256_unpackhi_epi64(bytes, weighted),
  );
  let sums = _mm_add_epi64(_mm256_castsi256_si128(sums), _mm256_extracti128_si256::<1>(sums));
  (
    _mm_cvtsi128_si64(sums).cast_unsigned(),
    _mm_extract_epi64::<1>(sums).cast_unsigned(),
  )
}

/// The sums of the 32-bit lanes of `bytes` and of `weighted`.
///
/// # Safety
/// Calling outside an AVX2-enabled function requires AVX2 support.
#[inline]
#[target_feature(enable = "avx2")]
fn sum_lanes32x8(bytes: __m256i, weighted: __m256i) -> (u32, u32) {
  let sums = _mm256_hadd_epi32(bytes, weighted);
  let sums = _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256::<1>(sums));
  let sums = _mm_hadd_epi32(sums, sums);
  (
    _mm_cvtsi128_si32(sums).cast_unsigned(),
    _mm_extract_epi32::<1>(sums).cast_unsigned(),
  )
}

/// One block's byte sums, in 64-bit lanes, and weighted sums, in 32-bit lanes.
///
/// # Safety
/// Calling outside an AVX2-enabled function requires AVX2 support.
#[inline]
#[target_feature(enable = "avx2")]
fn block_sums256(block: &[u8; BLOCK], weights: &[__m256i; 2]) -> (__m256i, __m256i) {
  let zero = _mm256_setzero_si256();
  let ones = _mm256_set1_epi16(1);
  let (mut bytes, mut weighted) = (zero, zero);
  for (half, &weight) in block.as_chunks::<32>().0.iter().zip(weights) {
    let v = load256(half);
    bytes = _mm256_add_epi64(bytes, _mm256_sad_epu8(v, zero));
    weighted = _mm256_add_epi32(weighted, _mm256_madd_epi16(_mm256_maddubs_epi16(v, weight), ones));
  }
  (bytes, weighted)
}

/// Widen the eight 32-bit lanes of `v` into four 64-bit sums of lane pairs.
///
/// # Safety
/// Calling outside an AVX2-enabled function requires AVX2 support.
#[inline]
#[target_feature(enable = "avx2")]
fn widen_u32x8(v: __m256i) -> __m256i {
  _mm256_add_epi64(
    _mm256_srli_epi64::<32>(v),
    _mm256_and_si256(v, _mm256_set1_epi64x(0xffff_ffff)),
  )
}

/// # Safety
/// Calling outside an AVX2-enabled function requires AVX2 support.
#[target_feature(enable = "avx2")]
fn adler32_avx2(mut adler: u32, data: &[u8]) -> u32 {
  let (blocks, tail) = data.as_chunks::<BLOCK>();
  let halves = weight_halves();
  let weights = [load_weights256(&halves[0]), load_weights256(&halves[1])];
  let zero = _mm256_setzero_si256();
  for chunk in blocks.chunks(CHUNK_BLOCKS) {
    let mut bytes = zero;
    let mut prefix = zero;
    let mut weighted = zero;
    for block in chunk {
      prefix = _mm256_add_epi64(prefix, bytes);
      let (block_bytes, block_weighted) = block_sums256(block, &weights);
      bytes = _mm256_add_epi64(bytes, block_bytes);
      weighted = _mm256_add_epi32(weighted, block_weighted);
    }
    let weighted = _mm256_add_epi64(_mm256_slli_epi64::<6>(prefix), widen_u32x8(weighted));
    adler = fold(adler, chunk.len().strict_mul(BLOCK), sum_lanes256(bytes, weighted));
  }
  if tail.is_empty() { adler } else { finish128(adler, tail) }
}

/// Adler-32 of an input shorter than [`SHORT_LEN`], without chunks.
///
/// # Safety
/// Calling outside an AVX2-enabled function requires AVX2 support.
#[target_feature(enable = "avx2")]
fn adler32_avx2_short(adler: u32, data: &[u8]) -> u32 {
  debug_assert!(data.len() < SHORT_LEN);
  let (blocks, tail) = data.as_chunks::<BLOCK>();
  // An input shorter than a block goes straight to the tail steps.
  if blocks.is_empty() {
    return finish128(adler, tail);
  }
  let halves = weight_halves();
  let weights = [load_weights256(&halves[0]), load_weights256(&halves[1])];
  let zero = _mm256_setzero_si256();
  // The `bytes` lanes hold sums below 2^32 in the low halves of 64-bit lanes, so 32-bit lane
  // arithmetic keeps their high halves zero.
  let (mut bytes, mut prefix, mut weighted) = (zero, zero, zero);
  // `b` gains the starting `a` once per byte.
  let mut start_a_terms = 0u32;
  for block in blocks {
    prefix = _mm256_add_epi32(prefix, bytes);
    let (block_bytes, block_weighted) = block_sums256(block, &weights);
    bytes = _mm256_add_epi32(bytes, block_bytes);
    weighted = _mm256_add_epi32(weighted, block_weighted);
    start_a_terms = start_a_terms.strict_add((adler & 0xffff).strict_mul(64));
  }
  let (bytes, weighted) = sum_lanes32x8(bytes, _mm256_add_epi32(_mm256_slli_epi32::<6>(prefix), weighted));
  let a = (adler & 0xffff).strict_add(bytes);
  let b = (adler >> 16).strict_add(start_a_terms).strict_add(weighted);
  let adler = ((b % portable::MOD) << 16) | (a % portable::MOD);
  if tail.is_empty() { adler } else { finish128(adler, tail) }
}

/// Safe wrapper for the AVX2 kernel.
///
/// The length check sits here, ahead of both `#[target_feature]` functions, so a short input
/// pays only the compare and a jump.
#[inline]
pub(in crate::checksum) fn adler32_avx2_safe(adler: u32, data: &[u8]) -> u32 {
  if data.len() < SHORT_LEN {
    // SAFETY: The dispatcher selects this kernel only when cached detection reports AVX2.
    return unsafe { adler32_avx2_short(adler, data) };
  }
  // SAFETY: The dispatcher selects this kernel only when cached detection reports AVX2.
  unsafe { adler32_avx2(adler, data) }
}

// AVX-512 VNNI

/// # Safety
/// Calling outside an AVX-512F-enabled function requires AVX-512F support.
#[inline]
#[target_feature(enable = "avx512f")]
fn load512(bytes: &[u8; 64]) -> __m512i {
  // SAFETY: `bytes` is 64 readable bytes, and this load has no alignment requirement.
  unsafe { _mm512_loadu_si512(bytes.as_ptr().cast()) }
}

/// # Safety
/// Calling outside an AVX-512F-enabled function requires AVX-512F support.
#[inline]
#[target_feature(enable = "avx512f")]
fn load_weights512() -> __m512i {
  // SAFETY: `WEIGHTS` is 64 readable bytes, and this load has no alignment requirement.
  unsafe { _mm512_loadu_si512(WEIGHTS.as_ptr().cast()) }
}

/// Inputs from this length take [`adler32_avx512_vnni_pairs`], whose pairs save more than their
/// setup costs.
const LONG_LEN: usize = 2048;

/// Inputs longer than a 32 KiB L1 data cache align the loads of [`adler32_avx512_vnni_pairs`].
///
/// A load across two cache lines reads both. From L1 that costs almost nothing, but from L2 it
/// costs about a fifth of the throughput on Xeon 6975P-C. The aligning head, and the tail that it
/// moves, cost a few nanoseconds.
const ALIGNED_MIN: usize = 32 * 1024;

/// Bytes per step of [`adler32_avx512_vnni_pairs`]: two blocks.
const PAIR: usize = 2 * BLOCK;

/// Pairs per chunk of [`adler32_avx512_vnni_pairs`]: the span of [`CHUNK_BLOCKS`] blocks.
const CHUNK_PAIRS: usize = CHUNK_BLOCKS / 2;

/// The weights of [`adler32_avx512_vnni_pairs`]: `127 - i` for byte `i` of a pair, then a block of
/// zeros.
///
/// Byte `i` of a pair is `128 - i` bytes from the pair's end. A weight one smaller keeps the
/// largest in the signed bytes of `vpdpbusd`; the kernel adds the missing `x` once per byte, as the
/// chunk's byte sum. The 64 weights from `PAIR - h` weigh a partial block of `h` bytes the same way,
/// and their zeros cover the lanes past it.
static PAIR_WEIGHTS: [u8; PAIR + BLOCK] = {
  let mut weights = [0; PAIR + BLOCK];
  let mut weight: u8 = 0;
  let mut i = PAIR;
  while i > 0 {
    i = i.strict_sub(1);
    weights[i] = weight;
    weight = weight.strict_add(1);
  }
  weights
};

/// The 64 weights from `offset` in [`PAIR_WEIGHTS`].
///
/// # Safety
/// Calling outside an AVX-512F-enabled function requires AVX-512F support.
#[inline]
#[target_feature(enable = "avx512f")]
fn pair_weights512(offset: usize) -> __m512i {
  load512(&PAIR_WEIGHTS[offset..].as_chunks::<BLOCK>().0[0])
}

/// The bytes of `head`, fewer than 64, in the low lanes, and zeros above them.
///
/// # Safety
/// Calling outside an AVX-512BW-enabled function requires AVX-512BW support.
#[inline]
#[target_feature(enable = "avx512bw")]
fn load_partial512(head: &[u8]) -> __m512i {
  assert!(head.len() < BLOCK);
  let mask: __mmask64 = (1u64 << head.len()).strict_sub(1);
  // SAFETY: the mask selects the first `head.len()` bytes, which `head` holds, and a masked load
  // reads no unselected byte.
  unsafe { _mm512_maskz_loadu_epi8(mask, head.as_ptr().cast()) }
}

/// The sums of the 64-bit lanes of `bytes` and of `weighted`.
///
/// # Safety
/// Calling outside an AVX-512F-enabled function requires AVX-512F support.
#[inline]
#[target_feature(enable = "avx512f")]
fn sum_lanes512(bytes: __m512i, weighted: __m512i) -> (u64, u64) {
  let sums = _mm512_add_epi64(
    _mm512_unpacklo_epi64(bytes, weighted),
    _mm512_unpackhi_epi64(bytes, weighted),
  );
  let sums = _mm256_add_epi64(_mm512_castsi512_si256(sums), _mm512_extracti64x4_epi64::<1>(sums));
  let sums = _mm_add_epi64(_mm256_castsi256_si128(sums), _mm256_extracti128_si256::<1>(sums));
  (
    _mm_cvtsi128_si64(sums).cast_unsigned(),
    _mm_extract_epi64::<1>(sums).cast_unsigned(),
  )
}

/// Widen the sixteen 32-bit lanes of `v` into eight 64-bit sums of lane pairs.
///
/// # Safety
/// Calling outside an AVX-512F-enabled function requires AVX-512F support.
#[inline]
#[target_feature(enable = "avx512f")]
fn widen_u32x16(v: __m512i) -> __m512i {
  _mm512_add_epi64(
    _mm512_srli_epi64::<32>(v),
    _mm512_and_si512(v, _mm512_set1_epi64(0xffff_ffff)),
  )
}

/// Independent `weighted` accumulators of [`adler32_avx512_vnni_blocks`]. `vpdpbusd` accumulates in
/// place, so one accumulator would serialize every block on its latency.
const VNNI_LANES: usize = 4;

/// # Safety
/// Calling outside a function that enables AVX-512BW and AVX-512 VNNI requires both.
#[target_feature(enable = "avx512bw,avx512vnni")]
fn adler32_avx512_vnni_blocks(mut adler: u32, data: &[u8]) -> u32 {
  let (blocks, tail) = data.as_chunks::<BLOCK>();
  let weights = load_weights512();
  let zero = _mm512_setzero_si512();
  for chunk in blocks.chunks(CHUNK_BLOCKS) {
    let mut bytes = zero;
    let mut prefix = zero;
    let mut weighted = [zero; VNNI_LANES];
    let (groups, rest) = chunk.as_chunks::<VNNI_LANES>();
    for group in groups {
      for (block, lane) in group.iter().zip(&mut weighted) {
        let v = load512(block);
        prefix = _mm512_add_epi64(prefix, bytes);
        bytes = _mm512_add_epi64(bytes, _mm512_sad_epu8(v, zero));
        *lane = _mm512_dpbusd_epi32(*lane, v, weights);
      }
    }
    // The last few blocks share one accumulator, which keeps every accumulator in a register.
    for block in rest {
      let v = load512(block);
      prefix = _mm512_add_epi64(prefix, bytes);
      bytes = _mm512_add_epi64(bytes, _mm512_sad_epu8(v, zero));
      weighted[0] = _mm512_dpbusd_epi32(weighted[0], v, weights);
    }
    let weighted = weighted.into_iter().fold(zero, |sum, lane| _mm512_add_epi32(sum, lane));
    let weighted = _mm512_add_epi64(_mm512_slli_epi64::<6>(prefix), widen_u32x16(weighted));
    adler = fold(adler, chunk.len().strict_mul(BLOCK), sum_lanes512(bytes, weighted));
  }
  if tail.is_empty() { adler } else { finish128(adler, tail) }
}

/// Independent `weighted` accumulators of [`adler32_avx512_vnni_pairs`], two for each of four pairs
/// in flight. A CPU that runs several `vpdpbusd` per cycle, such as Zen 5, otherwise waits on their
/// latency.
const PAIR_LANES: usize = 8;

/// A 32-bit `weighted` lane of [`adler32_avx512_vnni_pairs`] gains at most `255·748` per pair:
/// four products of the weights 127 to 124 and four of 63 to 60. A head and a lone block add less
/// than one pair.
const _: () = assert!(255 * 748 * (CHUNK_PAIRS + 1) <= i32::MAX as usize);

/// Adds one pair: `prefix` gains the earlier bytes, then each block its byte and weighted sums.
///
/// # Safety
/// Calling outside a function that enables AVX-512BW and AVX-512 VNNI requires both.
#[inline]
#[target_feature(enable = "avx512bw,avx512vnni")]
fn add_pair512(
  pair: &[[u8; BLOCK]; 2],
  weights: &[__m512i; 2],
  lanes: &mut [__m512i; 2],
  bytes: &mut __m512i,
  prefix: &mut __m512i,
) {
  let zero = _mm512_setzero_si512();
  let [first, second] = pair.each_ref().map(|block| load512(block));
  let [lane_first, lane_second] = lanes;
  *lane_first = _mm512_dpbusd_epi32(*lane_first, first, weights[0]);
  *lane_second = _mm512_dpbusd_epi32(*lane_second, second, weights[1]);
  *prefix = _mm512_add_epi64(*prefix, *bytes);
  // One addition per pair on the `bytes` chain.
  *bytes = _mm512_add_epi64(
    *bytes,
    _mm512_add_epi64(_mm512_sad_epu8(first, zero), _mm512_sad_epu8(second, zero)),
  );
}

/// The VNNI kernel for inputs of [`LONG_LEN`] bytes or more; it needs [`SHORT_LEN`]. It takes two
/// blocks per step, so `prefix` gains the earlier bytes once per pair and weighs them by 128, and
/// [`PAIR_WEIGHTS`] gives the weights within a pair. From [`ALIGNED_MIN`] bytes, the bytes before
/// the first 64-byte boundary form a partial block ahead of the first pair, so every other load
/// reads one cache line. An odd last block follows the last pair and moves each earlier byte 64
/// further from the end.
///
/// # Safety
/// Calling outside a function that enables AVX-512BW and AVX-512 VNNI requires both.
#[target_feature(enable = "avx512bw,avx512vnni")]
fn adler32_avx512_vnni_pairs(mut adler: u32, data: &[u8]) -> u32 {
  // At least three whole blocks follow the head, so the first chunk takes the head and the last
  // chunk the lone block.
  assert!(data.len() >= SHORT_LEN);
  let head_len = if data.len() > ALIGNED_MIN {
    data.as_ptr().addr().wrapping_neg().strict_rem(BLOCK)
  } else {
    0
  };
  let (mut head, body) = data.split_at(head_len);
  let (blocks, tail) = body.as_chunks::<BLOCK>();
  let (pairs, lone) = blocks.as_chunks::<2>();
  let weights = [pair_weights512(0), pair_weights512(BLOCK)];
  let zero = _mm512_setzero_si512();
  let mut chunks = pairs.chunks(CHUNK_PAIRS).peekable();
  while let Some(chunk) = chunks.next() {
    let mut len = chunk.len().strict_mul(PAIR);
    let mut bytes = zero;
    let mut prefix = zero;
    let mut weighted = [zero; PAIR_LANES];
    if !head.is_empty() {
      let v = load_partial512(head);
      bytes = _mm512_sad_epu8(v, zero);
      weighted[0] = _mm512_dpbusd_epi32(zero, v, pair_weights512(PAIR.strict_sub(head.len())));
      len = len.strict_add(head.len());
      head = &[];
    }
    let (groups, rest) = chunk.as_chunks::<{ PAIR_LANES / 2 }>();
    for group in groups {
      for (pair, lanes) in group.iter().zip(weighted.as_chunks_mut::<2>().0) {
        add_pair512(pair, &weights, lanes, &mut bytes, &mut prefix);
      }
    }
    // The last few pairs share the first two accumulators, which keeps every accumulator in a
    // register.
    for pair in rest {
      add_pair512(
        pair,
        &weights,
        &mut weighted.as_chunks_mut::<2>().0[0],
        &mut bytes,
        &mut prefix,
      );
    }
    let mut moved = zero;
    if chunks.peek().is_none()
      && let [block] = lone
    {
      moved = _mm512_slli_epi64::<6>(bytes);
      let v = load512(block);
      bytes = _mm512_add_epi64(bytes, _mm512_sad_epu8(v, zero));
      weighted[1] = _mm512_dpbusd_epi32(weighted[1], v, weights[1]);
      len = len.strict_add(BLOCK);
    }
    let weighted = weighted.into_iter().fold(zero, |sum, lane| _mm512_add_epi32(sum, lane));
    let weighted = _mm512_add_epi64(
      _mm512_add_epi64(_mm512_slli_epi64::<7>(prefix), widen_u32x16(weighted)),
      _mm512_add_epi64(bytes, moved),
    );
    adler = fold(adler, len, sum_lanes512(bytes, weighted));
  }
  if tail.is_empty() { adler } else { finish128(adler, tail) }
}

/// Safe wrapper for the AVX-512 VNNI kernels, which runs [`adler32_avx2_short`] on short inputs.
///
/// The length checks sit here, ahead of the `#[target_feature]` functions, so a short input pays
/// only a compare and a jump.
#[inline]
pub(in crate::checksum) fn adler32_avx512_vnni_safe(adler: u32, data: &[u8]) -> u32 {
  if data.len() < SHORT_LEN {
    // SAFETY: The dispatcher selects this kernel only when cached detection reports AVX-512F,
    // and detection reports AVX-512F only with AVX2, which Rust's `avx512f` implies.
    return unsafe { adler32_avx2_short(adler, data) };
  }
  // SAFETY: The dispatcher selects this kernel only when cached detection reports AVX-512F,
  // AVX-512BW, and AVX-512 VNNI.
  unsafe {
    if data.len() < LONG_LEN {
      adler32_avx512_vnni_blocks(adler, data)
    } else {
      adler32_avx512_vnni_pairs(adler, data)
    }
  }
}

#[cfg(test)]
mod tests {
  extern crate std;

  use crate::checksum::adler32::blocks::checks;

  #[test]
  fn kernels_match_portable() {
    if cfg!(miri) {
      return;
    }
    if std::arch::is_x86_feature_detected!("ssse3") {
      checks::assert_matches_portable("ssse3", super::adler32_ssse3_safe);
    }
    if std::arch::is_x86_feature_detected!("avx2") {
      checks::assert_matches_portable("avx2", super::adler32_avx2_safe);
    }
    if std::arch::is_x86_feature_detected!("avx512f")
      && std::arch::is_x86_feature_detected!("avx512bw")
      && std::arch::is_x86_feature_detected!("avx512vnni")
    {
      checks::assert_matches_portable("avx512-vnni", super::adler32_avx512_vnni_safe);
    }
  }
}
