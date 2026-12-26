//! BLAKE3 x86_64 SIMD kernels.
//!
//! This module provides SIMD-accelerated compression functions for BLAKE3 using
//! x86_64 intrinsics (SSE4.1, AVX2, AVX-512).
//!
//! Runtime strategy contract:
//! - AVX-512 > AVX2 > SSE4.1 > scalar (portable)
//!
//! # Safety
//!
//! Unsafe entry points require specific CPU features to be present. Callers
//! must verify CPU capabilities before calling them.

use core::arch::x86_64::*;

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
pub(crate) mod asm;
pub(crate) mod avx2;
pub(crate) mod avx512;
pub(crate) mod sse41;

use super::{
  BLOCK_LEN, BLOCK_LEN_U32, CHUNK_LEN, CHUNK_START, IV, OUT_LEN, PARENT,
  kernels::{counter_after, first_flags, last_flags},
};

/// Inputs shared by the x86 intrinsic hash-many kernels.
pub(crate) struct HashManyRequest<'a, const DEGREE: usize> {
  /// One pointer per SIMD lane.
  pub(crate) inputs: &'a [*const u8; DEGREE],
  /// Complete BLAKE3 blocks in every input.
  pub(crate) blocks: usize,
  /// Eight-word chaining key.
  pub(crate) key: &'a [u32; 8],
  /// Initial chunk counter.
  pub(crate) counter: u64,
  /// Whether to advance the counter for each lane.
  pub(crate) increment_counter: bool,
  /// Flags applied to every block.
  pub(crate) flags: u32,
  /// Flags added to the first block.
  pub(crate) flags_start: u32,
  /// Flags added to the last block.
  pub(crate) flags_end: u32,
  /// Destination for one chaining value per lane.
  pub(crate) out: *mut u8,
}

impl<'a, const DEGREE: usize> HashManyRequest<'a, DEGREE> {
  /// Describes inputs of `LEN` bytes: complete chunks with consecutive counters, or parent blocks.
  #[inline(always)]
  fn new<const LEN: usize>(
    inputs: &'a [*const u8; DEGREE],
    key: &'a [u32; 8],
    counter: u64,
    flags: u32,
    out: *mut u8,
  ) -> Self {
    Self {
      inputs,
      blocks: LEN / BLOCK_LEN,
      key,
      counter,
      increment_counter: LEN == CHUNK_LEN,
      flags,
      flags_start: first_flags::<LEN>(),
      flags_end: last_flags::<LEN>(),
      out,
    }
  }
}

// Shared helpers for SIMD kernels.

#[inline(always)]
pub(crate) const fn counter_low(counter: u64) -> u32 {
  let [c0, c1, c2, c3, _, _, _, _] = counter.to_le_bytes();
  u32::from_le_bytes([c0, c1, c2, c3])
}

#[inline(always)]
pub(crate) const fn counter_high(counter: u64) -> u32 {
  let [_, _, _, _, c4, c5, c6, c7] = counter.to_le_bytes();
  u32::from_le_bytes([c4, c5, c6, c7])
}

/// Loads one BLAKE3 block of any alignment into four rows.
///
/// # Safety
///
/// `block` must be readable for `BLOCK_LEN` bytes.
#[inline(always)]
unsafe fn load_block(block: *const u8) -> [__m128i; 4] {
  // SAFETY: SSE2 is part of this target. The caller provides 64 readable bytes, and the loads accept
  // each alignment.
  unsafe {
    [
      _mm_loadu_si128(block.cast()),
      _mm_loadu_si128(block.add(16).cast()),
      _mm_loadu_si128(block.add(32).cast()),
      _mm_loadu_si128(block.add(48).cast()),
    ]
  }
}

/// Loads the two rows of a chaining value.
#[inline(always)]
fn load_cv(cv: &[u32; 8]) -> [__m128i; 2] {
  // SAFETY: SSE2 is part of this target. `cv` holds 32 bytes, and the loads accept each alignment.
  unsafe {
    [
      _mm_loadu_si128(cv.as_ptr().cast()),
      _mm_loadu_si128(cv.as_ptr().add(4).cast()),
    ]
  }
}

/// Stores the two rows of a chaining value at any alignment.
///
/// # Safety
///
/// `out` must be writable for `OUT_LEN` bytes.
#[inline(always)]
unsafe fn store_cv([low, high]: [__m128i; 2], out: *mut u8) {
  // SAFETY: SSE2 is part of this target. The caller provides 32 writable bytes, and the stores accept
  // each alignment.
  unsafe {
    _mm_storeu_si128(out.cast(), low);
    _mm_storeu_si128(out.add(16).cast(), high);
  }
}

// One lane. Each function here enables the features of one kernel around a shared body.

/// Compresses one block in place.
///
/// # Safety
///
/// The current CPU must support SSE4.1, and `block` must be readable for `BLOCK_LEN` bytes.
#[inline(always)]
unsafe fn compress_in_place(cv: &mut [u32; 8], block: *const u8, counter: u64, block_len: u32, flags: u32) {
  // SAFETY: the caller provides SSE4.1 and one readable block, and `cv` holds 32 bytes.
  unsafe {
    let [low, high, ..] = compress(load_cv(cv), load_block(block), counter, block_len, flags);
    store_cv([low, high], cv.as_mut_ptr().cast());
  }
}

/// Compresses complete blocks of one input. `first` and `last` are the added flags of the first and the
/// last block. The rows of the chaining value stay in registers between the blocks.
///
/// # Safety
///
/// The current CPU must support SSE4.1.
#[inline(always)]
unsafe fn compress_blocks(
  mut rows: [__m128i; 2],
  blocks: &[[u8; BLOCK_LEN]],
  counter: u64,
  flags: u32,
  first: u32,
  last: u32,
) -> [__m128i; 2] {
  let mut block_flags = flags | first;
  for (index, block) in blocks.iter().enumerate() {
    if index.strict_add(1) == blocks.len() {
      block_flags |= last;
    }
    // SAFETY: the caller provides SSE4.1, and `block` is one complete block.
    let [low, high, ..] = unsafe { compress(rows, load_block(block.as_ptr()), counter, BLOCK_LEN_U32, block_flags) };
    rows = [low, high];
    block_flags = flags;
  }
  rows
}

/// Compresses the next complete blocks of one chunk.
///
/// # Safety
///
/// The current CPU must support SSE4.1.
#[inline(always)]
unsafe fn chunk_compress_blocks(
  cv: &mut [u32; 8],
  counter: u64,
  flags: u32,
  blocks_compressed: &mut u8,
  blocks: &[u8],
) {
  let (blocks, remainder) = blocks.as_chunks::<BLOCK_LEN>();
  debug_assert!(remainder.is_empty());
  let first = if *blocks_compressed == 0 { CHUNK_START } else { 0 };
  // SAFETY: the caller provides SSE4.1, and `cv` holds 32 writable bytes.
  unsafe {
    let rows = compress_blocks(load_cv(cv), blocks, counter, flags, first, 0);
    store_cv(rows, cv.as_mut_ptr().cast());
  }
  let count = u8::try_from(blocks.len()).expect("a BLAKE3 chunk holds at most 16 blocks");
  *blocks_compressed = blocks_compressed.strict_add(count);
}

/// Replaces `right` with the parent of `left` and `right`.
///
/// # Safety
///
/// The current CPU must support SSE4.1.
#[inline(always)]
unsafe fn parent_cv(left: &[u32; 8], right: &mut [u32; 8], key: &[u32; 8], flags: u32) {
  let [m0, m1] = load_cv(left);
  let [m2, m3] = load_cv(right);
  // SAFETY: the caller provides SSE4.1, and `right` holds 32 writable bytes.
  unsafe {
    let [low, high, ..] = compress(load_cv(key), [m0, m1, m2, m3], 0, BLOCK_LEN_U32, PARENT | flags);
    store_cv([low, high], right.as_mut_ptr().cast());
  }
}

/// Compresses one block of any alignment in place with SSE4.1.
///
/// # Safety
///
/// The current CPU must support SSE4.1 and SSSE3, and `block` must be readable for `BLOCK_LEN` bytes.
#[target_feature(enable = "sse4.1,ssse3")]
#[inline(never)]
pub(crate) unsafe fn compress_in_place_sse41_bytes(
  cv: &mut [u32; 8],
  block: *const u8,
  counter: u64,
  block_len: u32,
  flags: u32,
) {
  // SAFETY: this function enables SSE4.1, and the caller provides one readable block.
  unsafe { compress_in_place(cv, block, counter, block_len, flags) }
}

/// Compresses one block of any alignment in place with AVX2.
///
/// AVX2 adds no parallelism to one block. It selects the VEX encoding, so that mixed work has no
/// transition penalty.
///
/// # Safety
///
/// The current CPU must support AVX2, SSE4.1, and SSSE3, and `block` must be readable for `BLOCK_LEN`
/// bytes.
#[target_feature(enable = "avx2,sse4.1,ssse3")]
#[inline(never)]
pub(crate) unsafe fn compress_in_place_avx2_bytes(
  cv: &mut [u32; 8],
  block: *const u8,
  counter: u64,
  block_len: u32,
  flags: u32,
) {
  // SAFETY: this function enables SSE4.1, and the caller provides one readable block.
  unsafe { compress_in_place(cv, block, counter, block_len, flags) }
}

/// Compresses one block of any alignment in place with AVX-512.
///
/// Linux, macOS, and Windows use the assembly kernel instead.
///
/// # Safety
///
/// The current CPU must support the enabled features, and `block` must be readable for `BLOCK_LEN` bytes.
#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
#[target_feature(enable = "avx512f,avx512vl,avx2,sse4.1,ssse3")]
#[inline(never)]
pub(crate) unsafe fn compress_in_place_avx512_bytes(
  cv: &mut [u32; 8],
  block: *const u8,
  counter: u64,
  block_len: u32,
  flags: u32,
) {
  // SAFETY: this function enables SSE4.1, and the caller provides one readable block.
  unsafe { compress_in_place(cv, block, counter, block_len, flags) }
}

/// Compresses the next complete blocks of one chunk with SSE4.1.
///
/// # Safety
///
/// The current CPU must support SSE4.1 and SSSE3.
#[target_feature(enable = "sse4.1,ssse3")]
#[inline(never)]
pub(crate) unsafe fn chunk_compress_blocks_sse41(
  cv: &mut [u32; 8],
  counter: u64,
  flags: u32,
  blocks_compressed: &mut u8,
  blocks: &[u8],
) {
  // SAFETY: this function enables SSE4.1.
  unsafe { chunk_compress_blocks(cv, counter, flags, blocks_compressed, blocks) }
}

/// Compresses the next complete blocks of one chunk with AVX2.
///
/// # Safety
///
/// The current CPU must support AVX2, SSE4.1, and SSSE3.
#[target_feature(enable = "avx2,sse4.1,ssse3")]
#[inline(never)]
pub(crate) unsafe fn chunk_compress_blocks_avx2(
  cv: &mut [u32; 8],
  counter: u64,
  flags: u32,
  blocks_compressed: &mut u8,
  blocks: &[u8],
) {
  // SAFETY: this function enables SSE4.1.
  unsafe { chunk_compress_blocks(cv, counter, flags, blocks_compressed, blocks) }
}

/// Compresses the next complete blocks of one chunk with AVX-512.
///
/// # Safety
///
/// The current CPU must support the enabled features.
#[target_feature(enable = "avx512f,avx512vl,avx2,sse4.1,ssse3")]
#[inline(never)]
pub(crate) unsafe fn chunk_compress_blocks_avx512(
  cv: &mut [u32; 8],
  counter: u64,
  flags: u32,
  blocks_compressed: &mut u8,
  blocks: &[u8],
) {
  cfg_select! {
    any(target_os = "linux", target_os = "macos", target_os = "windows") => {
      let (blocks, remainder) = blocks.as_chunks::<BLOCK_LEN>();
      debug_assert!(remainder.is_empty());
      for block in blocks {
        let start = if *blocks_compressed == 0 { CHUNK_START } else { 0 };
        // SAFETY: this function enables the features of the kernel, and `block` is one complete block.
        unsafe { asm::compress_in_place_avx512(cv, block.as_ptr(), counter, BLOCK_LEN_U32, flags | start) };
        *blocks_compressed = blocks_compressed.strict_add(1);
      }
    }
    _ => {unsafe { chunk_compress_blocks(cv, counter, flags, blocks_compressed, blocks) }}
  }
}

/// Replaces `right` with the parent of `left` and `right`, with SSE4.1.
///
/// # Safety
///
/// The current CPU must support SSE4.1 and SSSE3.
#[target_feature(enable = "sse4.1,ssse3")]
#[inline(never)]
pub(crate) unsafe fn parent_cv_sse41(left: &[u32; 8], right: &mut [u32; 8], key: &[u32; 8], flags: u32) {
  // SAFETY: this function enables SSE4.1.
  unsafe { parent_cv(left, right, key, flags) }
}

/// Replaces `right` with the parent of `left` and `right`, with AVX2.
///
/// # Safety
///
/// The current CPU must support AVX2, SSE4.1, and SSSE3.
#[target_feature(enable = "avx2,sse4.1,ssse3")]
#[inline(never)]
pub(crate) unsafe fn parent_cv_avx2(left: &[u32; 8], right: &mut [u32; 8], key: &[u32; 8], flags: u32) {
  // SAFETY: this function enables SSE4.1.
  unsafe { parent_cv(left, right, key, flags) }
}

/// Replaces `right` with the parent of `left` and `right`, with AVX-512.
///
/// # Safety
///
/// The current CPU must support the enabled features.
#[target_feature(enable = "avx512f,avx512vl,avx2,sse4.1,ssse3")]
#[inline(never)]
pub(crate) unsafe fn parent_cv_avx512(left: &[u32; 8], right: &mut [u32; 8], key: &[u32; 8], flags: u32) {
  // SAFETY: this function enables SSE4.1.
  unsafe { parent_cv(left, right, key, flags) }
}

/// Compresses the first `blocks` of a chunk with one AVX-512 lane. `last` is the added flags of the last block.
///
/// # Safety
///
/// The current CPU must support the features that dispatch requires for the AVX-512 kernel, and `blocks` must
/// not be empty.
#[target_feature(enable = "avx512f,avx512vl,avx2,sse4.1,ssse3")]
#[inline(never)]
pub(crate) unsafe fn hash_blocks_avx512(
  cv: &mut [u32; 8],
  blocks: &[[u8; BLOCK_LEN]],
  counter: u64,
  flags: u32,
  last: u32,
) {
  // SAFETY: the caller provides the features of the kernel and at least one block, and `cv` holds 32 bytes.
  unsafe {
    cfg_select! {
      any(target_os = "linux", target_os = "macos", target_os = "windows") => {
        asm::hash_blocks_avx512(cv, blocks, counter, flags, last);
      }
      _ => {
        let rows = compress_blocks(load_cv(cv), blocks, counter, flags, CHUNK_START, last);
        store_cv(rows, cv.as_mut_ptr().cast());
      }
    }
  }
}

// Many inputs of one length: complete chunks with consecutive counters, or parent blocks.

/// Points each lane at one input. The lanes after the last input repeat it.
///
/// The caller owns the array. A returned array is a copy, and its wide loads wait for the pointer stores.
#[inline(always)]
fn point_lanes<const LEN: usize>(lanes: &mut [*const u8], inputs: &[[u8; LEN]]) {
  let last = inputs.last().expect("a BLAKE3 batch holds at least one input");
  lanes.fill(last.as_ptr());
  for (lane, input) in lanes.iter_mut().zip(inputs) {
    *lane = input.as_ptr();
  }
}

/// Hashes chunks or parent blocks with SSE4.1.
///
/// # Safety
///
/// The current CPU must support SSE4.1 and SSSE3. `out` must be writable for one chaining value for each
/// input, and it must not overlap an input.
#[target_feature(enable = "sse4.1,ssse3")]
pub(crate) unsafe fn hash_many_sse41<const LEN: usize>(
  inputs: &[[u8; LEN]],
  key: &[u32; 8],
  mut counter: u64,
  flags: u32,
  mut out: *mut u8,
) {
  let (groups, rest) = inputs.as_chunks::<{ sse41::DEGREE }>();
  for group in groups {
    let lanes = group.each_ref().map(|input| input.as_ptr());
    // SAFETY: this function enables the features of the kernel, and each lane references a complete input.
    // The caller provides one writable chaining value for each input.
    unsafe {
      sse41::hash4(HashManyRequest::new::<LEN>(&lanes, key, counter, flags, out));
      out = out.add(sse41::DEGREE * OUT_LEN);
    }
    counter = counter_after::<LEN>(counter, sse41::DEGREE);
  }
  if !rest.is_empty() {
    let mut lanes = [core::ptr::null(); sse41::DEGREE];
    point_lanes(&mut lanes, rest);
    let mut cvs = [[0u8; OUT_LEN]; sse41::DEGREE];
    // SAFETY: as above, and `cvs` holds one chaining value for each lane.
    unsafe {
      sse41::hash4(HashManyRequest::new::<LEN>(
        &lanes,
        key,
        counter,
        flags,
        cvs.as_mut_ptr().cast(),
      ));
      core::ptr::copy_nonoverlapping(cvs.as_ptr(), out.cast(), rest.len());
    }
  }
}

/// Hashes chunks or parent blocks with AVX2.
///
/// The routes of a last group with fewer than eight inputs are a manually maintained policy.
///
/// # Safety
///
/// The current CPU must support AVX2, SSE4.1, and SSSE3. `out` must be writable for one chaining value for
/// each input, and it must not overlap an input.
#[target_feature(enable = "avx2,sse4.1,ssse3")]
pub(crate) unsafe fn hash_many_avx2<const LEN: usize>(
  inputs: &[[u8; LEN]],
  key: &[u32; 8],
  mut counter: u64,
  flags: u32,
  mut out: *mut u8,
) {
  let (groups, rest) = inputs.as_chunks::<{ avx2::DEGREE }>();
  for group in groups {
    let lanes = group.each_ref().map(|input| input.as_ptr());
    // SAFETY: this function enables the features of the kernel, and each lane references a complete input.
    // The caller provides one writable chaining value for each input.
    unsafe {
      avx2::hash8_owned(HashManyRequest::new::<LEN>(&lanes, key, counter, flags, out));
      out = out.add(avx2::DEGREE * OUT_LEN);
    }
    counter = counter_after::<LEN>(counter, avx2::DEGREE);
  }

  let hash_one = |input: &[u8; LEN], out| {
    let blocks = input.as_chunks::<BLOCK_LEN>().0;
    let (first, last) = (first_flags::<LEN>(), last_flags::<LEN>());
    // SAFETY: this function enables SSE4.1, and `out` references one writable chaining value.
    unsafe { store_cv(compress_blocks(load_cv(key), blocks, counter, flags, first, last), out) }
  };
  // SAFETY: as above. Each route writes one chaining value for each input of `rest`.
  unsafe {
    match rest {
      [] => {}
      [input] => hash_one(input, out),
      [first, second] => avx2::hash2_owned([first, second], key, counter, flags, out),
      // Three chunks use eight lanes.
      [first, second, third] if LEN == BLOCK_LEN => {
        avx2::hash2_owned([first, second], key, counter, flags, out);
        hash_one(third, out.add(2 * OUT_LEN));
      }
      #[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
      [first, second, third, fourth] => {
        let lanes = [first, second, third, fourth].map(|input| input.as_ptr());
        asm::hash_many_avx2(HashManyRequest::new::<LEN>(&lanes, key, counter, flags, out), 4);
      }
      _ => {
        let mut lanes = [core::ptr::null(); avx2::DEGREE];
        point_lanes(&mut lanes, rest);
        let mut cvs = [[0u8; OUT_LEN]; avx2::DEGREE];
        avx2::hash8_owned(HashManyRequest::new::<LEN>(
          &lanes,
          key,
          counter,
          flags,
          cvs.as_mut_ptr().cast(),
        ));
        core::ptr::copy_nonoverlapping(cvs.as_ptr(), out.cast(), rest.len());
      }
    }
  }
}

/// Hashes chunks or parent blocks with AVX-512.
///
/// The routes of a last group with fewer than sixteen inputs are a manually maintained policy.
///
/// # Safety
///
/// The current CPU must support the features that dispatch requires for the AVX-512 kernel. `out` must be
/// writable for one chaining value for each input, and it must not overlap an input.
pub(crate) unsafe fn hash_many_avx512<const LEN: usize>(
  inputs: &[[u8; LEN]],
  key: &[u32; 8],
  mut counter: u64,
  flags: u32,
  mut out: *mut u8,
) {
  let (groups, rest) = inputs.as_chunks::<{ avx512::DEGREE }>();
  for group in groups {
    let lanes = group.each_ref().map(|input| input.as_ptr());
    let request = HashManyRequest::new::<LEN>(&lanes, key, counter, flags, out);
    // SAFETY: dispatch checked the features of the kernel, and each lane references a complete input. The
    // caller provides one writable chaining value for each input.
    unsafe {
      cfg_select! {
        any(target_os = "linux", target_os = "macos", target_os = "windows") => {
          asm::hash_many_avx512(request, avx512::DEGREE);
        }
        _ => avx512::hash16_owned(request),
      }
      out = out.add(avx512::DEGREE * OUT_LEN);
    }
    counter = counter_after::<LEN>(counter, avx512::DEGREE);
  }
  if rest.is_empty() {
    return;
  }

  let sixteen_lanes = cfg_select! {
    // The assembly splits this group into eight, four, two, and one lanes. One pass costs less.
    any(target_os = "linux", target_os = "macos", target_os = "windows") => rest.len() == 15,
    _ => rest.len() > avx2::DEGREE,
  };
  let mut lanes = [core::ptr::null(); avx512::DEGREE];
  point_lanes(&mut lanes, rest);
  // SAFETY: as above.
  unsafe {
    if sixteen_lanes {
      let mut cvs = [[0u8; OUT_LEN]; avx512::DEGREE];
      avx512::hash16_owned(HashManyRequest::new::<LEN>(
        &lanes,
        key,
        counter,
        flags,
        cvs.as_mut_ptr().cast(),
      ));
      core::ptr::copy_nonoverlapping(cvs.as_ptr(), out.cast(), rest.len());
    } else {
      cfg_select! {
        any(target_os = "linux", target_os = "macos", target_os = "windows") => {
          asm::hash_many_avx512(
            HashManyRequest::new::<LEN>(&lanes, key, counter, flags, out),
            rest.len(),
          );
        }
        _ => hash_many_avx2(rest, key, counter, flags, out),
      }
    }
  }
}

// Root output: consecutive blocks of the output stream. The first block has `counter`.

/// Writes one root-output block.
///
/// # Safety
///
/// The current CPU must support SSE4.1.
#[inline(always)]
unsafe fn root_output_block(
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [u8; BLOCK_LEN],
) {
  // SAFETY: the caller provides SSE4.1. `block` and `out` each hold four rows.
  unsafe {
    let [a, b, c, d] = compress(load_cv(cv), load_block(block.as_ptr()), counter, block_len, flags);
    store_cv([a, b], out.as_mut_ptr());
    store_cv([c, d], out.as_mut_ptr().add(OUT_LEN));
  }
}

/// Writes one root-output block with SSE4.1.
///
/// # Safety
///
/// The current CPU must support SSE4.1 and SSSE3.
#[target_feature(enable = "sse4.1,ssse3")]
#[inline(never)]
pub(crate) unsafe fn root_output_block_sse41(
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [u8; BLOCK_LEN],
) {
  // SAFETY: this function enables SSE4.1.
  unsafe { root_output_block(cv, block, counter, block_len, flags, out) }
}

/// Writes one root-output block with AVX2.
///
/// # Safety
///
/// The current CPU must support AVX2, SSE4.1, and SSSE3.
#[target_feature(enable = "avx2,sse4.1,ssse3")]
#[inline(never)]
pub(crate) unsafe fn root_output_block_avx2(
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [u8; BLOCK_LEN],
) {
  // SAFETY: this function enables SSE4.1.
  unsafe { root_output_block(cv, block, counter, block_len, flags, out) }
}

/// Writes groups of four root-output blocks with SSE4.1.
///
/// # Safety
///
/// The current CPU must support SSE4.1 and SSSE3.
#[target_feature(enable = "sse4.1,ssse3")]
pub(crate) unsafe fn root_output_blocks_sse41(
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  mut counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [[u8; BLOCK_LEN]],
) {
  for group in out.as_chunks_mut().0 {
    // SAFETY: this function enables SSE4.1 and SSSE3.
    unsafe { sse41::root_output_blocks4(cv, block, counter, block_len, flags, group) };
    counter = counter.wrapping_add(sse41::DEGREE as u64);
  }
}

/// Writes groups of four root-output blocks with AVX2, which takes two groups in one pass.
///
/// # Safety
///
/// The current CPU must support AVX2, SSE4.1, and SSSE3.
#[target_feature(enable = "avx2,sse4.1,ssse3")]
pub(crate) unsafe fn root_output_blocks_avx2(
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  mut counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [[u8; BLOCK_LEN]],
) {
  let (groups, rest) = out.as_chunks_mut();
  for group in groups {
    // SAFETY: this function enables AVX2.
    unsafe { avx2::root_output_blocks8(cv, block, counter, block_len, flags, group) };
    counter = counter.wrapping_add(avx2::DEGREE as u64);
  }
  // SAFETY: this function enables SSE4.1 and SSSE3.
  unsafe { root_output_blocks_sse41(cv, block, counter, block_len, flags, rest) }
}

/// Writes root-output blocks with AVX-512.
///
/// # Safety
///
/// The current CPU must support the features that dispatch requires for the AVX-512 kernel. `out` must hold
/// at least one block.
pub(crate) unsafe fn root_output_blocks_avx512(
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [[u8; BLOCK_LEN]],
) {
  cfg_select! {
    any(target_os = "linux", target_os = "macos", target_os = "windows") => {
      // SAFETY: the caller provides the features of the kernel and at least one block.
      unsafe { asm::xof_many_avx512(cv, block, counter, block_len, flags, out) };
    }
    _ => {
      let mut counter = counter;
      let (groups, rest) = out.as_chunks_mut();
      for group in groups {
        // SAFETY: the caller provides the features of the kernel.
        unsafe { avx512::root_output_blocks16(cv, block, counter, block_len, flags, group) };
        counter = counter.wrapping_add(avx512::DEGREE as u64);
      }
      // SAFETY: the features of the AVX-512 kernel include AVX2, SSE4.1, and SSSE3.
      unsafe { root_output_blocks_avx2(cv, block, counter, block_len, flags, rest) }
    }
  }
}

// SSE4.1 / AVX2 / AVX-512 per-block compressor (world-class schedule)
//
// This schedule is adapted from the upstream BLAKE3 project's high-performance
// `rust_sse41` compressor (CC0-1.0 / Apache-2.0 / LLVM-exception). It avoids
// the expensive per-round gather/shuffle machinery in the SSSE3 row-wise
// implementation by keeping the message in a permuted form and applying a
// fixed, low-instruction permutation each round.

#[inline(always)]
/// # Safety
///
/// The current CPU must support SSE2.
unsafe fn rot16_sse41(a: __m128i) -> __m128i {
  // SAFETY: SSE2 intrinsics are available via caller's #[target_feature] attribute.
  unsafe { _mm_or_si128(_mm_srli_epi32(a, 16), _mm_slli_epi32(a, 16)) }
}

#[inline(always)]
/// # Safety
///
/// The current CPU must support SSE2.
unsafe fn rot12_sse41(a: __m128i) -> __m128i {
  // SAFETY: SSE2 intrinsics are available via caller's #[target_feature] attribute.
  unsafe { _mm_or_si128(_mm_srli_epi32(a, 12), _mm_slli_epi32(a, 20)) }
}

#[inline(always)]
/// # Safety
///
/// The current CPU must support SSE2.
unsafe fn rot8_sse41(a: __m128i) -> __m128i {
  // SAFETY: SSE2 intrinsics are available via caller's #[target_feature] attribute.
  unsafe { _mm_or_si128(_mm_srli_epi32(a, 8), _mm_slli_epi32(a, 24)) }
}

#[inline(always)]
/// # Safety
///
/// The current CPU must support SSE2.
unsafe fn rot7_sse41(a: __m128i) -> __m128i {
  // SAFETY: SSE2 intrinsics are available via caller's #[target_feature] attribute.
  unsafe { _mm_or_si128(_mm_srli_epi32(a, 7), _mm_slli_epi32(a, 25)) }
}

#[inline(always)]
/// Executes the first half of the BLAKE3 mixing function.
///
/// # Safety
///
/// The current CPU must support SSE4.1 and SSSE3.
unsafe fn g1_sse41(row0: &mut __m128i, row1: &mut __m128i, row2: &mut __m128i, row3: &mut __m128i, m: __m128i) {
  // SAFETY: SSE4.1/SSSE3 intrinsics are available via caller's #[target_feature] attribute.
  unsafe {
    *row0 = _mm_add_epi32(_mm_add_epi32(*row0, m), *row1);
    *row3 = _mm_xor_si128(*row3, *row0);
    *row3 = rot16_sse41(*row3);
    *row2 = _mm_add_epi32(*row2, *row3);
    *row1 = _mm_xor_si128(*row1, *row2);
    *row1 = rot12_sse41(*row1);
  }
}

#[inline(always)]
/// Executes the second half of the BLAKE3 mixing function.
///
/// # Safety
///
/// The current CPU must support SSE4.1 and SSSE3.
unsafe fn g2_sse41(row0: &mut __m128i, row1: &mut __m128i, row2: &mut __m128i, row3: &mut __m128i, m: __m128i) {
  // SAFETY: SSE4.1/SSSE3 intrinsics are available via caller's #[target_feature] attribute.
  unsafe {
    *row0 = _mm_add_epi32(_mm_add_epi32(*row0, m), *row1);
    *row3 = _mm_xor_si128(*row3, *row0);
    *row3 = rot8_sse41(*row3);
    *row2 = _mm_add_epi32(*row2, *row3);
    *row1 = _mm_xor_si128(*row1, *row2);
    *row1 = rot7_sse41(*row1);
  }
}

macro_rules! _MM_SHUFFLE {
  ($z:expr, $y:expr, $x:expr, $w:expr) => {
    ($z << 6) | ($y << 4) | ($x << 2) | $w
  };
}

macro_rules! shuffle2 {
  ($a:expr, $b:expr, $c:expr) => {
    _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps($a), _mm_castsi128_ps($b), $c))
  };
}

// Leave row1 unrotated and diagonalize the other rows.
#[inline(always)]
/// # Safety
///
/// The current CPU must support SSE2.
unsafe fn diagonalize_sse41(row0: &mut __m128i, row2: &mut __m128i, row3: &mut __m128i) {
  // SAFETY: SSE2 intrinsics are available via caller's #[target_feature] attribute.
  unsafe {
    *row0 = _mm_shuffle_epi32(*row0, _MM_SHUFFLE!(2, 1, 0, 3));
    *row3 = _mm_shuffle_epi32(*row3, _MM_SHUFFLE!(1, 0, 3, 2));
    *row2 = _mm_shuffle_epi32(*row2, _MM_SHUFFLE!(0, 3, 2, 1));
  }
}

#[inline(always)]
/// # Safety
///
/// The current CPU must support SSE2.
unsafe fn undiagonalize_sse41(row0: &mut __m128i, row2: &mut __m128i, row3: &mut __m128i) {
  // SAFETY: SSE2 intrinsics are available via caller's #[target_feature] attribute.
  unsafe {
    *row0 = _mm_shuffle_epi32(*row0, _MM_SHUFFLE!(0, 3, 2, 1));
    *row3 = _mm_shuffle_epi32(*row3, _MM_SHUFFLE!(1, 0, 3, 2));
    *row2 = _mm_shuffle_epi32(*row2, _MM_SHUFFLE!(2, 1, 0, 3));
  }
}

#[inline(always)]
/// Compresses one loaded block. Returns the four rows of the output. The first two rows are the new
/// chaining value.
///
/// # Safety
///
/// The current CPU must support SSE4.1.
unsafe fn compress(
  cv: [__m128i; 2],
  [mut m0, mut m1, mut m2, mut m3]: [__m128i; 4],
  counter: u64,
  block_len: u32,
  flags: u32,
) -> [__m128i; 4] {
  // SAFETY: SSE4.1/SSSE3 intrinsics are available via caller's #[target_feature] attribute.
  unsafe {
    let [mut row0, mut row1] = cv;
    let mut row2 = _mm_setr_epi32(
      IV[0].cast_signed(),
      IV[1].cast_signed(),
      IV[2].cast_signed(),
      IV[3].cast_signed(),
    );
    let mut row3 = _mm_setr_epi32(
      counter_low(counter).cast_signed(),
      counter_high(counter).cast_signed(),
      block_len.cast_signed(),
      flags.cast_signed(),
    );

    let mut t0;
    let mut t1;
    let mut t2;
    let mut t3;
    let mut tt;

    // Round 1
    t0 = shuffle2!(m0, m1, _MM_SHUFFLE!(2, 0, 2, 0));
    g1_sse41(&mut row0, &mut row1, &mut row2, &mut row3, t0);
    t1 = shuffle2!(m0, m1, _MM_SHUFFLE!(3, 1, 3, 1));
    g2_sse41(&mut row0, &mut row1, &mut row2, &mut row3, t1);
    diagonalize_sse41(&mut row0, &mut row2, &mut row3);
    t2 = shuffle2!(m2, m3, _MM_SHUFFLE!(2, 0, 2, 0));
    t2 = _mm_shuffle_epi32(t2, _MM_SHUFFLE!(2, 1, 0, 3));
    g1_sse41(&mut row0, &mut row1, &mut row2, &mut row3, t2);
    t3 = shuffle2!(m2, m3, _MM_SHUFFLE!(3, 1, 3, 1));
    t3 = _mm_shuffle_epi32(t3, _MM_SHUFFLE!(2, 1, 0, 3));
    g2_sse41(&mut row0, &mut row1, &mut row2, &mut row3, t3);
    undiagonalize_sse41(&mut row0, &mut row2, &mut row3);
    m0 = t0;
    m1 = t1;
    m2 = t2;
    m3 = t3;

    macro_rules! next_round_update {
      () => {{
        t0 = shuffle2!(m0, m1, _MM_SHUFFLE!(3, 1, 1, 2));
        t0 = _mm_shuffle_epi32(t0, _MM_SHUFFLE!(0, 3, 2, 1));
        g1_sse41(&mut row0, &mut row1, &mut row2, &mut row3, t0);
        t1 = shuffle2!(m2, m3, _MM_SHUFFLE!(3, 3, 2, 2));
        tt = _mm_shuffle_epi32(m0, _MM_SHUFFLE!(0, 0, 3, 3));
        t1 = _mm_blend_epi16(tt, t1, 0xCC);
        g2_sse41(&mut row0, &mut row1, &mut row2, &mut row3, t1);
        diagonalize_sse41(&mut row0, &mut row2, &mut row3);
        t2 = _mm_unpacklo_epi64(m3, m1);
        tt = _mm_blend_epi16(t2, m2, 0xC0);
        t2 = _mm_shuffle_epi32(tt, _MM_SHUFFLE!(1, 3, 2, 0));
        g1_sse41(&mut row0, &mut row1, &mut row2, &mut row3, t2);
        t3 = _mm_unpackhi_epi32(m1, m3);
        tt = _mm_unpacklo_epi32(m2, t3);
        t3 = _mm_shuffle_epi32(tt, _MM_SHUFFLE!(0, 1, 3, 2));
        g2_sse41(&mut row0, &mut row1, &mut row2, &mut row3, t3);
        undiagonalize_sse41(&mut row0, &mut row2, &mut row3);
        m0 = t0;
        m1 = t1;
        m2 = t2;
        m3 = t3;
      }};
    }

    macro_rules! next_round_final {
      () => {{
        t0 = shuffle2!(m0, m1, _MM_SHUFFLE!(3, 1, 1, 2));
        t0 = _mm_shuffle_epi32(t0, _MM_SHUFFLE!(0, 3, 2, 1));
        g1_sse41(&mut row0, &mut row1, &mut row2, &mut row3, t0);
        t1 = shuffle2!(m2, m3, _MM_SHUFFLE!(3, 3, 2, 2));
        tt = _mm_shuffle_epi32(m0, _MM_SHUFFLE!(0, 0, 3, 3));
        t1 = _mm_blend_epi16(tt, t1, 0xCC);
        g2_sse41(&mut row0, &mut row1, &mut row2, &mut row3, t1);
        diagonalize_sse41(&mut row0, &mut row2, &mut row3);
        t2 = _mm_unpacklo_epi64(m3, m1);
        tt = _mm_blend_epi16(t2, m2, 0xC0);
        t2 = _mm_shuffle_epi32(tt, _MM_SHUFFLE!(1, 3, 2, 0));
        g1_sse41(&mut row0, &mut row1, &mut row2, &mut row3, t2);
        t3 = _mm_unpackhi_epi32(m1, m3);
        tt = _mm_unpacklo_epi32(m2, t3);
        t3 = _mm_shuffle_epi32(tt, _MM_SHUFFLE!(0, 1, 3, 2));
        g2_sse41(&mut row0, &mut row1, &mut row2, &mut row3, t3);
        undiagonalize_sse41(&mut row0, &mut row2, &mut row3);
      }};
    }

    // Rounds 2..6
    next_round_update!();
    next_round_update!();
    next_round_update!();
    next_round_update!();
    next_round_update!();
    // Round 7
    next_round_final!();

    [
      _mm_xor_si128(row0, row2),
      _mm_xor_si128(row1, row3),
      _mm_xor_si128(row2, cv[0]),
      _mm_xor_si128(row3, cv[1]),
    ]
  }
}
