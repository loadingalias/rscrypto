//! BLAKE3 kernels for x86-64.
//!
//! [`sse41`], [`avx2`], and [`avx512`] hash groups of 4, 8, and 16 inputs, with one input in each vector lane. CPUs
//! with AVX-512 have three more kernels: [`one_lane`] compresses single blocks, [`row_lanes`] hashes inputs of two to
//! four chunks, and [`group_pair`] runs two groups at once on Zen 5.
//!
//! # Safety
//!
//! Each unsafe function needs CPU features. Its caller must check them first.

use core::{arch::x86_64::*, mem::MaybeUninit};

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
pub(crate) mod asm;
pub(crate) mod avx2;
pub(crate) mod avx512;
mod group_pair;
pub(super) mod one_lane;
pub(super) mod row_lanes;
pub(crate) mod sse41;

use super::{
  BLOCK_LEN, BLOCK_LEN_U32, CHUNK_LEN, IV, OUT_LEN, PARENT,
  kernels::{InputFlags, Kernel, counter_after},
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
    let InputFlags { each, first, last } = InputFlags::new::<LEN>(flags);
    Self {
      inputs,
      blocks: LEN / BLOCK_LEN,
      key,
      counter,
      increment_counter: LEN == CHUNK_LEN,
      flags: each,
      flags_start: first,
      flags_end: last,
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

/// Compresses complete blocks of one input. The rows of the chaining value stay in registers between the blocks.
///
/// # Safety
///
/// The current CPU must support SSE4.1.
#[inline(always)]
unsafe fn compress_rows(
  mut rows: [__m128i; 2],
  blocks: &[[u8; BLOCK_LEN]],
  counter: u64,
  flags: InputFlags,
) -> [__m128i; 2] {
  let mut block_flags = flags.each | flags.first;
  for (index, block) in blocks.iter().enumerate() {
    if index.strict_add(1) == blocks.len() {
      block_flags |= flags.last;
    }
    // SAFETY: the caller provides SSE4.1, and `block` is one complete block.
    let [low, high, ..] = unsafe { compress(rows, load_block(block.as_ptr()), counter, BLOCK_LEN_U32, block_flags) };
    rows = [low, high];
    block_flags = flags.each;
  }
  rows
}

/// Compresses complete blocks of one input into `cv`.
///
/// # Safety
///
/// The current CPU must support SSE4.1.
#[inline(always)]
unsafe fn compress_blocks(cv: &mut [u32; 8], blocks: &[[u8; BLOCK_LEN]], counter: u64, flags: InputFlags) {
  // SAFETY: the caller provides SSE4.1, and `cv` holds 32 writable bytes.
  unsafe {
    store_cv(
      compress_rows(load_cv(cv), blocks, counter, flags),
      cv.as_mut_ptr().cast(),
    )
  }
}

/// Writes the parent of `left` and `right` to `out`.
///
/// # Safety
///
/// The current CPU must support SSE4.1. `left` and `right` are readable for 32 bytes, and `out` is writable for
/// 32 bytes. `out` can be one of the children.
#[inline(always)]
unsafe fn parent_cv(left: *const u8, right: *const u8, key: &[u32; 8], flags: u32, out: *mut u8) {
  // SAFETY: the caller provides SSE4.1, the 32 bytes of each child, and the 32 bytes of the result.
  unsafe {
    let load = |child: *const u8| [_mm_loadu_si128(child.cast()), _mm_loadu_si128(child.add(16).cast())];
    let ([m0, m1], [m2, m3]) = (load(left), load(right));
    let [low, high, ..] = compress(load_cv(key), [m0, m1, m2, m3], 0, BLOCK_LEN_U32, PARENT | flags);
    store_cv([low, high], out);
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

/// Compresses complete blocks of one input into `cv` with SSE4.1.
///
/// # Safety
///
/// The current CPU must support SSE4.1 and SSSE3.
#[target_feature(enable = "sse4.1,ssse3")]
#[inline(never)]
pub(super) unsafe fn compress_blocks_sse41(
  cv: &mut [u32; 8],
  blocks: &[[u8; BLOCK_LEN]],
  counter: u64,
  flags: InputFlags,
) {
  // SAFETY: this function enables SSE4.1.
  unsafe { compress_blocks(cv, blocks, counter, flags) }
}

/// Compresses complete blocks of one input into `cv` with AVX2.
///
/// # Safety
///
/// The current CPU must support AVX2, SSE4.1, and SSSE3.
#[target_feature(enable = "avx2,sse4.1,ssse3")]
#[inline(never)]
pub(super) unsafe fn compress_blocks_avx2(
  cv: &mut [u32; 8],
  blocks: &[[u8; BLOCK_LEN]],
  counter: u64,
  flags: InputFlags,
) {
  // SAFETY: this function enables SSE4.1.
  unsafe { compress_blocks(cv, blocks, counter, flags) }
}

/// Writes the parent of `left` and `right` to `out`, with SSE4.1.
///
/// # Safety
///
/// The current CPU must support SSE4.1 and SSSE3. The other requirements are those of [`parent_cv`].
#[target_feature(enable = "sse4.1,ssse3")]
#[inline(never)]
pub(crate) unsafe extern "sysv64" fn parent_cv_sse41(
  left: *const u8,
  right: *const u8,
  key: &[u32; 8],
  flags: u32,
  out: *mut u8,
) {
  // SAFETY: this function enables SSE4.1.
  unsafe { parent_cv(left, right, key, flags, out) }
}

/// Writes the parent of `left` and `right` to `out`, with AVX2.
///
/// # Safety
///
/// The current CPU must support AVX2, SSE4.1, and SSSE3. The other requirements are those of [`parent_cv`].
#[target_feature(enable = "avx2,sse4.1,ssse3")]
#[inline(never)]
pub(crate) unsafe extern "sysv64" fn parent_cv_avx2(
  left: *const u8,
  right: *const u8,
  key: &[u32; 8],
  flags: u32,
  out: *mut u8,
) {
  // SAFETY: this function enables SSE4.1.
  unsafe { parent_cv(left, right, key, flags, out) }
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
    // SAFETY: this function enables SSE4.1, and `out` references one writable chaining value.
    unsafe {
      store_cv(
        compress_rows(load_cv(key), blocks, counter, InputFlags::new::<LEN>(flags)),
        out,
      )
    }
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
/// On Zen 5, two groups of sixteen lanes in one pass take less time than one after the other, also when the second group
/// is small. The other inputs take [`hash_groups_avx512`].
///
/// # Safety
///
/// The current CPU must support the features of `kernel`, which is one of the two with AVX-512. `out` must be
/// writable for one chaining value for each input, and it must not overlap an input.
#[inline(always)]
pub(crate) unsafe fn hash_many_avx512<const LEN: usize>(
  kernel: Kernel,
  mut inputs: &[[u8; LEN]],
  key: &[u32; 8],
  mut counter: u64,
  flags: u32,
  mut out: *mut u8,
) {
  while kernel == Kernel::X86Zen5 && inputs.len() > avx512::DEGREE {
    let (pair, rest) = inputs.split_at(inputs.len().min(group_pair::LANES));
    // SAFETY: the caller provides the CPU features, and one writable chaining value for each input.
    unsafe {
      group_pair::hash_many(pair, key, counter, flags, out);
      out = out.add(pair.len().strict_mul(OUT_LEN));
    }
    counter = counter_after::<LEN>(counter, pair.len());
    inputs = rest;
  }
  if !inputs.is_empty() {
    // SAFETY: as above.
    unsafe { hash_groups_avx512(kernel, inputs, key, counter, flags, out) };
  }
}

/// Hashes chunks or parent blocks with AVX-512, in groups of at most sixteen lanes.
///
/// It stays out of line, so the stack of a pass with two groups does not add to its arrays.
///
/// A last group fills the next power of two of lanes, and the empty lanes repeat its last input. One pass costs
/// less than two narrower passes: for chunks, Intel takes 0.73 µs for one or two lanes, 0.77 µs for four, 1.4 µs
/// for eight, and 2.0 µs for sixteen. Zen 5 takes 0.8 µs for two or four lanes, and 1.4 µs for eight or sixteen.
///
/// # Safety
///
/// As for [`hash_many_avx512`].
#[inline(never)]
unsafe fn hash_groups_avx512<const LEN: usize>(
  kernel: Kernel,
  inputs: &[[u8; LEN]],
  key: &[u32; 8],
  mut counter: u64,
  flags: u32,
  mut out: *mut u8,
) {
  // The assembly takes complete blocks only, and it takes a power of two of lanes.
  let hash_lanes = |lanes: &[*const u8; avx512::DEGREE], width: usize, counter, out| {
    let request = HashManyRequest::new::<LEN>(lanes, key, counter, flags, out);
    // SAFETY: the caller provides the CPU features. Each lane references a complete input, and `out` is writable
    // for one chaining value for each lane.
    unsafe {
      cfg_select! {
        any(target_os = "linux", target_os = "macos", target_os = "windows") => {
          asm::hash_many_avx512(request, width);
        }
        _ => {
          let _ = width;
          avx512::hash16(request, BLOCK_LEN_U32);
        }
      }
    }
  };
  let (groups, rest) = inputs.as_chunks::<{ avx512::DEGREE }>();
  for group in groups {
    hash_lanes(
      &group.each_ref().map(|input| input.as_ptr()),
      avx512::DEGREE,
      counter,
      out,
    );
    counter = counter_after::<LEN>(counter, avx512::DEGREE);
    // SAFETY: the caller provides one writable chaining value for each input.
    out = unsafe { out.add(avx512::DEGREE * OUT_LEN) };
  }
  match rest {
    [] => {}
    [input] => {
      let flags = InputFlags::new::<LEN>(flags);
      // SAFETY: the caller provides the CPU features, and one writable chaining value for this input.
      unsafe { one_lane::compress_input(kernel, key.as_ptr().cast(), input, counter, flags, out) };
    }
    _ if LEN == CHUNK_LEN && rest.len() <= row_lanes::MAX_CHUNKS => {
      let (key, input, flags) = (key.as_ptr().cast(), rest.as_flattened(), InputFlags::new::<LEN>(flags));
      // SAFETY: the caller provides the CPU features, and one writable chaining value for each chunk.
      unsafe { row_lanes::hash_chunks(kernel, key, input, counter, flags, row_lanes::Output::Chunks, out) };
    }
    _ => {
      let mut lanes = [core::ptr::null(); avx512::DEGREE];
      point_lanes(&mut lanes, rest);
      let width = rest.len().next_power_of_two();
      if width == rest.len() {
        hash_lanes(&lanes, width, counter, out);
      } else {
        let mut cvs = [MaybeUninit::<[u8; OUT_LEN]>::uninit(); avx512::DEGREE];
        hash_lanes(&lanes, width, counter, cvs.as_mut_ptr().cast());
        // SAFETY: the pass wrote a chaining value for each input, and the caller provides as many at `out`.
        unsafe { core::ptr::copy_nonoverlapping(cvs.as_ptr().cast::<[u8; OUT_LEN]>(), out.cast(), rest.len()) };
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
