//! BLAKE3 with portable SIMD, for IBM Z, POWER, and RISC-V.
//!
//! Each vector holds four words. The chunk and parent kernels process four inputs at a time: a vector
//! holds the same word of each input. The functions for one node hold one row of the state in each
//! vector. The blocks of a single chunk use the portable loop.
//!
//! Each entry point enables the vector feature of its target. Dispatch selects these kernels only after
//! it detects that feature. The helpers are `inline(always)`, so they compile with the same feature.

use core::simd::{Simd, ToBytes, u32x4};

use super::{
  BLOCK_LEN, BLOCK_LEN_U32, CHUNK_END, CHUNK_LEN, CHUNK_START, IV, OUT_LEN, PARENT,
  kernels::{hash_many_contiguous_portable, secret},
  portable::{MSG_SCHEDULE, block_words},
};
use crate::traits::ct;

const LANES: usize = 4;

/// Splits a counter into its low and high words.
#[inline(always)]
fn counter_words(counter: u64) -> (u32, u32) {
  let [c0, c1, c2, c3, c4, c5, c6, c7] = counter.to_le_bytes();
  (
    u32::from_le_bytes([c0, c1, c2, c3]),
    u32::from_le_bytes([c4, c5, c6, c7]),
  )
}

/// Adds modulo 2^32 in each lane.
#[inline(always)]
fn add(lhs: u32x4, rhs: u32x4) -> u32x4 {
  core::ops::Add::add(lhs, rhs)
}

#[inline(always)]
fn rotate_right<const N: u32>(value: u32x4) -> u32x4 {
  let right = core::ops::Shr::shr(value, u32x4::splat(N));
  let left = core::ops::Shl::shl(value, u32x4::splat(32u32.strict_sub(N)));
  right | left
}

/// The quarter round in each lane.
#[inline(always)]
fn g(mut a: u32x4, mut b: u32x4, mut c: u32x4, mut d: u32x4, x: u32x4, y: u32x4) -> (u32x4, u32x4, u32x4, u32x4) {
  a = add(add(a, b), x);
  d = rotate_right::<16>(d ^ a);
  c = add(c, d);
  b = rotate_right::<12>(b ^ c);
  a = add(add(a, b), y);
  d = rotate_right::<8>(d ^ a);
  c = add(c, d);
  b = rotate_right::<7>(b ^ c);
  (a, b, c, d)
}

// One node: a vector holds one row of the state.

/// Compresses one block. `word(i)` returns message word `i`.
///
/// Returns the four rows of the output. The first two rows are the new chaining value.
#[inline(always)]
fn compress(cv: &[u32; 8], word: impl Fn(usize) -> u32, counter: u64, block_len: u32, flags: u32) -> [u32x4; 4] {
  let cv_low = u32x4::from_slice(&cv[..LANES]);
  let cv_high = u32x4::from_slice(&cv[LANES..]);
  let (counter_low, counter_high) = counter_words(counter);
  let (mut a, mut b) = (cv_low, cv_high);
  let mut c = u32x4::from_slice(&IV[..LANES]);
  let mut d = u32x4::from_array([counter_low, counter_high, block_len, flags]);

  macro_rules! round {
    ($round:literal) => {{
      let s = &MSG_SCHEDULE[$round];
      let row = |i0: usize, i1: usize, i2: usize, i3: usize| {
        u32x4::from_array([word(s[i0]), word(s[i1]), word(s[i2]), word(s[i3])])
      };
      (a, b, c, d) = g(a, b, c, d, row(0, 2, 4, 6), row(1, 3, 5, 7));
      // Rotate the rows, so that each column holds a diagonal.
      b = b.rotate_elements_left::<1>();
      c = c.rotate_elements_left::<2>();
      d = d.rotate_elements_left::<3>();
      (a, b, c, d) = g(a, b, c, d, row(8, 10, 12, 14), row(9, 11, 13, 15));
      b = b.rotate_elements_left::<3>();
      c = c.rotate_elements_left::<2>();
      d = d.rotate_elements_left::<1>();
    }};
  }

  round!(0);
  round!(1);
  round!(2);
  round!(3);
  round!(4);
  round!(5);
  round!(6);

  [a ^ c, b ^ d, c ^ cv_low, d ^ cv_high]
}

/// Compresses one encoded block. Returns the two rows of the new chaining value.
#[inline(always)]
fn compress_block(cv: &[u32; 8], block: &[u8; BLOCK_LEN], counter: u64, block_len: u32, flags: u32) -> [u32x4; 2] {
  let mut words = block_words(block);
  let [low, high, ..] = compress(cv, |i| words[i], counter, block_len, flags);
  if secret(flags) {
    ct::zeroize_words(&mut words);
  }
  [low, high]
}

/// Compresses one encoded block in place.
///
/// # Safety
///
/// The CPU supports the vector feature of the target.
#[cfg_attr(target_arch = "s390x", target_feature(enable = "vector"))]
#[cfg_attr(target_arch = "powerpc64", target_feature(enable = "vsx"))]
#[cfg_attr(target_arch = "riscv64", target_feature(enable = "v"))]
pub(super) fn compress_in_place(cv: &mut [u32; 8], block: &[u8; BLOCK_LEN], counter: u64, block_len: u32, flags: u32) {
  let [low, high] = compress_block(cv, block, counter, block_len, flags);
  low.copy_to_slice(&mut cv[..LANES]);
  high.copy_to_slice(&mut cv[LANES..]);
}

/// Replaces `right` with the parent of `left` and `right`.
///
/// # Safety
///
/// The CPU supports the vector feature of the target.
#[cfg_attr(target_arch = "s390x", target_feature(enable = "vector"))]
#[cfg_attr(target_arch = "powerpc64", target_feature(enable = "vsx"))]
#[cfg_attr(target_arch = "riscv64", target_feature(enable = "v"))]
pub(super) fn parent_cv(left: &[u32; 8], right: &mut [u32; 8], key: &[u32; 8], flags: u32) {
  let word = |i: usize| if i < 8 { left[i] } else { right[i.strict_sub(8)] };
  let [low, high, ..] = compress(key, word, 0, BLOCK_LEN_U32, PARENT | flags);
  low.copy_to_slice(&mut right[..LANES]);
  high.copy_to_slice(&mut right[LANES..]);
}

/// Writes one root-output block.
///
/// # Safety
///
/// The CPU supports the vector feature of the target.
#[cfg_attr(target_arch = "s390x", target_feature(enable = "vector"))]
#[cfg_attr(target_arch = "powerpc64", target_feature(enable = "vsx"))]
#[cfg_attr(target_arch = "riscv64", target_feature(enable = "v"))]
pub(super) fn root_output_block(
  cv: &[u32; 8],
  words: &[u32; 16],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [u8; 2 * OUT_LEN],
) {
  let rows = compress(cv, |i| words[i], counter, block_len, flags);
  for (out, row) in out.as_chunks_mut::<16>().0.iter_mut().zip(rows) {
    *out = row.to_le_bytes().to_array();
  }
}

// Four inputs: a vector holds the same word of each input.

/// Transposes four rows of four words.
#[inline(always)]
fn transpose(a: u32x4, b: u32x4, c: u32x4, d: u32x4) -> [u32x4; LANES] {
  let (ac_low, ac_high) = a.interleave(c);
  let (bd_low, bd_high) = b.interleave(d);
  let (row0, row1) = ac_low.interleave(bd_low);
  let (row2, row3) = ac_high.interleave(bd_high);
  [row0, row1, row2, row3]
}

/// Loads one block for each lane. Vector `i` of the result holds message word `i` of each block.
#[inline(always)]
fn load(blocks: [&[u8; BLOCK_LEN]; LANES]) -> [u32x4; 16] {
  let [a, b, c, d] = blocks.map(|block| block.as_chunks::<16>().0);
  let mut words = [u32x4::splat(0); 16];
  for (i, words) in words.as_chunks_mut::<LANES>().0.iter_mut().enumerate() {
    let row = |quarters: &[[u8; 16]]| u32x4::from_le_bytes(Simd::from_array(quarters[i]));
    *words = transpose(row(a), row(b), row(c), row(d));
  }
  words
}

/// Writes the chaining value of lane `i` to `out[i]`.
///
/// # Safety
///
/// `out` references four writable chaining values.
#[inline(always)]
unsafe fn store(cv: &[u32x4; 8], out: *mut [u8; OUT_LEN]) {
  let low = transpose(cv[0], cv[1], cv[2], cv[3]);
  let high = transpose(cv[4], cv[5], cv[6], cv[7]);
  for (lane, (low, high)) in low.into_iter().zip(high).enumerate() {
    // SAFETY: `lane` is less than four, and a chaining value holds two halves of 16 bytes.
    unsafe {
      let half = out.add(lane).cast::<[u8; 16]>();
      half.write(low.to_le_bytes().to_array());
      half.add(1).write(high.to_le_bytes().to_array());
    }
  }
}

// An optimized build inlines each round. A debug build calls it, because an unoptimized build gives each
// inlined copy its own stack slots, and `hash_many_contiguous` would need 117 KB.
#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn round(v: &mut [u32x4; 16], m: &[u32x4; 16], round: usize) {
  let s = &MSG_SCHEDULE[round];
  macro_rules! mix {
    ($a:literal, $b:literal, $c:literal, $d:literal, $x:literal, $y:literal) => {
      (v[$a], v[$b], v[$c], v[$d]) = g(v[$a], v[$b], v[$c], v[$d], m[s[$x]], m[s[$y]]);
    };
  }
  mix!(0, 4, 8, 12, 0, 1);
  mix!(1, 5, 9, 13, 2, 3);
  mix!(2, 6, 10, 14, 4, 5);
  mix!(3, 7, 11, 15, 6, 7);
  mix!(0, 5, 10, 15, 8, 9);
  mix!(1, 6, 11, 12, 10, 11);
  mix!(2, 7, 8, 13, 12, 13);
  mix!(3, 4, 9, 14, 14, 15);
}

/// Compresses one full block in each lane.
#[inline(always)]
fn compress_lanes(cv: &mut [u32x4; 8], m: &[u32x4; 16], counter: [u32x4; 2], flags: u32) {
  let mut v = [
    cv[0],
    cv[1],
    cv[2],
    cv[3],
    cv[4],
    cv[5],
    cv[6],
    cv[7],
    u32x4::splat(IV[0]),
    u32x4::splat(IV[1]),
    u32x4::splat(IV[2]),
    u32x4::splat(IV[3]),
    counter[0],
    counter[1],
    u32x4::splat(BLOCK_LEN_U32),
    u32x4::splat(flags),
  ];
  round(&mut v, m, 0);
  round(&mut v, m, 1);
  round(&mut v, m, 2);
  round(&mut v, m, 3);
  round(&mut v, m, 4);
  round(&mut v, m, 5);
  round(&mut v, m, 6);
  let (low, high) = v.split_at(8);
  for ((cv, low), high) in cv.iter_mut().zip(low).zip(high) {
    *cv = *low ^ *high;
  }
}

/// Hashes contiguous full chunks.
///
/// # Safety
///
/// The CPU supports the vector feature of the target. `input` references `num_chunks` readable chunks.
/// `out` references `num_chunks` writable chaining values. The two ranges do not overlap.
#[cfg_attr(target_arch = "s390x", target_feature(enable = "vector"))]
#[cfg_attr(target_arch = "powerpc64", target_feature(enable = "vsx"))]
#[cfg_attr(target_arch = "riscv64", target_feature(enable = "v"))]
pub(super) unsafe fn hash_many_contiguous(
  input: *const u8,
  num_chunks: usize,
  key: &[u32; 8],
  mut counter: u64,
  flags: u32,
  out: *mut u8,
) {
  // SAFETY: the caller provides `num_chunks` readable chunks, and a byte array has alignment 1.
  let chunks = unsafe { core::slice::from_raw_parts(input.cast::<[u8; CHUNK_LEN]>(), num_chunks) };
  let mut out = out.cast::<[u8; OUT_LEN]>();
  let (groups, rest) = chunks.as_chunks::<LANES>();
  for group in groups {
    let [(low0, high0), (low1, high1), (low2, high2), (low3, high3)] =
      [0, 1, 2, 3].map(|lane| counter_words(counter.wrapping_add(lane)));
    let counters = [
      u32x4::from_array([low0, low1, low2, low3]),
      u32x4::from_array([high0, high1, high2, high3]),
    ];
    let [a, b, c, d] = group.each_ref().map(|chunk| chunk.as_chunks::<BLOCK_LEN>().0);
    let mut cv = key.map(u32x4::splat);
    for block in 0..CHUNK_LEN / BLOCK_LEN {
      let start = if block == 0 { CHUNK_START } else { 0 };
      let end = if block == CHUNK_LEN / BLOCK_LEN - 1 {
        CHUNK_END
      } else {
        0
      };
      let m = load([&a[block], &b[block], &c[block], &d[block]]);
      compress_lanes(&mut cv, &m, counters, flags | start | end);
    }
    // SAFETY: each group of four chunks has four chaining values in the output of the caller.
    unsafe {
      store(&cv, out);
      out = out.add(LANES);
    }
    counter = counter.wrapping_add(4);
  }
  if !rest.is_empty() {
    // SAFETY: `rest` holds the last chunks, and `out` references their chaining values.
    unsafe { hash_many_contiguous_portable(rest.as_ptr().cast(), rest.len(), key, counter, flags, out.cast()) };
  }
}

/// Computes the chaining value of each parent block.
///
/// # Safety
///
/// The CPU supports the vector feature of the target.
#[cfg_attr(target_arch = "s390x", target_feature(enable = "vector"))]
#[cfg_attr(target_arch = "powerpc64", target_feature(enable = "vsx"))]
#[cfg_attr(target_arch = "riscv64", target_feature(enable = "v"))]
pub(super) fn parent_cvs_many(parents: &[[u8; BLOCK_LEN]], key: &[u32; 8], flags: u32, out: &mut [[u8; OUT_LEN]]) {
  let (groups, rest) = parents.as_chunks::<LANES>();
  let (out_groups, out_rest) = out.as_chunks_mut::<LANES>();
  for (blocks, out) in groups.iter().zip(out_groups) {
    let mut cv = key.map(u32x4::splat);
    let m = load(blocks.each_ref());
    compress_lanes(&mut cv, &m, [u32x4::splat(0); 2], PARENT | flags);
    // SAFETY: `out` holds four chaining values.
    unsafe { store(&cv, out.as_mut_ptr()) };
  }
  for (block, out) in rest.iter().zip(out_rest) {
    let rows = compress_block(key, block, 0, BLOCK_LEN_U32, PARENT | flags);
    for (out, row) in out.as_chunks_mut::<16>().0.iter_mut().zip(rows) {
      *out = row.to_le_bytes().to_array();
    }
  }
}
