//! BLAKE3 with portable SIMD, for IBM Z, POWER, and RISC-V.
//!
//! Vectors take groups of four inputs: a vector holds the same word of each input. One block takes the
//! portable compression.
//!
//! Each entry point enables the vector feature of its target. Dispatch selects this kernel only after it
//! detects that feature. The helpers are `inline(always)`, so they compile with the same feature.

use core::simd::{Simd, ToBytes, u32x4};

use super::{
  BLOCK_LEN, BLOCK_LEN_U32, CHUNK_LEN, IV, OUT_LEN,
  four_lanes::{hash_groups, root_output_groups},
  kernels::{first_flags, last_flags},
  portable::{MSG_SCHEDULE, block_words},
};

/// The low and the high counter words of four lanes. The counter of each lane is `counter` plus its index.
#[inline(always)]
fn counter_lanes(counter: u64) -> [u32x4; 2] {
  let [a, b, c, d] = [0, 1, 2, 3].map(|lane| {
    let [c0, c1, c2, c3, c4, c5, c6, c7] = counter.wrapping_add(lane).to_le_bytes();
    [
      u32::from_le_bytes([c0, c1, c2, c3]),
      u32::from_le_bytes([c4, c5, c6, c7]),
    ]
  });
  [
    u32x4::from_array([a[0], b[0], c[0], d[0]]),
    u32x4::from_array([a[1], b[1], c[1], d[1]]),
  ]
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

/// Transposes four rows of four words.
#[inline(always)]
fn transpose(a: u32x4, b: u32x4, c: u32x4, d: u32x4) -> [u32x4; 4] {
  let (ac_low, ac_high) = a.interleave(c);
  let (bd_low, bd_high) = b.interleave(d);
  let (row0, row1) = ac_low.interleave(bd_low);
  let (row2, row3) = ac_high.interleave(bd_high);
  [row0, row1, row2, row3]
}

/// Loads one block for each lane. Vector `i` of the result holds message word `i` of each block.
#[inline(always)]
fn load(blocks: [&[u8; BLOCK_LEN]; 4]) -> [u32x4; 16] {
  let [a, b, c, d] = blocks.map(|block| block.as_chunks::<16>().0);
  let mut words = [u32x4::splat(0); 16];
  for (i, words) in words.as_chunks_mut::<4>().0.iter_mut().enumerate() {
    let row = |quarters: &[[u8; 16]]| u32x4::from_le_bytes(Simd::from_array(quarters[i]));
    *words = transpose(row(a), row(b), row(c), row(d));
  }
  words
}

// An optimized build inlines each round. A debug build calls it, because an unoptimized build gives each
// inlined copy its own stack slots, and `hash4` would need 117 KB.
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

/// The seven rounds of four blocks. Vector `i` of the result holds word `i` of each final state.
#[inline(always)]
fn rounds(cv: &[u32x4; 8], m: &[u32x4; 16], counter: [u32x4; 2], block_len: u32, flags: u32) -> [u32x4; 16] {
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
    u32x4::splat(block_len),
    u32x4::splat(flags),
  ];
  round(&mut v, m, 0);
  round(&mut v, m, 1);
  round(&mut v, m, 2);
  round(&mut v, m, 3);
  round(&mut v, m, 4);
  round(&mut v, m, 5);
  round(&mut v, m, 6);
  v
}

/// Hashes four chunks with consecutive counters, or four parent blocks.
///
/// # Safety
///
/// The CPU supports the vector feature of the target. `out` is writable for four chaining values.
#[cfg_attr(target_arch = "s390x", target_feature(enable = "vector"))]
#[cfg_attr(target_arch = "powerpc64", target_feature(enable = "vsx"))]
#[cfg_attr(target_arch = "riscv64", target_feature(enable = "v"))]
unsafe fn hash4<const LEN: usize>(inputs: [&[u8; LEN]; 4], key: &[u32; 8], counter: u64, flags: u32, out: *mut u8) {
  let counter = if LEN == CHUNK_LEN {
    counter_lanes(counter)
  } else {
    [u32x4::splat(0); 2]
  };
  let [a, b, c, d] = inputs.map(|input| input.as_chunks::<BLOCK_LEN>().0);
  let mut cv = key.map(u32x4::splat);
  for block in 0..LEN / BLOCK_LEN {
    let first = if block == 0 { first_flags::<LEN>() } else { 0 };
    let last = if block.strict_add(1) == LEN / BLOCK_LEN {
      last_flags::<LEN>()
    } else {
      0
    };
    let m = load([&a[block], &b[block], &c[block], &d[block]]);
    let v = rounds(&cv, &m, counter, BLOCK_LEN_U32, flags | first | last);
    let (low, high) = v.split_at(8);
    for ((cv, low), high) in cv.iter_mut().zip(low).zip(high) {
      *cv = *low ^ *high;
    }
  }
  let low = transpose(cv[0], cv[1], cv[2], cv[3]);
  let high = transpose(cv[4], cv[5], cv[6], cv[7]);
  for (lane, (low, high)) in low.into_iter().zip(high).enumerate() {
    // SAFETY: `lane` is less than four, and a chaining value holds two halves of 16 bytes.
    unsafe {
      let half = out.add(lane.strict_mul(OUT_LEN)).cast::<[u8; 16]>();
      half.write(low.to_le_bytes().to_array());
      half.add(1).write(high.to_le_bytes().to_array());
    }
  }
}

/// Hashes chunks or parent blocks.
///
/// # Safety
///
/// The contract of [`hash_many`](super::kernels::hash_many). The CPU supports the vector feature of the
/// target.
#[cfg_attr(target_arch = "s390x", target_feature(enable = "vector"))]
#[cfg_attr(target_arch = "powerpc64", target_feature(enable = "vsx"))]
#[cfg_attr(target_arch = "riscv64", target_feature(enable = "v"))]
pub(super) unsafe fn hash_many<const LEN: usize>(
  inputs: &[[u8; LEN]],
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  // SAFETY: this function enables the vector feature, and the caller provides one writable chaining value
  // for each input.
  unsafe { hash_groups(hash4, inputs, key, counter, flags, out) }
}

/// Writes four root-output blocks. The block of each lane has `counter` plus the lane index.
///
/// # Safety
///
/// The CPU supports the vector feature of the target.
// Inlined, its vector frame would slow the output of a single block.
#[inline(never)]
#[cfg_attr(target_arch = "s390x", target_feature(enable = "vector"))]
#[cfg_attr(target_arch = "powerpc64", target_feature(enable = "vsx"))]
#[cfg_attr(target_arch = "riscv64", target_feature(enable = "v"))]
unsafe fn root_output_blocks4(
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [[u8; BLOCK_LEN]; 4],
) {
  let cv = cv.map(u32x4::splat);
  let m = block_words(block).map(u32x4::splat);
  let mut v = rounds(&cv, &m, counter_lanes(counter), block_len, flags);
  let (low, high) = v.split_at_mut(8);
  for ((low, high), cv) in low.iter_mut().zip(high).zip(cv) {
    *low ^= *high;
    *high ^= cv;
  }
  for (quarter, rows) in v.as_chunks::<4>().0.iter().enumerate() {
    let [a, b, c, d] = *rows;
    for (out, row) in out.iter_mut().zip(transpose(a, b, c, d)) {
      out.as_chunks_mut::<16>().0[quarter] = row.to_le_bytes().to_array();
    }
  }
}

/// Writes consecutive root-output blocks of one node. The first block has `counter`.
///
/// # Safety
///
/// The CPU supports the vector feature of the target.
#[cfg_attr(target_arch = "s390x", target_feature(enable = "vector"))]
#[cfg_attr(target_arch = "powerpc64", target_feature(enable = "vsx"))]
#[cfg_attr(target_arch = "riscv64", target_feature(enable = "v"))]
pub(super) unsafe fn root_output_blocks(
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [[u8; BLOCK_LEN]],
) {
  // SAFETY: this function enables the vector feature.
  unsafe { root_output_groups(root_output_blocks4, cv, block, counter, block_len, flags, out) }
}
