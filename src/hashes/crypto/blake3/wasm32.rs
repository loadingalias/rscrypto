//! BLAKE3 with SIMD128, for WebAssembly.
//!
//! Vectors take groups of four inputs: a vector holds the same word of each input. One block takes the
//! portable compression.
//!
//! The module compiles only when the artifact requires SIMD128. Each load and store accepts each alignment,
//! and no function uses a relaxed-SIMD instruction.

use core::arch::wasm32::{
  i8x16_shuffle, i32x4_shuffle, u32x4, u32x4_add, u32x4_shl, u32x4_shr, u32x4_splat, v128, v128_load, v128_or,
  v128_store, v128_xor,
};

use super::{
  BLOCK_LEN, CHUNK_END, CHUNK_LEN, CHUNK_START, IV, OUT_LEN, ROOT,
  four_lanes::{InputFlags, clear_vectors, hash_groups, root_output_groups},
  kernels::{first_flags, last_flags, secret},
  portable::{MSG_SCHEDULE, block_words},
};
use crate::traits::ct;

/// The low and the high counter words of four lanes. The counter of each lane is `counter` plus its index.
#[inline(always)]
fn counter_lanes(counter: u64) -> [v128; 2] {
  let [a, b, c, d] = [0, 1, 2, 3].map(|lane| {
    let [c0, c1, c2, c3, c4, c5, c6, c7] = counter.wrapping_add(lane).to_le_bytes();
    [
      u32::from_le_bytes([c0, c1, c2, c3]),
      u32::from_le_bytes([c4, c5, c6, c7]),
    ]
  });
  [u32x4(a[0], b[0], c[0], d[0]), u32x4(a[1], b[1], c[1], d[1])]
}

#[inline(always)]
fn rotate_right<const N: u32>(value: v128) -> v128 {
  v128_or(u32x4_shr(value, N), u32x4_shl(value, 32u32.strict_sub(N)))
}

#[inline(always)]
fn g(mut a: v128, mut b: v128, mut c: v128, mut d: v128, x: v128, y: v128) -> (v128, v128, v128, v128) {
  // i32x4.add is addition modulo 2^32, matching the portable wrapping_add.
  a = u32x4_add(u32x4_add(a, b), x);
  d = v128_xor(d, a);
  d = i8x16_shuffle::<2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13>(d, d);
  c = u32x4_add(c, d);
  b = rotate_right::<12>(v128_xor(b, c));
  a = u32x4_add(u32x4_add(a, b), y);
  d = v128_xor(d, a);
  d = i8x16_shuffle::<1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12>(d, d);
  c = u32x4_add(c, d);
  b = rotate_right::<7>(v128_xor(b, c));
  (a, b, c, d)
}

#[inline(always)]
fn round_lanes<const ROUND: usize>(v: &mut [v128; 16], m: &[v128; 16]) {
  let s = MSG_SCHEDULE[ROUND];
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

/// Transpose four rows of four words, without changing byte order.
#[inline(always)]
fn transpose(a: v128, b: v128, c: v128, d: v128) -> [v128; 4] {
  let ab0 = i32x4_shuffle::<0, 4, 1, 5>(a, b);
  let ab1 = i32x4_shuffle::<2, 6, 3, 7>(a, b);
  let cd0 = i32x4_shuffle::<0, 4, 1, 5>(c, d);
  let cd1 = i32x4_shuffle::<2, 6, 3, 7>(c, d);
  [
    i32x4_shuffle::<0, 1, 4, 5>(ab0, cd0),
    i32x4_shuffle::<2, 3, 6, 7>(ab0, cd0),
    i32x4_shuffle::<0, 1, 4, 5>(ab1, cd1),
    i32x4_shuffle::<2, 3, 6, 7>(ab1, cd1),
  ]
}

/// Loads one block of each of four inputs. Vector `i` of the result holds word `i` of each input.
///
/// # Safety
///
/// Each input must be readable for `offset + BLOCK_LEN` bytes.
#[inline(always)]
unsafe fn load_transposed(inputs: [*const u8; 4], offset: usize) -> [v128; 16] {
  let mut message = [u32x4_splat(0); 16];
  for (quarter, words) in message.as_chunks_mut::<4>().0.iter_mut().enumerate() {
    let offset = offset.strict_add(quarter.strict_mul(16));
    // SAFETY: the caller provides the complete blocks, and `v128_load` accepts any alignment.
    let [a, b, c, d] = inputs.map(|input| unsafe { v128_load(input.add(offset).cast()) });
    *words = transpose(a, b, c, d);
  }
  message
}

/// The seven rounds of four blocks. `v` holds the chaining values in its first eight vectors. The result is
/// the final state.
#[inline(always)]
fn rounds(v: &mut [v128; 16], m: &[v128; 16], counter: [v128; 2], block_len: u32, flags: u32) {
  for (word, &iv) in v[8..12].iter_mut().zip(&IV) {
    *word = u32x4_splat(iv);
  }
  v[12] = counter[0];
  v[13] = counter[1];
  v[14] = u32x4_splat(block_len);
  v[15] = u32x4_splat(flags);
  round_lanes::<0>(v, m);
  round_lanes::<1>(v, m);
  round_lanes::<2>(v, m);
  round_lanes::<3>(v, m);
  round_lanes::<4>(v, m);
  round_lanes::<5>(v, m);
  round_lanes::<6>(v, m);
}

/// Hashes four inputs of `input_len` bytes each. `counter` holds the low and the high counter words of
/// the lanes.
///
/// # Safety
///
/// Each input must be readable for `input_len` bytes, and `input_len` must be in `1..=CHUNK_LEN`. `out` must
/// be writable for four chaining values.
#[inline(always)]
unsafe fn hash4(
  inputs: [*const u8; 4],
  input_len: usize,
  key: &[u32; 8],
  counter: [v128; 2],
  flags: InputFlags,
  out: *mut u8,
) {
  debug_assert!((1..=CHUNK_LEN).contains(&input_len));
  debug_assert!(input_len.is_multiple_of(BLOCK_LEN) || !secret(flags.each));
  // The first eight vectors carry the chaining values between the blocks.
  let mut state = [u32x4_splat(0); 16];
  for (word, &key_word) in state.iter_mut().zip(key) {
    *word = u32x4_splat(key_word);
  }
  let mut message = [u32x4_splat(0); 16];
  let blocks = input_len.div_ceil(BLOCK_LEN);
  let mut block_flags = flags.each | flags.first;
  for block in 0..blocks {
    let offset = block.strict_mul(BLOCK_LEN);
    let block_len = input_len.strict_sub(offset).min(BLOCK_LEN);
    if block.strict_add(1) == blocks {
      block_flags |= flags.last;
    }
    // SAFETY: each input has `block_len` readable bytes from `offset`. A partial block is read through its
    // padded copy, which is public: only an unkeyed input ends in a partial block.
    message = unsafe {
      if block_len == BLOCK_LEN {
        load_transposed(inputs, offset)
      } else {
        let mut padded = [[0u8; BLOCK_LEN]; 4];
        for (block, input) in padded.iter_mut().zip(inputs) {
          core::ptr::copy_nonoverlapping(input.add(offset), block.as_mut_ptr(), block_len);
        }
        load_transposed(padded.each_ref().map(|block| block.as_ptr()), 0)
      }
    };
    let block_len = u32::try_from(block_len).expect("a BLAKE3 block length fits in u32");
    rounds(&mut state, &message, counter, block_len, block_flags);
    let (cv, upper) = state.split_at_mut(8);
    for (word, upper) in cv.iter_mut().zip(upper) {
      *word = v128_xor(*word, *upper);
    }
    block_flags = flags.each;
  }
  for (half, rows) in state[..8].as_chunks::<4>().0.iter().enumerate() {
    let [a, b, c, d] = *rows;
    for (lane, row) in transpose(a, b, c, d).into_iter().enumerate() {
      let offset = lane.strict_mul(OUT_LEN).strict_add(half.strict_mul(16));
      // SAFETY: the caller provides four writable chaining values, and each has two halves of 16 bytes.
      unsafe { v128_store(out.add(offset).cast(), row) };
    }
  }
  if secret(flags.each) {
    clear_vectors(&mut state, u32x4_splat(0));
    clear_vectors(&mut message, u32x4_splat(0));
    ct::zeroize_fence();
  }
}

/// Hashes four unkeyed inputs of `input_len` bytes each to their root hashes.
///
/// # Safety
///
/// Each input must be readable for `input_len` bytes, and `input_len` must be in `1..=CHUNK_LEN`.
pub(super) unsafe fn hash4_roots(inputs: [*const u8; 4], input_len: usize, out: &mut [[u8; OUT_LEN]; 4]) {
  let flags = InputFlags {
    each: 0,
    first: CHUNK_START,
    last: CHUNK_END | ROOT,
  };
  // SAFETY: the caller upholds the contract of `hash4`, and `out` holds four chaining values.
  unsafe {
    hash4(
      inputs,
      input_len,
      &IV,
      [u32x4_splat(0); 2],
      flags,
      out.as_mut_ptr().cast(),
    )
  }
}

/// Hashes four chunks with consecutive counters, or four parent blocks.
///
/// # Safety
///
/// `out` must be writable for four chaining values.
unsafe fn hash4_inputs<const LEN: usize>(
  inputs: [&[u8; LEN]; 4],
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  let counter = if LEN == CHUNK_LEN {
    counter_lanes(counter)
  } else {
    [u32x4_splat(0); 2]
  };
  let flags = InputFlags {
    each: flags,
    first: first_flags::<LEN>(),
    last: last_flags::<LEN>(),
  };
  // SAFETY: each input holds `LEN` bytes, and the caller provides the output.
  unsafe { hash4(inputs.map(|input| input.as_ptr()), LEN, key, counter, flags, out) }
}

/// Hashes chunks or parent blocks.
///
/// # Safety
///
/// The contract of [`hash_many`](super::kernels::hash_many).
pub(super) unsafe fn hash_many<const LEN: usize>(
  inputs: &[[u8; LEN]],
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  // SAFETY: the caller provides one writable chaining value for each input.
  unsafe { hash_groups(hash4_inputs, inputs, key, counter, flags, out) }
}

/// Writes four root-output blocks. The block of each lane has `counter` plus the lane index.
fn root_output_blocks4(
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [[u8; BLOCK_LEN]; 4],
) {
  let mut state = [u32x4_splat(0); 16];
  for (word, &cv) in state.iter_mut().zip(cv) {
    *word = u32x4_splat(cv);
  }
  let mut message = block_words(block).map(|word| u32x4_splat(word));
  rounds(&mut state, &message, counter_lanes(counter), block_len, flags);
  let (low, high) = state.split_at_mut(8);
  for ((low, high), &cv) in low.iter_mut().zip(high).zip(cv) {
    *low = v128_xor(*low, *high);
    *high = v128_xor(*high, u32x4_splat(cv));
  }
  for (quarter, rows) in state.as_chunks::<4>().0.iter().enumerate() {
    let [a, b, c, d] = *rows;
    for (out, row) in out.iter_mut().zip(transpose(a, b, c, d)) {
      // SAFETY: a block holds four quarters of 16 bytes.
      unsafe { v128_store(out.as_mut_ptr().add(quarter.strict_mul(16)).cast(), row) };
    }
  }
  if secret(flags) {
    clear_vectors(&mut state, u32x4_splat(0));
    clear_vectors(&mut message, u32x4_splat(0));
    ct::zeroize_fence();
  }
}

/// Writes consecutive root-output blocks of one node. The first block has `counter`.
pub(super) fn root_output_blocks(
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [[u8; BLOCK_LEN]],
) {
  // SAFETY: the artifact requires SIMD128.
  unsafe { root_output_groups(root_output_blocks4, cv, block, counter, block_len, flags, out) }
}
