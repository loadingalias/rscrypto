//! BLAKE3 kernels for AArch64.
//!
//! NEON takes groups of four inputs: a vector holds the same word of each input. On Linux, SVE2 takes groups
//! of four complete chunks. One block takes the portable compression, which is faster than a NEON row kernel.
//!
//! # Safety
//!
//! Each entry point requires NEON. Dispatch selects these kernels only after it detects that feature.

use core::arch::aarch64::*;

#[cfg(all(target_os = "linux", target_endian = "little"))]
use super::kernels::counter_after;
use super::{
  BLOCK_LEN, CHUNK_END, CHUNK_LEN, CHUNK_START, IV, OUT_LEN, ROOT,
  four_lanes::{InputFlags, hash_groups, root_output_groups},
  kernels::{first_flags, last_flags, secret},
  portable::{MSG_SCHEDULE, block_words},
};
#[cfg(all(target_endian = "little", not(feature = "portable-only")))]
use super::{BLOCK_LEN_U32, four_lanes::clear_vectors};
#[cfg(all(target_endian = "little", not(feature = "portable-only")))]
use crate::traits::ct;

/// The low and the high counter words of four lanes. The counter of each lane is `counter` plus its index.
///
/// # Safety
///
/// The current CPU must support NEON.
#[inline(always)]
unsafe fn counter_lanes(counter: u64) -> [uint32x4_t; 2] {
  let [c0, c1, c2, c3, c4, c5, c6, c7] = counter.to_le_bytes();
  // SAFETY: the caller provides NEON, and the array holds one vector.
  unsafe {
    let first = vdupq_n_u32(u32::from_le_bytes([c0, c1, c2, c3]));
    let low = vaddq_u32(first, vld1q_u32([0, 1, 2, 3].as_ptr()));
    // A lane that wrapped carries one into its high word. A true comparison is minus one.
    let high = vsubq_u32(vdupq_n_u32(u32::from_le_bytes([c4, c5, c6, c7])), vcltq_u32(low, first));
    [low, high]
  }
}

/// The table lookup that rotates each word right by 8 bits.
static ROT8_TABLE: [u8; 16] = [1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12];

/// Rotates each word right by `RIGHT` bits. `LEFT` is `32 - RIGHT`.
///
/// # Safety
///
/// The current CPU must support NEON.
#[inline(always)]
unsafe fn rotate_right<const RIGHT: i32, const LEFT: i32>(v: uint32x4_t) -> uint32x4_t {
  // SAFETY: the caller provides NEON.
  unsafe { vsliq_n_u32::<LEFT>(vshrq_n_u32::<RIGHT>(v), v) }
}

/// Transposes four rows of four words.
///
/// # Safety
///
/// The current CPU must support NEON.
#[inline(always)]
unsafe fn transpose_vecs(vecs: &mut [uint32x4_t; 4]) {
  // SAFETY: the caller provides NEON.
  unsafe {
    let rows01 = vtrnq_u32(vecs[0], vecs[1]);
    let rows23 = vtrnq_u32(vecs[2], vecs[3]);
    vecs[0] = vcombine_u32(vget_low_u32(rows01.0), vget_low_u32(rows23.0));
    vecs[1] = vcombine_u32(vget_low_u32(rows01.1), vget_low_u32(rows23.1));
    vecs[2] = vcombine_u32(vget_high_u32(rows01.0), vget_high_u32(rows23.0));
    vecs[3] = vcombine_u32(vget_high_u32(rows01.1), vget_high_u32(rows23.1));
  }
}

/// Loads one block of each of four inputs. Vector `i` of the result holds word `i` of each input.
///
/// # Safety
///
/// The current CPU must support NEON. Each input must be readable for `offset + BLOCK_LEN` bytes.
#[inline(always)]
unsafe fn load_transposed(inputs: [*const u8; 4], offset: usize) -> [uint32x4_t; 16] {
  const {
    assert!(
      cfg!(target_endian = "little"),
      "aarch64 NEON implementation assumes little-endian"
    );
  }
  // SAFETY: the caller provides NEON and the complete blocks. `vld1q_u8` accepts any alignment.
  unsafe {
    let mut message = [vdupq_n_u32(0); 16];
    for (quarter, words) in message.as_chunks_mut::<4>().0.iter_mut().enumerate() {
      let offset = offset.strict_add(quarter.strict_mul(16));
      *words = inputs.map(|input| vreinterpretq_u32_u8(vld1q_u8(input.add(offset))));
      transpose_vecs(words);
    }
    message
  }
}

/// The BLAKE3 mixing function on the state words `a`, `b`, `c`, and `d` of four inputs.
///
/// # Safety
///
/// The current CPU must support NEON.
#[inline(always)]
unsafe fn g4(v: &mut [uint32x4_t; 16], [a, b, c, d]: [usize; 4], x: uint32x4_t, y: uint32x4_t, rotate8: uint8x16_t) {
  // SAFETY: the caller provides NEON.
  unsafe {
    v[a] = vaddq_u32(vaddq_u32(v[a], v[b]), x);
    v[d] = veorq_u32(v[d], v[a]);
    v[d] = vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(v[d])));
    v[c] = vaddq_u32(v[c], v[d]);
    v[b] = rotate_right::<12, 20>(veorq_u32(v[b], v[c]));
    v[a] = vaddq_u32(vaddq_u32(v[a], v[b]), y);
    v[d] = veorq_u32(v[d], v[a]);
    v[d] = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(v[d]), rotate8));
    v[c] = vaddq_u32(v[c], v[d]);
    v[b] = rotate_right::<7, 25>(veorq_u32(v[b], v[c]));
  }
}

/// One round of four blocks.
///
/// # Safety
///
/// The current CPU must support NEON.
#[inline(always)]
unsafe fn round4<const ROUND: usize>(v: &mut [uint32x4_t; 16], m: &[uint32x4_t; 16], rotate8: uint8x16_t) {
  let s = MSG_SCHEDULE[ROUND];
  // SAFETY: the caller provides NEON.
  unsafe {
    g4(v, [0, 4, 8, 12], m[s[0]], m[s[1]], rotate8);
    g4(v, [1, 5, 9, 13], m[s[2]], m[s[3]], rotate8);
    g4(v, [2, 6, 10, 14], m[s[4]], m[s[5]], rotate8);
    g4(v, [3, 7, 11, 15], m[s[6]], m[s[7]], rotate8);
    g4(v, [0, 5, 10, 15], m[s[8]], m[s[9]], rotate8);
    g4(v, [1, 6, 11, 12], m[s[10]], m[s[11]], rotate8);
    g4(v, [2, 7, 8, 13], m[s[12]], m[s[13]], rotate8);
    g4(v, [3, 4, 9, 14], m[s[14]], m[s[15]], rotate8);
  }
}

/// The seven rounds of four blocks. Vector `i` of the result holds word `i` of each final state.
///
/// # Safety
///
/// The current CPU must support NEON.
#[inline(always)]
unsafe fn rounds4(
  cv: &[uint32x4_t; 8],
  message: &[uint32x4_t; 16],
  [counter_low, counter_high]: [uint32x4_t; 2],
  block_len: u32,
  flags: u32,
) -> [uint32x4_t; 16] {
  // SAFETY: the caller provides NEON, and the table holds one vector.
  unsafe {
    let rotate8 = vld1q_u8(ROT8_TABLE.as_ptr());
    let mut v = [
      cv[0],
      cv[1],
      cv[2],
      cv[3],
      cv[4],
      cv[5],
      cv[6],
      cv[7],
      vdupq_n_u32(IV[0]),
      vdupq_n_u32(IV[1]),
      vdupq_n_u32(IV[2]),
      vdupq_n_u32(IV[3]),
      counter_low,
      counter_high,
      vdupq_n_u32(block_len),
      vdupq_n_u32(flags),
    ];
    // The compiler does not unroll a loop over the rounds, which costs 3% on Apple M1.
    round4::<0>(&mut v, message, rotate8);
    round4::<1>(&mut v, message, rotate8);
    round4::<2>(&mut v, message, rotate8);
    round4::<3>(&mut v, message, rotate8);
    round4::<4>(&mut v, message, rotate8);
    round4::<5>(&mut v, message, rotate8);
    round4::<6>(&mut v, message, rotate8);
    v
  }
}

/// Writes the chaining values of `lanes`, each at the index of its lane.
///
/// # Safety
///
/// The current CPU must support NEON. `out` must be writable for `lanes.end` chaining values.
#[inline(always)]
unsafe fn store_cvs(mut cv: [uint32x4_t; 8], lanes: core::ops::Range<usize>, out: *mut u8) {
  // SAFETY: the caller provides NEON and the writable output, and a chaining value has two halves of 16 bytes.
  unsafe {
    for (half, rows) in cv.as_chunks_mut::<4>().0.iter_mut().enumerate() {
      transpose_vecs(rows);
      for (lane, row) in rows.iter().enumerate() {
        if lanes.contains(&lane) {
          let offset = lane.strict_mul(OUT_LEN).strict_add(half.strict_mul(16));
          vst1q_u8(out.add(offset), vreinterpretq_u8_u32(*row));
        }
      }
    }
  }
}

/// Hashes four inputs of `input_len` bytes each. `counter` holds the low and the high counter words of
/// the lanes.
///
/// # Safety
///
/// The current CPU must support NEON. Each input must be readable for `input_len` bytes, and `input_len`
/// must be in `1..=CHUNK_LEN`. `out` must be writable for four chaining values.
#[inline(always)]
unsafe fn hash4(
  inputs: [*const u8; 4],
  input_len: usize,
  key: &[u32; 8],
  counter: [uint32x4_t; 2],
  flags: InputFlags,
  out: *mut u8,
) {
  debug_assert!((1..=CHUNK_LEN).contains(&input_len));
  debug_assert!(input_len.is_multiple_of(BLOCK_LEN) || !secret(flags.each));
  let blocks = input_len.div_ceil(BLOCK_LEN);
  // SAFETY: the caller provides NEON, the readable inputs, and the writable output. Each block starts
  // before `input_len`. A partial block is read through its padded copy, which is public: only an unkeyed
  // input ends in a partial block.
  unsafe {
    let mut cv = key.map(|word| vdupq_n_u32(word));
    let mut block_flags = flags.each | flags.first;
    for block in 0..blocks {
      let offset = block.strict_mul(BLOCK_LEN);
      let block_len = input_len.strict_sub(offset).min(BLOCK_LEN);
      if block.strict_add(1) == blocks {
        block_flags |= flags.last;
      }
      let message = if block_len == BLOCK_LEN {
        load_transposed(inputs, offset)
      } else {
        let mut padded = [[0u8; BLOCK_LEN]; 4];
        for (block, input) in padded.iter_mut().zip(inputs) {
          core::ptr::copy_nonoverlapping(input.add(offset), block.as_mut_ptr(), block_len);
        }
        load_transposed(padded.each_ref().map(|block| block.as_ptr()), 0)
      };
      let block_len = u32::try_from(block_len).expect("a BLAKE3 block length fits in u32");
      let v = rounds4(&cv, &message, counter, block_len, block_flags);
      for (word, cv) in cv.iter_mut().enumerate() {
        *cv = veorq_u32(v[word], v[word.strict_add(8)]);
      }
      block_flags = flags.each;
    }

    store_cvs(cv, 0..4, out);
  }
}

/// Hashes four unkeyed inputs of `input_len` bytes each to their root hashes.
///
/// # Safety
///
/// The current CPU must support NEON. Each input must be readable for `input_len` bytes, and `input_len`
/// must be in `1..=CHUNK_LEN`.
#[target_feature(enable = "neon")]
pub(super) unsafe fn hash4_roots(inputs: [*const u8; 4], input_len: usize, out: &mut [[u8; OUT_LEN]; 4]) {
  let flags = InputFlags {
    each: 0,
    first: CHUNK_START,
    last: CHUNK_END | ROOT,
  };
  let zero = vdupq_n_u32(0);
  // SAFETY: the caller upholds the contract of `hash4`, and `out` holds four chaining values.
  unsafe { hash4(inputs, input_len, &IV, [zero; 2], flags, out.as_mut_ptr().cast()) }
}

/// Hashes four chunks with consecutive counters, or four parent blocks.
///
/// # Safety
///
/// The current CPU must support NEON. `out` must be writable for four chaining values.
#[target_feature(enable = "neon")]
unsafe fn hash4_neon<const LEN: usize>(
  inputs: [&[u8; LEN]; 4],
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  let flags = InputFlags {
    each: flags,
    first: first_flags::<LEN>(),
    last: last_flags::<LEN>(),
  };
  // SAFETY: this function enables NEON, each input holds `LEN` bytes, and the caller provides the output.
  unsafe {
    let counter = if LEN == CHUNK_LEN {
      counter_lanes(counter)
    } else {
      [vdupq_n_u32(0); 2]
    };
    hash4(inputs.map(|input| input.as_ptr()), LEN, key, counter, flags, out);
  }
}

/// Hashes four contiguous chunks with SVE2 and writes four chaining values.
///
/// # Safety
///
/// The CPU supports SVE2. `input` is readable for 4,096 bytes, and `key` for eight words. `out` is writable
/// for 128 bytes, and it does not overlap the inputs. No pointer needs an alignment.
#[cfg(all(target_os = "linux", target_endian = "little"))]
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_blake3_hash4_chunks_aarch64_sve2(
  input: *const u8,
  key: *const u32,
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  core::arch::naked_asm!(
    include_str!("aarch64/rscrypto_blake3_hash4_chunks_aarch64_sve2.s"),
    me = sym rscrypto_blake3_hash4_chunks_aarch64_sve2,
  )
}

/// Hashes chunks or parent blocks.
///
/// # Safety
///
/// The contract of [`hash_many`](super::kernels::hash_many). The current CPU must support NEON.
#[target_feature(enable = "neon")]
pub(super) unsafe fn hash_many<const LEN: usize>(
  inputs: &[[u8; LEN]],
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  out: *mut u8,
) {
  #[cfg(all(target_os = "linux", target_endian = "little"))]
  let (inputs, counter, out) = {
    let (mut inputs, mut counter, mut out) = (inputs, counter, out);
    if LEN == CHUNK_LEN && inputs.len() >= 4 && crate::platform::caps().has(crate::platform::caps::aarch64::SVE2) {
      let (groups, rest) = inputs.as_chunks::<4>();
      for group in groups {
        // SAFETY: the CPU supports SVE2, `group` holds four contiguous chunks, and the caller provides one
        // writable chaining value for each input.
        unsafe {
          rscrypto_blake3_hash4_chunks_aarch64_sve2(group.as_ptr().cast(), key.as_ptr(), counter, flags, out);
          out = out.add(4 * OUT_LEN);
        }
        counter = counter_after::<LEN>(counter, 4);
      }
      inputs = rest;
    }
    (inputs, counter, out)
  };
  // SAFETY: this function enables NEON, and the caller provides one writable chaining value for each input.
  unsafe { hash_groups(hash4_neon, inputs, key, counter, flags, out) }
}

/// Hashes one to three chunks, and the blocks of the partial chunk after them, in one four-lane pass.
///
/// `out[..whole]` receives the chaining values of the `whole` complete chunks. `out[whole]` receives the
/// chaining value of the partial chunk before its last block, which the caller retains. The result counts
/// the blocks that this chaining value covers.
///
/// # Safety
///
/// The current CPU must support NEON. `input` must hold one to three chunks and then 1 to 1,023 bytes, and
/// `out` must hold a chaining value for each of them.
#[cfg(all(target_endian = "little", not(feature = "portable-only")))]
#[target_feature(enable = "neon")]
pub(super) unsafe fn hash_chunks_and_partial_neon(
  input: &[u8],
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  out: &mut [[u32; 8]],
) -> u8 {
  const LAST_BLOCK: usize = CHUNK_LEN / BLOCK_LEN - 1;
  let whole = input.len().strict_div(CHUNK_LEN);
  let partial_len = input.len().strict_rem(CHUNK_LEN);
  debug_assert!((1..4).contains(&whole) && partial_len != 0 && out.len() > whole);
  let partial_blocks = partial_len.strict_sub(1).strict_div(BLOCK_LEN);
  out[whole] = *key;
  let out = out.as_mut_ptr().cast::<u8>();

  let mut cv = key.map(|word| vdupq_n_u32(word));
  let mut message = [vdupq_n_u32(0); 16];
  let mut state = message;
  // SAFETY: this function enables NEON, and the caller provides the output. The first `whole` lanes hold
  // complete chunks, and the partial chunk holds `partial_blocks` complete blocks. Each other read takes
  // the first chunk.
  unsafe {
    let counter = counter_lanes(counter);
    for block in 0..=LAST_BLOCK {
      let inputs = core::array::from_fn(|lane| {
        let has_block = lane < whole || (lane == whole && block < partial_blocks);
        input
          .as_ptr()
          .add(if has_block { lane.strict_mul(CHUNK_LEN) } else { 0 })
      });
      message = load_transposed(inputs, block.strict_mul(BLOCK_LEN));
      let block_flags = match block {
        0 => flags | CHUNK_START,
        LAST_BLOCK => flags | CHUNK_END,
        _ => flags,
      };
      state = rounds4(&cv, &message, counter, BLOCK_LEN_U32, block_flags);
      for (word, cv) in cv.iter_mut().enumerate() {
        *cv = veorq_u32(state[word], state[word.strict_add(8)]);
      }
      if block.strict_add(1) == partial_blocks {
        store_cvs(cv, whole..whole.strict_add(1), out);
      }
    }
    store_cvs(cv, 0..whole, out);
  }
  if secret(flags) {
    clear_vectors(&mut cv, vdupq_n_u32(0));
    clear_vectors(&mut message, vdupq_n_u32(0));
    clear_vectors(&mut state, vdupq_n_u32(0));
    ct::zeroize_fence();
  }
  u8::try_from(partial_blocks).expect("a partial BLAKE3 chunk holds fewer than sixteen complete blocks")
}

/// Writes consecutive root-output blocks of one node. The first block has `counter`.
///
/// # Safety
///
/// The current CPU must support NEON.
#[inline]
#[target_feature(enable = "neon")]
pub(super) unsafe fn root_output_blocks(
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [[u8; BLOCK_LEN]],
) {
  // SAFETY: this function enables NEON.
  unsafe { root_output_groups(root_output_blocks4, cv, block, counter, block_len, flags, out) }
}

/// Writes four root-output blocks. The block of each lane has `counter` plus the lane index.
///
/// # Safety
///
/// The current CPU must support NEON.
// Inlined, its vector frame would slow the output of a single block.
#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn root_output_blocks4(
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [[u8; BLOCK_LEN]; 4],
) {
  let cv = cv.map(|word| vdupq_n_u32(word));
  let message = block_words(block).map(|word| vdupq_n_u32(word));
  // SAFETY: this function enables NEON, and each block of `out` holds four rows.
  unsafe {
    let v = rounds4(&cv, &message, counter_lanes(counter), block_len, flags);
    let (low, high) = v.split_at(8);
    let mut words = [vdupq_n_u32(0); 16];
    for i in 0..8 {
      words[i] = veorq_u32(low[i], high[i]);
      words[i.strict_add(8)] = veorq_u32(high[i], cv[i]);
    }
    for (quarter, rows) in words.as_chunks_mut::<4>().0.iter_mut().enumerate() {
      transpose_vecs(rows);
      for (out, row) in out.iter_mut().zip(rows) {
        vst1q_u8(out.as_mut_ptr().add(quarter.strict_mul(16)), vreinterpretq_u8_u32(*row));
      }
    }
  }
}
