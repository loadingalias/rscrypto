//! BLAKE3 kernels for AArch64.
//!
//! NEON takes groups of four inputs: a vector holds the same word of each input. On Linux, SVE2 takes groups
//! of four complete chunks. One lane takes general-purpose registers, which are faster than a NEON row kernel.
//!
//! # Safety
//!
//! The kernels for groups require NEON. Dispatch selects them only after it detects that feature.

use core::arch::aarch64::*;

#[cfg(target_os = "linux")]
use super::kernels::counter_after;
use super::{
  BLOCK_LEN, BLOCK_LEN_U32, CHUNK_END, CHUNK_LEN, CHUNK_START, IV, OUT_LEN, PARENT, ROOT,
  four_lanes::{hash_groups, root_output_groups},
  kernels::{InputFlags, secret},
  portable::{MSG_SCHEDULE, block_words},
};
use crate::traits::ct;

// One lane.
//
// The state fills `w0` to `w15`. `x16` addresses the block, and `w17` takes each message word. Vector registers
// hold the other values, so these functions keep nothing on the stack, and no secret word can stay there.

/// The first or the second half of four mixing functions. Each group names the registers `a`, `b`, `c`, and
/// `d` of one function, and the index of its message word.
macro_rules! half_mix {
  ($right_d:literal, $right_b:literal, $($a:literal $b:literal $c:literal $d:literal $word:literal),*) => {
    concat!(
      // The message goes in first. The addition of `b`, which is ready last, then ends the sum.
      $("ldr w17, [x16, #4*", $word, "]\nadd w", $a, ", w", $a, ", w17\n",)*
      $("add w", $a, ", w", $a, ", w", $b, "\n",)*
      $("eor w", $d, ", w", $d, ", w", $a, "\n",)*
      $("ror w", $d, ", w", $d, ", #", $right_d, "\n",)*
      $("add w", $c, ", w", $c, ", w", $d, "\n",)*
      $("eor w", $b, ", w", $b, ", w", $c, "\n",)*
      $("ror w", $b, ", w", $b, ", #", $right_b, "\n",)*
    )
  };
}

/// One round: the columns, then the diagonals. The arguments are one row of `MSG_SCHEDULE`.
macro_rules! round {
  (
    $m0:literal $m1:literal $m2:literal $m3:literal $m4:literal $m5:literal $m6:literal $m7:literal
    $m8:literal $m9:literal $m10:literal $m11:literal $m12:literal $m13:literal $m14:literal $m15:literal
  ) => {
    concat!(
      half_mix!(16, 12, 0 4 8 12 $m0, 1 5 9 13 $m2, 2 6 10 14 $m4, 3 7 11 15 $m6),
      half_mix!(8, 7, 0 4 8 12 $m1, 1 5 9 13 $m3, 2 6 10 14 $m5, 3 7 11 15 $m7),
      half_mix!(16, 12, 0 5 10 15 $m8, 1 6 11 12 $m10, 2 7 8 13 $m12, 3 4 9 14 $m14),
      half_mix!(8, 7, 0 5 10 15 $m9, 1 6 11 12 $m11, 2 7 8 13 $m13, 3 4 9 14 $m15),
    )
  };
}

/// One compression, with the chaining value in `w0` to `w7`, which take the result. The address of the IV is
/// in `x8`, the counter in `x12`, and the block length and the flags in `x14`.
macro_rules! compression {
  () => {
    concat!(
      "ldp w10, w11, [x8, #8]\nldp w8, w9, [x8]\nlsr x13, x12, #32\nlsr x15, x14, #32\n",
      round!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15),
      round!(2 6 3 10 7 0 4 13 1 11 12 5 9 14 15 8),
      round!(3 4 10 12 13 2 7 14 6 5 9 0 11 15 8 1),
      round!(10 7 12 9 14 3 13 15 4 0 11 2 5 8 1 6),
      round!(12 13 9 11 15 10 14 8 7 2 5 3 0 1 6 4),
      round!(9 14 11 5 8 12 15 1 13 3 0 10 2 6 4 7),
      round!(11 15 5 0 1 9 8 6 14 10 2 12 3 4 7 13),
      "eor w0, w0, w8\neor w1, w1, w9\neor w2, w2, w10\neor w3, w3, w11\n",
      "eor w4, w4, w12\neor w5, w5, w13\neor w6, w6, w14\neor w7, w7, w15\n",
    )
  };
}

/// The block length in the low word, and the flags in the high word.
#[inline(always)]
fn length_and_flags(block_len: u32, flags: u32) -> u64 {
  u64::from(block_len) | (u64::from(flags) << 32)
}

/// Compresses one block. Writes the chaining value to `out`. When `wide` is set, writes the root output of 64
/// bytes.
///
/// # Safety
///
/// `out` is writable for 32 bytes, or for 64 bytes when `wide` is set. It can be `cv` only when `wide` is clear.
#[inline(never)]
unsafe fn compress(
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: *mut u32,
  wide: bool,
) {
  let upper = if wide { cv.as_ptr() } else { core::ptr::null() };
  // SAFETY: the loads read the complete inputs, which need no alignment on this architecture. The caller
  // provides the output. The operands list each register that the assembly changes.
  unsafe {
    core::arch::asm!(
      "ldp w2, w3, [x0, #8]",
      "ldp w4, w5, [x0, #16]",
      "ldp w6, w7, [x0, #24]",
      "ldp w0, w1, [x0]",
      compression!(),
      "fmov x16, d16",
      "fmov x17, d17",
      "stp w0, w1, [x16]",
      "stp w2, w3, [x16, #8]",
      "stp w4, w5, [x16, #16]",
      "stp w6, w7, [x16, #24]",
      "cbz x17, 2f",
      "ldp w0, w1, [x17]",
      "ldp w2, w3, [x17, #8]",
      "ldp w4, w5, [x17, #16]",
      "ldp w6, w7, [x17, #24]",
      "eor w8, w8, w0",
      "eor w9, w9, w1",
      "eor w10, w10, w2",
      "eor w11, w11, w3",
      "eor w12, w12, w4",
      "eor w13, w13, w5",
      "eor w14, w14, w6",
      "eor w15, w15, w7",
      "stp w8, w9, [x16, #32]",
      "stp w10, w11, [x16, #40]",
      "stp w12, w13, [x16, #48]",
      "stp w14, w15, [x16, #56]",
      "2:",
      inout("x0") cv.as_ptr() => _, out("x1") _, out("x2") _, out("x3") _,
      out("x4") _, out("x5") _, out("x6") _, out("x7") _,
      inout("x8") IV.as_ptr() => _, out("x9") _, out("x10") _, out("x11") _,
      inout("x12") counter => _, out("x13") _, inout("x14") length_and_flags(block_len, flags) => _, out("x15") _,
      inout("x16") block.as_ptr() => _, out("x17") _,
      in("v16") out, in("v17") upper,
      options(nostack),
    );
  }
}

/// Compresses the blocks of one input into `cv`. The last block holds `last_len` bytes of the input.
///
/// No blocks leave `cv` unchanged. A panic would need a stack frame.
#[inline(never)]
pub(super) fn compress_blocks(
  cv: &mut [u32; 8],
  blocks: &[[u8; BLOCK_LEN]],
  counter: u64,
  last_len: u32,
  flags: InputFlags,
) {
  if blocks.is_empty() {
    return;
  }
  let middle = length_and_flags(BLOCK_LEN_U32, flags.each);
  let last = length_and_flags(last_len, flags.each | flags.last);
  let first = if blocks.len() == 1 { last } else { middle } | length_and_flags(0, flags.first);
  // SAFETY: the loop reads each of the blocks, of which there is at least one. No load needs an alignment on
  // this architecture. The operands list each register that the assembly changes.
  unsafe {
    core::arch::asm!(
      "ldp w2, w3, [x0, #8]",
      "ldp w4, w5, [x0, #16]",
      "ldp w6, w7, [x0, #24]",
      "ldp w0, w1, [x0]",
      "2:",
      "fmov x8, d20",
      "fmov x12, d21",
      compression!(),
      "fmov x17, d17",
      "subs x17, x17, #1",
      "b.eq 3f",
      "fmov d17, x17",
      "fmov x14, d18",
      "fmov x15, d19",
      "cmp x17, #1",
      "csel x14, x15, x14, eq",
      "add x16, x16, #64",
      "b 2b",
      "3:",
      "fmov x17, d16",
      "stp w0, w1, [x17]",
      "stp w2, w3, [x17, #8]",
      "stp w4, w5, [x17, #16]",
      "stp w6, w7, [x17, #24]",
      inout("x0") cv.as_ptr() => _, out("x1") _, out("x2") _, out("x3") _,
      out("x4") _, out("x5") _, out("x6") _, out("x7") _,
      out("x8") _, out("x9") _, out("x10") _, out("x11") _,
      out("x12") _, out("x13") _, inout("x14") first => _, out("x15") _,
      inout("x16") blocks.as_ptr() => _, out("x17") _,
      in("v16") cv.as_mut_ptr(), inout("v17") blocks.len() => _, in("v18") middle, in("v19") last,
      in("v20") IV.as_ptr(), in("v21") counter,
      options(nostack),
    );
  }
}

/// Compresses one block in place.
#[inline(always)]
pub(super) fn compress_block(cv: &mut [u32; 8], block: &[u8; BLOCK_LEN], counter: u64, block_len: u32, flags: u32) {
  let out = cv.as_mut_ptr();
  // SAFETY: `cv` holds the 32 bytes of the result.
  unsafe { compress(cv, block, counter, block_len, flags, out, false) }
}

/// Writes one root-output block.
#[inline(always)]
pub(super) fn root_output_block(
  cv: &[u32; 8],
  block: &[u8; BLOCK_LEN],
  counter: u64,
  block_len: u32,
  flags: u32,
  out: &mut [u8; BLOCK_LEN],
) {
  // SAFETY: `out` holds 64 bytes, and it is a separate borrow.
  unsafe { compress(cv, block, counter, block_len, flags, out.as_mut_ptr().cast(), true) }
}

/// Writes the parent of `left` and `right` to `out`.
///
/// # Safety
///
/// `left` and `right` are readable for 32 bytes, and `out` is writable for 32 bytes. `out` can be one of the
/// children.
#[inline(always)]
pub(super) unsafe fn parent_cv(left: *const u8, right: *const u8, key: &[u32; 8], flags: u32, out: *mut u8) {
  // SAFETY: the caller provides the children and the output, and two chaining values have the size of a block.
  // No load or store needs an alignment on this architecture.
  unsafe {
    let mut children = [*left.cast::<[u8; OUT_LEN]>(), *right.cast::<[u8; OUT_LEN]>()];
    let block = &*children.as_ptr().cast::<[u8; BLOCK_LEN]>();
    compress(key, block, 0, BLOCK_LEN_U32, PARENT | flags, out.cast(), false);
    if secret(flags) {
      ct::zeroize(children.as_flattened_mut());
    }
  }
}

// Four lanes.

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
  let flags = InputFlags::new::<LEN>(flags);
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
#[cfg(target_os = "linux")]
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
  // SAFETY: this function enables NEON, and the caller provides one writable chaining value for each input.
  unsafe { hash_groups(hash4_neon, compress_blocks, inputs, key, counter, flags, out) }
}

/// Hashes chunks or parent blocks. SVE2 takes the groups of four complete chunks.
///
/// # Safety
///
/// The contract of [`hash_many`](super::kernels::hash_many). The current CPU must support NEON and SVE2.
#[cfg(target_os = "linux")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn hash_many_sve2<const LEN: usize>(
  mut inputs: &[[u8; LEN]],
  key: &[u32; 8],
  mut counter: u64,
  flags: u32,
  mut out: *mut u8,
) {
  if LEN == CHUNK_LEN {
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
  // SAFETY: this function enables NEON, and the caller provides one writable chaining value for each input.
  unsafe { hash_many(inputs, key, counter, flags, out) }
}

/// Hashes one to three chunks, and the blocks of the partial chunk after them, in one four-lane pass.
///
/// `out` receives the chaining values of the complete chunks, and then the chaining value of the partial
/// chunk before its last block, which the caller retains. The result counts the blocks that this last
/// chaining value covers.
///
/// # Safety
///
/// The current CPU must support NEON. `input` must hold one to three chunks and then 1 to 1,023 bytes.
/// `out` must be writable for a chaining value for each of them, and it must not overlap `input`.
#[cfg(all(target_endian = "little", not(feature = "portable-only")))]
#[target_feature(enable = "neon")]
pub(super) unsafe fn hash_chunks_and_partial_neon(
  input: &[u8],
  key: &[u32; 8],
  counter: u64,
  flags: u32,
  out: *mut u8,
) -> u8 {
  const LAST_BLOCK: usize = CHUNK_LEN / BLOCK_LEN - 1;
  let whole = input.len().strict_div(CHUNK_LEN);
  let partial_len = input.len().strict_rem(CHUNK_LEN);
  debug_assert!((1..4).contains(&whole) && partial_len != 0);
  let partial_blocks = partial_len.strict_sub(1).strict_div(BLOCK_LEN);

  let mut cv = key.map(|word| vdupq_n_u32(word));
  // SAFETY: this function enables NEON, and the caller provides the output. The first `whole` lanes hold
  // complete chunks, and the partial chunk holds `partial_blocks` complete blocks. Each other read takes
  // the first chunk.
  unsafe {
    if partial_blocks == 0 {
      out
        .cast::<[u8; OUT_LEN]>()
        .add(whole)
        .write(super::words8_to_le_bytes(key));
    }
    let counter = counter_lanes(counter);
    for block in 0..=LAST_BLOCK {
      let inputs = core::array::from_fn(|lane| {
        let has_block = lane < whole || (lane == whole && block < partial_blocks);
        input
          .as_ptr()
          .add(if has_block { lane.strict_mul(CHUNK_LEN) } else { 0 })
      });
      let message = load_transposed(inputs, block.strict_mul(BLOCK_LEN));
      let block_flags = match block {
        0 => flags | CHUNK_START,
        LAST_BLOCK => flags | CHUNK_END,
        _ => flags,
      };
      let state = rounds4(&cv, &message, counter, BLOCK_LEN_U32, block_flags);
      for (word, cv) in cv.iter_mut().enumerate() {
        *cv = veorq_u32(state[word], state[word.strict_add(8)]);
      }
      if block.strict_add(1) == partial_blocks {
        store_cvs(cv, whole..whole.strict_add(1), out);
      }
    }
    store_cvs(cv, 0..whole, out);
  }
  u8::try_from(partial_blocks).expect("a partial BLAKE3 chunk holds fewer than sixteen complete blocks")
}

/// Writes groups of four consecutive root-output blocks. The first block has `counter`.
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
