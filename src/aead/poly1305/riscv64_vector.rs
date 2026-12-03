use core::simd::{num::SimdUint, u32x4, u64x2, u64x4};

use super::{
  FULL_BLOCK_HIBIT, LIMB_MASK, Powers, State, compute_block_scalar_reduction, load_u32_le, mul_unreduced,
  reduce_unreduced,
};
use crate::{aead::AeadByteLengths, traits::ct};

#[inline]
pub(super) fn compute_block(state: &mut State, block: &[u8; 16], partial: bool) {
  // SAFETY: backend selection guarantees the RISC-V V extension before this wrapper is chosen.
  unsafe { compute_block_impl(state, block, partial) }
}

/// Process one Poly1305 block through the RISC-V vector multiplier.
///
/// # Safety
///
/// The executing CPU must support the RISC-V V extension.
#[target_feature(enable = "v")]
unsafe fn compute_block_impl(state: &mut State, block: &[u8; 16], partial: bool) {
  compute_block_scalar_reduction(state, block, partial, |lhs, rhs| {
    // SAFETY: target_feature ensures RVV availability for this entire wrapper.
    unsafe { sum4_mul(lhs, rhs) }
  });
}

/// Vectorized 4-element dot product using two 64-bit RVV lane multiplies.
///
/// # Safety
///
/// The executing CPU must support the RISC-V V extension.
#[target_feature(enable = "v")]
unsafe fn sum4_mul(lhs: [u32; 4], rhs: [u32; 4]) -> u64 {
  let a_lo = u64x2::from_array([u64::from(lhs[0]), u64::from(lhs[1])]);
  let b_lo = u64x2::from_array([u64::from(rhs[0]), u64::from(rhs[1])]);
  let prod_lo = wrapping_mul2(a_lo, b_lo);

  let a_hi = u64x2::from_array([u64::from(lhs[2]), u64::from(lhs[3])]);
  let b_hi = u64x2::from_array([u64::from(rhs[2]), u64::from(rhs[3])]);
  let prod_hi = wrapping_mul2(a_hi, b_hi);

  let sum = wrapping_add2(prod_lo, prod_hi);
  let lanes = sum.to_array();
  lanes[0].wrapping_add(lanes[1])
}

/// The RVV four-block Poly1305 state of one AEAD message, fed segment by segment.
///
/// The caller selects it only after `platform::caps().has(riscv::V)`.
pub(super) struct Aead {
  state: State,
  powers: Powers,
  cached: [[u8; 16]; 4],
  num_cached: usize,
}

impl Aead {
  pub(super) fn new(key: &[u8; 32]) -> Self {
    let state = State::new(key);
    let powers = Powers::new(state.r);
    Self {
      state,
      powers,
      cached: [[0u8; 16]; 4],
      num_cached: 0,
    }
  }

  /// Absorb one AEAD segment and zero-pad its final partial block. A segment
  /// that continues the previous one must follow a whole number of blocks.
  pub(super) fn update_padded(&mut self, segment: &[u8]) {
    // SAFETY: the caller selected this state only after it verified the RISC-V V extension.
    unsafe { self.update_padded_rvv(segment) }
  }

  /// Absorb the length block and return the tag.
  pub(super) fn finish(&mut self, lengths: AeadByteLengths) -> [u8; 16] {
    // SAFETY: the caller selected this state only after it verified the RISC-V V extension.
    unsafe { self.finish_rvv(lengths) }
  }

  /// # Safety
  ///
  /// The executing CPU must support the RISC-V V extension.
  #[target_feature(enable = "v")]
  unsafe fn finish_rvv(&mut self, lengths: AeadByteLengths) -> [u8; 16] {
    // SAFETY: RVV cached-block push because:
    // 1. This function is compiled with the RISC-V V target feature.
    // 2. The AEAD length encoding is exactly one full Poly1305 block.
    unsafe {
      push_cached(
        &mut self.cached,
        &mut self.num_cached,
        &mut self.state,
        &self.powers,
        lengths.to_le_bytes_block(),
      )
    };

    for block in self.cached.iter().take(self.num_cached) {
      self.state.compute_block_portable(block, false);
    }

    let tag = self.state.tag();
    ct::zeroize(self.cached.as_flattened_mut());
    tag
  }

  /// # Safety
  ///
  /// The executing CPU must support the RISC-V V extension.
  #[target_feature(enable = "v")]
  unsafe fn update_padded_rvv(&mut self, segment: &[u8]) {
    let mut offset = 0usize;

    while self.num_cached != 0 && offset.strict_add(16) <= segment.len() {
      let mut block = [0u8; 16];
      block.copy_from_slice(&segment[offset..offset.strict_add(16)]);
      // SAFETY: RVV cached-block push because:
      // 1. This function is compiled with the RISC-V V target feature.
      // 2. `block` is a full AEAD block.
      unsafe {
        push_cached(
          &mut self.cached,
          &mut self.num_cached,
          &mut self.state,
          &self.powers,
          block,
        )
      };
      offset = offset.strict_add(16);
    }

    if self.num_cached == 0 {
      let group_len = segment.len().strict_sub(offset).strict_div(64).strict_mul(64);
      let group_end = offset.strict_add(group_len);
      for group in segment[offset..group_end].as_chunks::<64>().0 {
        let blocks = group.as_chunks::<16>().0;
        // SAFETY: direct four-block accumulation because:
        // 1. `group` is a 64-byte exact chunk split into four full Poly1305 blocks.
        // 2. This function is compiled with the RISC-V V target feature.
        // 3. `num_cached == 0`, so direct accumulation preserves AEAD block order.
        unsafe {
          accumulate_4_block_refs(
            [&blocks[0], &blocks[1], &blocks[2], &blocks[3]],
            &mut self.state,
            &self.powers,
          )
        };
      }
      offset = group_end;
    }

    while offset.strict_add(16) <= segment.len() {
      let mut block = [0u8; 16];
      block.copy_from_slice(&segment[offset..offset.strict_add(16)]);
      // SAFETY: RVV cached-block push because:
      // 1. This function is compiled with the RISC-V V target feature.
      // 2. `block` is a full AEAD block.
      unsafe {
        push_cached(
          &mut self.cached,
          &mut self.num_cached,
          &mut self.state,
          &self.powers,
          block,
        )
      };
      offset = offset.strict_add(16);
    }

    let rem = &segment[offset..];
    if !rem.is_empty() {
      let mut block = [0u8; 16];
      block[..rem.len()].copy_from_slice(rem);
      // SAFETY: RVV cached-block push because:
      // 1. This function is compiled with the RISC-V V target feature.
      // 2. AEAD zero-padding makes this a full block.
      unsafe {
        push_cached(
          &mut self.cached,
          &mut self.num_cached,
          &mut self.state,
          &self.powers,
          block,
        )
      };
    }
  }
}

/// Queue one full Poly1305 block and fold the queue when it reaches four blocks.
///
/// # Safety
///
/// The executing CPU must support the RISC-V V extension, and `*num_cached`
/// must be less than four.
#[inline(always)]
unsafe fn push_cached(
  cached: &mut [[u8; 16]; 4],
  num_cached: &mut usize,
  state: &mut State,
  powers: &Powers,
  block: [u8; 16],
) {
  cached[*num_cached] = block;
  *num_cached = (*num_cached).strict_add(1);
  if *num_cached == 4 {
    // SAFETY: RVV four-block accumulation because:
    // 1. Caller is compiled with the RISC-V V target feature.
    // 2. `cached` contains four initialized full AEAD blocks.
    unsafe { accumulate_4_blocks(cached, state, powers) };
    *num_cached = 0;
  }
}

/// Accumulate four consecutive Poly1305 blocks.
///
/// # Safety
///
/// The executing CPU must support the RISC-V V extension.
#[inline(always)]
unsafe fn accumulate_4_blocks(blocks: &[[u8; 16]; 4], state: &mut State, powers: &Powers) {
  // SAFETY: RVV four-block accumulation because:
  // 1. Caller is compiled with the RISC-V V target feature.
  // 2. `blocks` contains four full 16-byte AEAD blocks.
  unsafe { accumulate_4_block_refs([&blocks[0], &blocks[1], &blocks[2], &blocks[3]], state, powers) };
}

/// Accumulate four consecutive Poly1305 blocks supplied by reference.
///
/// # Safety
///
/// The executing CPU must support the RISC-V V extension.
// Builds without debug assertions force this step inline at each of its four sites. A debug build calls it: an
// unoptimized build gives each inlined copy its own stack slots, and `update_padded_rvv` would need 73 KB.
#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn accumulate_4_block_refs(blocks: [&[u8; 16]; 4], state: &mut State, powers: &Powers) {
  let h = mul_unreduced(state.h, powers.r4);
  // SAFETY: RVV spaced-message multiplication because:
  // 1. Caller is compiled with the RISC-V V target feature.
  // 2. `blocks` contains four full 16-byte AEAD blocks.
  let m = unsafe { mul4_spaced_sum_refs(blocks, powers) };
  state.h = reduce_unreduced([
    h[0].wrapping_add(m[0]),
    h[1].wrapping_add(m[1]),
    h[2].wrapping_add(m[2]),
    h[3].wrapping_add(m[3]),
    h[4].wrapping_add(m[4]),
  ]);
}

/// Multiply four spaced messages by descending powers of the Poly1305 key.
///
/// # Safety
///
/// The executing CPU must support the RISC-V V extension.
#[inline(always)]
unsafe fn mul4_spaced_sum_refs(blocks: [&[u8; 16]; 4], powers: &Powers) -> [u64; 5] {
  let b0 = block_limbs(blocks[0]);
  let b1 = block_limbs(blocks[1]);
  let b2 = block_limbs(blocks[2]);
  let b3 = block_limbs(blocks[3]);

  let x0 = lane4(b0[0], b1[0], b2[0], b3[0]);
  let x1 = lane4(b0[1], b1[1], b2[1], b3[1]);
  let x2 = lane4(b0[2], b1[2], b2[2], b3[2]);
  let x3 = lane4(b0[3], b1[3], b2[3], b3[3]);
  let x4 = lane4(b0[4], b1[4], b2[4], b3[4]);

  let r1 = powers.r1;
  let r2 = powers.r2;
  let r3 = powers.r3;
  let r4 = powers.r4;

  let d0 = {
    let r0 = lane4(r4[0], r3[0], r2[0], r1[0]);
    let s4 = lane4(
      r4[4].wrapping_mul(5),
      r3[4].wrapping_mul(5),
      r2[4].wrapping_mul(5),
      r1[4].wrapping_mul(5),
    );
    let s3 = lane4(
      r4[3].wrapping_mul(5),
      r3[3].wrapping_mul(5),
      r2[3].wrapping_mul(5),
      r1[3].wrapping_mul(5),
    );
    let s2 = lane4(
      r4[2].wrapping_mul(5),
      r3[2].wrapping_mul(5),
      r2[2].wrapping_mul(5),
      r1[2].wrapping_mul(5),
    );
    let s1 = lane4(
      r4[1].wrapping_mul(5),
      r3[1].wrapping_mul(5),
      r2[1].wrapping_mul(5),
      r1[1].wrapping_mul(5),
    );
    dot5_sum([x0, x1, x2, x3, x4], [r0, s4, s3, s2, s1])
  };
  let d1 = {
    let r1v = lane4(r4[1], r3[1], r2[1], r1[1]);
    let r0 = lane4(r4[0], r3[0], r2[0], r1[0]);
    let s4 = lane4(
      r4[4].wrapping_mul(5),
      r3[4].wrapping_mul(5),
      r2[4].wrapping_mul(5),
      r1[4].wrapping_mul(5),
    );
    let s3 = lane4(
      r4[3].wrapping_mul(5),
      r3[3].wrapping_mul(5),
      r2[3].wrapping_mul(5),
      r1[3].wrapping_mul(5),
    );
    let s2 = lane4(
      r4[2].wrapping_mul(5),
      r3[2].wrapping_mul(5),
      r2[2].wrapping_mul(5),
      r1[2].wrapping_mul(5),
    );
    dot5_sum([x0, x1, x2, x3, x4], [r1v, r0, s4, s3, s2])
  };
  let d2 = {
    let r2v = lane4(r4[2], r3[2], r2[2], r1[2]);
    let r1v = lane4(r4[1], r3[1], r2[1], r1[1]);
    let r0 = lane4(r4[0], r3[0], r2[0], r1[0]);
    let s4 = lane4(
      r4[4].wrapping_mul(5),
      r3[4].wrapping_mul(5),
      r2[4].wrapping_mul(5),
      r1[4].wrapping_mul(5),
    );
    let s3 = lane4(
      r4[3].wrapping_mul(5),
      r3[3].wrapping_mul(5),
      r2[3].wrapping_mul(5),
      r1[3].wrapping_mul(5),
    );
    dot5_sum([x0, x1, x2, x3, x4], [r2v, r1v, r0, s4, s3])
  };
  let d3 = {
    let r3v = lane4(r4[3], r3[3], r2[3], r1[3]);
    let r2v = lane4(r4[2], r3[2], r2[2], r1[2]);
    let r1v = lane4(r4[1], r3[1], r2[1], r1[1]);
    let r0 = lane4(r4[0], r3[0], r2[0], r1[0]);
    let s4 = lane4(
      r4[4].wrapping_mul(5),
      r3[4].wrapping_mul(5),
      r2[4].wrapping_mul(5),
      r1[4].wrapping_mul(5),
    );
    dot5_sum([x0, x1, x2, x3, x4], [r3v, r2v, r1v, r0, s4])
  };
  let d4 = {
    let r4v = lane4(r4[4], r3[4], r2[4], r1[4]);
    let r3v = lane4(r4[3], r3[3], r2[3], r1[3]);
    let r2v = lane4(r4[2], r3[2], r2[2], r1[2]);
    let r1v = lane4(r4[1], r3[1], r2[1], r1[1]);
    let r0 = lane4(r4[0], r3[0], r2[0], r1[0]);
    dot5_sum([x0, x1, x2, x3, x4], [r4v, r3v, r2v, r1v, r0])
  };

  [d0, d1, d2, d3, d4]
}

#[inline(always)]
fn block_limbs(block: &[u8; 16]) -> [u32; 5] {
  [
    load_u32_le(&block[0..4]) & LIMB_MASK,
    (load_u32_le(&block[3..7]) >> 2) & LIMB_MASK,
    (load_u32_le(&block[6..10]) >> 4) & LIMB_MASK,
    (load_u32_le(&block[9..13]) >> 6) & LIMB_MASK,
    (load_u32_le(&block[12..16]) >> 8) | FULL_BLOCK_HIBIT,
  ]
}

#[inline(always)]
fn lane4(a: u32, b: u32, c: u32, d: u32) -> u32x4 {
  u32x4::from_array([a, b, c, d])
}

#[inline(always)]
fn widen(value: u32x4) -> u64x4 {
  value.cast::<u64>()
}

#[inline(always)]
fn wrapping_mul2(lhs: u64x2, rhs: u64x2) -> u64x2 {
  core::ops::Mul::mul(lhs, rhs)
}

#[inline(always)]
fn wrapping_add2(lhs: u64x2, rhs: u64x2) -> u64x2 {
  core::ops::Add::add(lhs, rhs)
}

#[inline(always)]
fn wrapping_mul4(lhs: u64x4, rhs: u64x4) -> u64x4 {
  core::ops::Mul::mul(lhs, rhs)
}

#[inline(always)]
fn wrapping_add4(lhs: u64x4, rhs: u64x4) -> u64x4 {
  core::ops::Add::add(lhs, rhs)
}

#[inline(always)]
fn dot5_sum(x: [u32x4; 5], y: [u32x4; 5]) -> u64 {
  let mut sum = wrapping_mul4(widen(x[0]), widen(y[0]));
  sum = wrapping_add4(sum, wrapping_mul4(widen(x[1]), widen(y[1])));
  sum = wrapping_add4(sum, wrapping_mul4(widen(x[2]), widen(y[2])));
  sum = wrapping_add4(sum, wrapping_mul4(widen(x[3]), widen(y[3])));
  sum = wrapping_add4(sum, wrapping_mul4(widen(x[4]), widen(y[4])));
  let lanes = sum.to_array();
  lanes[0]
    .wrapping_add(lanes[1])
    .wrapping_add(lanes[2])
    .wrapping_add(lanes[3])
}
