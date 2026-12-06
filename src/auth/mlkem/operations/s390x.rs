//! IBM Z z/Vector lane arithmetic for the shared four-lane ML-KEM transforms, and the IBM Z vector
//! compression.

use core::arch::s390x::{
  vec_add, vec_mul, vec_sl, vec_sr, vec_sra, vec_sub, vector_signed_int, vector_unsigned_int, vector_unsigned_long_long,
};
use core::simd::{
  i32x4, i64x2,
  num::{SimdInt, SimdUint},
  u32x4, u64x2,
};

use super::super::{Q_HALF, Q_U32, low_u16, low_u32};

const Q_COMPRESS_DIV_SHIFT: u32 = 33;

/// # Safety
/// The executing CPU must support z/Vector.
#[target_feature(enable = "vector")]
pub(in super::super) unsafe fn compress_values_4<const D: usize>(values: [u16; 4]) -> [u16; 4] {
  let value = u32x4_from_u16(values);
  let shift = u32::try_from(D).expect("ML-KEM compression width fits u32");
  let numerator = wrapping_add_u32x4(wrapping_shl_u32x4(value, shift), u32x4::splat(Q_HALF));
  // SAFETY: this function is already gated by z/Vector and the helper has no additional contract.
  let quotient = unsafe { div_q_compress_u32x4_ct(numerator) };
  u32x4_to_u16(quotient & u32x4::splat((1u32 << D).strict_sub(1)))
}

/// # Safety
/// The executing CPU must support z/Vector.
#[target_feature(enable = "vector")]
pub(in super::super) unsafe fn decompress_values_4<const D: usize>(values: [u16; 4]) -> [u16; 4] {
  let value = u32x4_from_u16(values);
  let shift = u32::try_from(D).expect("ML-KEM compression width fits u32");
  let scaled = wrapping_add_u32x4(
    mul_u32x4_16_ct(u32x4::splat(Q_U32), value),
    u32x4::splat(1u32 << D.strict_sub(1)),
  );
  u32x4_to_u16(wrapping_shr_u32x4(scaled, shift))
}

// Keep modular arithmetic in vector registers; scalar lane arithmetic can lower to
// operand-dependent scalar multiply on IBM Z.
//
// Builds without debug assertions force these lane helpers inline, as the larger steps always are. A debug
// build calls them: an unoptimized build gives each inlined copy its own stack slots, and the ML-KEM-1024
// product accumulation would need more than 64 KiB.
#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn wrapping_add_u32x4(a: u32x4, b: u32x4) -> u32x4 {
  // SAFETY: all callers are inside z/Vector-gated entry points. The portable and
  // architectural vector types have the same integer lane widths and order,
  // and every bit pattern is valid. The intrinsic performs wrapping lane arithmetic.
  unsafe {
    core::mem::transmute(vec_add(
      core::mem::transmute::<u32x4, vector_unsigned_int>(a),
      core::mem::transmute::<u32x4, vector_unsigned_int>(b),
    ))
  }
}

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn wrapping_sub_u32x4(a: u32x4, b: u32x4) -> u32x4 {
  // SAFETY: all callers are inside z/Vector-gated entry points. The portable and
  // architectural vector types have the same integer lane widths and order,
  // and every bit pattern is valid. The intrinsic performs wrapping lane arithmetic.
  unsafe {
    core::mem::transmute(vec_sub(
      core::mem::transmute::<u32x4, vector_unsigned_int>(a),
      core::mem::transmute::<u32x4, vector_unsigned_int>(b),
    ))
  }
}

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn wrapping_add_i32x4(a: i32x4, b: i32x4) -> i32x4 {
  // SAFETY: all callers are inside z/Vector-gated entry points. The portable and
  // architectural vector types have the same integer lane widths and order,
  // and every bit pattern is valid. The intrinsic performs wrapping lane arithmetic.
  unsafe {
    core::mem::transmute(vec_add(
      core::mem::transmute::<i32x4, vector_signed_int>(a),
      core::mem::transmute::<i32x4, vector_signed_int>(b),
    ))
  }
}

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn wrapping_sub_i32x4(a: i32x4, b: i32x4) -> i32x4 {
  // SAFETY: all callers are inside z/Vector-gated entry points. The portable and
  // architectural vector types have the same integer lane widths and order,
  // and every bit pattern is valid. The intrinsic performs wrapping lane arithmetic.
  unsafe {
    core::mem::transmute(vec_sub(
      core::mem::transmute::<i32x4, vector_signed_int>(a),
      core::mem::transmute::<i32x4, vector_signed_int>(b),
    ))
  }
}

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn wrapping_add_u64x2(a: u64x2, b: u64x2) -> u64x2 {
  // SAFETY: all callers are inside z/Vector-gated entry points. The portable and
  // architectural vector types have the same integer lane widths and order,
  // and every bit pattern is valid. The intrinsic performs wrapping lane arithmetic.
  unsafe {
    core::mem::transmute(vec_add(
      core::mem::transmute::<u64x2, vector_unsigned_long_long>(a),
      core::mem::transmute::<u64x2, vector_unsigned_long_long>(b),
    ))
  }
}

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn wrapping_shl_u32x4(value: u32x4, shift: u32) -> u32x4 {
  // SAFETY: all callers are inside z/Vector-gated entry points. These vector types
  // have identical lane layouts and all bit patterns are valid. The intrinsic
  // masks each shift count to the lane width, matching wrapping shift semantics.
  unsafe {
    core::mem::transmute(vec_sl(
      core::mem::transmute::<u32x4, vector_unsigned_int>(value),
      core::mem::transmute::<u32x4, vector_unsigned_int>(u32x4::splat(shift)),
    ))
  }
}

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn wrapping_shr_u32x4(value: u32x4, shift: u32) -> u32x4 {
  // SAFETY: all callers are inside z/Vector-gated entry points. These vector types
  // have identical lane layouts and all bit patterns are valid. The intrinsic
  // masks each shift count to the lane width, matching wrapping shift semantics.
  unsafe {
    core::mem::transmute(vec_sr(
      core::mem::transmute::<u32x4, vector_unsigned_int>(value),
      core::mem::transmute::<u32x4, vector_unsigned_int>(u32x4::splat(shift)),
    ))
  }
}

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn wrapping_shl_i32x4(value: i32x4, shift: u32) -> i32x4 {
  // SAFETY: all callers are inside z/Vector-gated entry points. These vector types
  // have identical lane layouts and all bit patterns are valid. The intrinsic
  // masks each shift count to the lane width, matching wrapping shift semantics.
  unsafe {
    core::mem::transmute(vec_sl(
      core::mem::transmute::<i32x4, vector_signed_int>(value),
      core::mem::transmute::<u32x4, vector_unsigned_int>(u32x4::splat(shift)),
    ))
  }
}

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn wrapping_shr_i32x4(value: i32x4, shift: u32) -> i32x4 {
  // SAFETY: all callers are inside z/Vector-gated entry points. These vector types
  // have identical lane layouts and all bit patterns are valid. The intrinsic
  // masks each shift count to the lane width, matching wrapping shift semantics.
  unsafe {
    core::mem::transmute(vec_sra(
      core::mem::transmute::<i32x4, vector_signed_int>(value),
      core::mem::transmute::<u32x4, vector_unsigned_int>(u32x4::splat(shift)),
    ))
  }
}

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn wrapping_shl_u64x2(value: u64x2, shift: u32) -> u64x2 {
  // SAFETY: all callers are inside z/Vector-gated entry points. These vector types
  // have identical lane layouts and all bit patterns are valid. The intrinsic
  // masks each shift count to the lane width, matching wrapping shift semantics.
  unsafe {
    core::mem::transmute(vec_sl(
      core::mem::transmute::<u64x2, vector_unsigned_long_long>(value),
      core::mem::transmute::<u64x2, vector_unsigned_long_long>(u64x2::splat(u64::from(shift))),
    ))
  }
}

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn wrapping_shr_u64x2(value: u64x2, shift: u32) -> u64x2 {
  // SAFETY: all callers are inside z/Vector-gated entry points. These vector types
  // have identical lane layouts and all bit patterns are valid. The intrinsic
  // masks each shift count to the lane width, matching wrapping shift semantics.
  unsafe {
    core::mem::transmute(vec_sr(
      core::mem::transmute::<u64x2, vector_unsigned_long_long>(value),
      core::mem::transmute::<u64x2, vector_unsigned_long_long>(u64x2::splat(u64::from(shift))),
    ))
  }
}

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn mul_i32x4_16_ct(a: i32x4, b: i32x4) -> i32x4 {
  let a_sign = wrapping_shr_i32x4(a, 31);
  let b_sign = wrapping_shr_i32x4(b, 31);
  let abs_a = wrapping_sub_i32x4(a ^ a_sign, a_sign).cast::<u32>();
  let abs_b = wrapping_sub_i32x4(b ^ b_sign, b_sign).cast::<u32>();
  let magnitude = mul_u32x4_16_ct(abs_a, abs_b);
  let sign = (a_sign ^ b_sign).cast::<u32>();
  wrapping_sub_u32x4(magnitude ^ sign, sign).cast::<i32>()
}

#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn mul_u32x4_16_ct(a: u32x4, b: u32x4) -> u32x4 {
  // SAFETY: all callers are inside z/Vector-gated entry points. The portable and
  // architectural vector types have the same integer lane widths and order,
  // and every bit pattern is valid. The intrinsic performs wrapping lane arithmetic.
  unsafe {
    core::mem::transmute(vec_mul(
      core::mem::transmute::<u32x4, vector_unsigned_int>(a),
      core::mem::transmute::<u32x4, vector_unsigned_int>(b),
    ))
  }
}

/// # Safety
/// The executing CPU must support z/Vector.
#[target_feature(enable = "vector")]
#[inline]
unsafe fn div_q_compress_u32x4_ct(value: u32x4) -> u32x4 {
  let [x0, x1, x2, x3] = value.to_array();
  // SAFETY: this helper is gated by z/Vector and widens the lower two public-width lanes.
  let lo = unsafe { div_q_compress_u64x2_ct(u64x2::from_array([u64::from(x0), u64::from(x1)])) }.to_array();
  // SAFETY: same z/Vector contract and fixed lane widening as above.
  let hi = unsafe { div_q_compress_u64x2_ct(u64x2::from_array([u64::from(x2), u64::from(x3)])) }.to_array();
  u32x4::from_array([low_u32(lo[0]), low_u32(lo[1]), low_u32(hi[0]), low_u32(hi[1])])
}

/// # Safety
/// The executing CPU must support z/Vector.
#[target_feature(enable = "vector")]
#[inline]
unsafe fn div_q_compress_u64x2_ct(value: u64x2) -> u64x2 {
  // Exact reciprocal division for ML-KEM compression:
  // floor(value / 3329) == (value * 2_580_335) >> 33 for value < 2^23.
  // The multiplier is expanded as a fixed shift/add schedule so this path does
  // not reintroduce secret-fed multiply on IBM Z.
  // SAFETY: callers reach this helper only from z/Vector-gated ML-KEM compression entry points.
  let acc = unsafe {
    let acc = opaque_u64x2(value);
    let acc = wrapping_add_u64x2(acc, opaque_u64x2(wrapping_shl_u64x2(value, 1)));
    let acc = wrapping_add_u64x2(acc, opaque_u64x2(wrapping_shl_u64x2(value, 2)));
    let acc = wrapping_add_u64x2(acc, opaque_u64x2(wrapping_shl_u64x2(value, 3)));
    let acc = wrapping_add_u64x2(acc, opaque_u64x2(wrapping_shl_u64x2(value, 5)));
    let acc = wrapping_add_u64x2(acc, opaque_u64x2(wrapping_shl_u64x2(value, 6)));
    let acc = wrapping_add_u64x2(acc, opaque_u64x2(wrapping_shl_u64x2(value, 8)));
    let acc = wrapping_add_u64x2(acc, opaque_u64x2(wrapping_shl_u64x2(value, 9)));
    let acc = wrapping_add_u64x2(acc, opaque_u64x2(wrapping_shl_u64x2(value, 10)));
    let acc = wrapping_add_u64x2(acc, opaque_u64x2(wrapping_shl_u64x2(value, 11)));
    let acc = wrapping_add_u64x2(acc, opaque_u64x2(wrapping_shl_u64x2(value, 12)));
    let acc = wrapping_add_u64x2(acc, opaque_u64x2(wrapping_shl_u64x2(value, 14)));
    let acc = wrapping_add_u64x2(acc, opaque_u64x2(wrapping_shl_u64x2(value, 16)));
    let acc = wrapping_add_u64x2(acc, opaque_u64x2(wrapping_shl_u64x2(value, 17)));
    let acc = wrapping_add_u64x2(acc, opaque_u64x2(wrapping_shl_u64x2(value, 18)));
    wrapping_add_u64x2(acc, opaque_u64x2(wrapping_shl_u64x2(value, 21)))
  };
  wrapping_shr_u64x2(acc, Q_COMPRESS_DIV_SHIFT)
}

/// # Safety
/// The executing CPU must support z/Vector.
#[target_feature(enable = "vector")]
#[inline]
unsafe fn opaque_u64x2(value: u64x2) -> u64x2 {
  let mut out = value;
  // SAFETY: this is an empty z/Vector register barrier. It emits no operation, but prevents LLVM
  // from rewriting the fixed shift/add reciprocal schedule into native multiply instructions.
  unsafe {
    core::arch::asm!("/* {0} */", inout(vreg) out, options(nomem, nostack, preserves_flags));
  }
  out
}

/// # Safety
/// The executing CPU must support z/Vector.
#[target_feature(enable = "vector")]
#[inline]
pub(super) unsafe fn bitmask_u32x4(value: u32x4) -> u32x4 {
  // SAFETY: `u32x4` and `i64x2` are both one 128-bit z/Vector register. The bit pattern is preserved
  // and interpreted only by vector integer instructions.
  let input: i64x2 = unsafe { core::mem::transmute(value & u32x4::splat(1)) };
  let out: i64x2;
  // SAFETY: z/Vector `vlcf` computes two's-complement negation lane-wise. The input lanes are
  // constrained to 0 or 1 immediately above, so the output lanes are exactly 0 or all-ones masks.
  // This is the fixed-work mask operation used by ML-KEM arithmetic to avoid native
  // secret-fed multiply/divide while also avoiding scalar lane extraction.
  unsafe {
    core::arch::asm!(
      "vlcf {out}, {input}",
      out = lateout(vreg) out,
      input = in(vreg) input,
      options(nomem, nostack, pure)
    );
  }
  // SAFETY: `out` is the same 128-bit z/Vector register reinterpreted back to four u32 lanes.
  unsafe { core::mem::transmute(out) }
}

#[inline(always)]
fn u32x4_from_u16(values: [u16; 4]) -> u32x4 {
  u32x4::from_array([
    u32::from(values[0]),
    u32::from(values[1]),
    u32::from(values[2]),
    u32::from(values[3]),
  ])
}

#[inline(always)]
fn u32x4_to_u16(values: u32x4) -> [u16; 4] {
  values.to_array().map(low_u16)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn vector_compress_decompress_matches_scalar_helpers() {
    if !std::arch::is_s390x_feature_detected!("vector") {
      return;
    }

    fn check_width<const D: usize>() {
      for base in (0u16..crate::auth::mlkem::operations::Q).step_by(4) {
        let values = [0u16, 1, 2, 3].map(|offset| base.wrapping_add(offset) % crate::auth::mlkem::operations::Q);
        // SAFETY: the enclosing test checked z/Vector availability.
        let compressed = unsafe { compress_values_4::<D>(values) };
        assert_eq!(
          compressed,
          values.map(crate::auth::mlkem::operations::compress_value::<D>),
          "width {D}, base {base}"
        );
      }
      let limit = 1u16.strict_shl(u32::try_from(D).expect("ML-KEM compression width fits u32"));
      for base in (0u16..limit).step_by(4) {
        let values = [0u16, 1, 2, 3].map(|offset| base.wrapping_add(offset) % limit);
        // SAFETY: the enclosing test checked z/Vector availability.
        let decompressed = unsafe { decompress_values_4::<D>(values) };
        assert_eq!(
          decompressed,
          values.map(crate::auth::mlkem::operations::decompress_value::<D>),
          "width {D}, base {base}"
        );
      }
    }
    check_width::<1>();
    check_width::<4>();
    check_width::<5>();
    check_width::<10>();
    check_width::<11>();
  }

  #[test]
  fn vector_wrapping_arithmetic_matches_scalar_lanes() {
    if !std::arch::is_s390x_feature_detected!("vector") {
      return;
    }
    let a = u32x4::from_array([0, u32::MAX, 0x8000_0000, 17]);
    let b = u32x4::from_array([u32::MAX, 1, 0x8000_0000, 0x1234_5678]);
    assert_eq!(
      wrapping_add_u32x4(a, b).to_array(),
      core::array::from_fn(|i| a[i].wrapping_add(b[i]))
    );
    assert_eq!(
      wrapping_sub_u32x4(a, b).to_array(),
      core::array::from_fn(|i| a[i].wrapping_sub(b[i]))
    );
    assert_eq!(
      mul_u32x4_16_ct(a, b).to_array(),
      core::array::from_fn(|i| a[i].wrapping_mul(b[i]))
    );
    let signed_a = a.cast::<i32>();
    let signed_b = b.cast::<i32>();
    assert_eq!(
      wrapping_add_i32x4(signed_a, signed_b).to_array(),
      core::array::from_fn(|i| signed_a[i].wrapping_add(signed_b[i]))
    );
    assert_eq!(
      wrapping_sub_i32x4(signed_a, signed_b).to_array(),
      core::array::from_fn(|i| signed_a[i].wrapping_sub(signed_b[i]))
    );
    let wide_a = u64x2::from_array([u64::MAX, 0x8000_0000_0000_0000]);
    let wide_b = u64x2::from_array([1, 0x8000_0000_0000_0000]);
    assert_eq!(
      wrapping_add_u64x2(wide_a, wide_b).to_array(),
      core::array::from_fn(|i| wide_a[i].wrapping_add(wide_b[i]))
    );
    for shift in [0, 1, 15, 16, 31, 32, 33, 63, 64, 65] {
      assert_eq!(
        wrapping_shl_u32x4(a, shift).to_array(),
        a.to_array().map(|lane| lane.wrapping_shl(shift))
      );
      assert_eq!(
        wrapping_shr_u32x4(a, shift).to_array(),
        a.to_array().map(|lane| lane.wrapping_shr(shift))
      );
      assert_eq!(
        wrapping_shl_i32x4(signed_a, shift).to_array(),
        signed_a.to_array().map(|lane| lane.wrapping_shl(shift))
      );
      assert_eq!(
        wrapping_shr_i32x4(signed_a, shift).to_array(),
        signed_a.to_array().map(|lane| lane.wrapping_shr(shift))
      );
      assert_eq!(
        wrapping_shl_u64x2(wide_a, shift).to_array(),
        wide_a.to_array().map(|lane| lane.wrapping_shl(shift))
      );
      assert_eq!(
        wrapping_shr_u64x2(wide_a, shift).to_array(),
        wide_a.to_array().map(|lane| lane.wrapping_shr(shift))
      );
    }
  }
}
