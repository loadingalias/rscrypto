//! POWER8 vector lane arithmetic for the shared four-lane ML-KEM transforms.
//!
//! Each helper is one register-only POWER8 vector instruction, so lane arithmetic and masks stay in
//! vector registers without relying on LLVM's scalarization or conditional-selection choices.
//! Word operations act lane by lane, so the little-endian lane numbering does not matter here.

use core::simd::{i32x4, i64x2, u32x4};

/// One POWER8 vector instruction on two 128-bit operands of the same lane type.
macro_rules! binary {
  ($(#[$doc:meta])* $name:ident, $ty:ty, $instruction:literal) => {
    $(#[$doc])*
    #[inline(always)]
    pub(super) fn $name(a: $ty, b: $ty) -> $ty {
      let out: i64x2;
      // SAFETY: The operand types and `i64x2` are one 128-bit vector register with every bit
      // pattern valid. The instruction reads two vector registers and writes one, and touches no
      // memory, stack, or condition register. POWER8 vector support is a default feature of the
      // little-endian POWER targets that compile this module.
      unsafe {
        core::arch::asm!(
          concat!($instruction, " {out}, {a}, {b}"),
          a = in(vreg) core::mem::transmute::<$ty, i64x2>(a),
          b = in(vreg) core::mem::transmute::<$ty, i64x2>(b),
          out = lateout(vreg) out,
          options(nomem, nostack, pure, preserves_flags),
        );
        core::mem::transmute::<i64x2, $ty>(out)
      }
    }
  };
}

/// One POWER8 vector shift of each word by the low five bits of `shift`, the wrapping shift of
/// Rust's 32-bit integers.
macro_rules! shift {
  ($(#[$doc:meta])* $name:ident, $ty:ty, $instruction:literal) => {
    $(#[$doc])*
    #[inline(always)]
    pub(super) fn $name(value: $ty, shift: u32) -> $ty {
      let out: i64x2;
      // SAFETY: As for `binary!`. The shift instruction uses the low five bits of each count lane.
      unsafe {
        core::arch::asm!(
          concat!($instruction, " {out}, {value}, {shift}"),
          value = in(vreg) core::mem::transmute::<$ty, i64x2>(value),
          shift = in(vreg) core::mem::transmute::<u32x4, i64x2>(u32x4::splat(shift)),
          out = lateout(vreg) out,
          options(nomem, nostack, pure, preserves_flags),
        );
        core::mem::transmute::<i64x2, $ty>(out)
      }
    }
  };
}

binary!(
  /// Lane sums modulo 2^32.
  wrapping_add_u32x4,
  u32x4,
  "vadduwm"
);
binary!(
  /// Lane differences modulo 2^32.
  wrapping_sub_u32x4,
  u32x4,
  "vsubuwm"
);
binary!(
  /// Lane sums modulo 2^32.
  wrapping_add_i32x4,
  i32x4,
  "vadduwm"
);
binary!(
  /// Lane differences modulo 2^32.
  wrapping_sub_i32x4,
  i32x4,
  "vsubuwm"
);
binary!(
  /// Lane products of signed 16-bit magnitudes. VMULUWM keeps the low 32 bits of each product,
  /// which is the exact signed product for operands whose product fits 32 bits.
  mul_i32x4_16_ct,
  i32x4,
  "vmuluwm"
);
shift!(
  /// Logical right shift of each lane.
  wrapping_shr_u32x4,
  u32x4,
  "vsrw"
);
shift!(
  /// Left shift of each lane.
  wrapping_shl_i32x4,
  i32x4,
  "vslw"
);
shift!(
  /// Arithmetic right shift of each lane.
  wrapping_shr_i32x4,
  i32x4,
  "vsraw"
);

/// All ones in each lane whose low bit is one, and zero elsewhere.
///
/// # Safety
/// The caller must establish POWER8 vector support, as the IBM Z helper of the same contract
/// requires z/Vector.
#[inline(always)]
pub(super) unsafe fn bitmask_u32x4(value: u32x4) -> u32x4 {
  wrapping_sub_u32x4(u32x4::splat(0), value & u32x4::splat(1))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn lane_arithmetic_matches_scalar_lanes() {
    if !super::super::available() {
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
    let signed_a = i32x4::from_array([0, -1, -32768, 3329]);
    let signed_b = i32x4::from_array([-62209, 65535, 32767, -3329]);
    assert_eq!(
      mul_i32x4_16_ct(signed_a, signed_b).to_array(),
      core::array::from_fn(|i| signed_a[i].wrapping_mul(signed_b[i]))
    );
    assert_eq!(
      wrapping_add_i32x4(signed_a, signed_b).to_array(),
      core::array::from_fn(|i| signed_a[i].wrapping_add(signed_b[i]))
    );
    assert_eq!(
      wrapping_sub_i32x4(signed_a, signed_b).to_array(),
      core::array::from_fn(|i| signed_a[i].wrapping_sub(signed_b[i]))
    );
    for shift in [0, 1, 15, 16, 31, 32, 33, 63, 64, 65] {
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
    }
    // SAFETY: the test returned above unless POWER8 vector support is available.
    let mask = unsafe { bitmask_u32x4(u32x4::from_array([0, 1, 2, 3])) };
    assert_eq!(mask.to_array(), [0, u32::MAX, 0, u32::MAX]);
  }
}
