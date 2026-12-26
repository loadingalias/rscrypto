//! Internal Ed25519 point arithmetic.
//!
//! This is the portable extended Edwards baseline using complete addition and
//! a correctness-first scalar-multiplication path.

use core::fmt;

#[cfg(feature = "ed25519")]
use super::scalar;
use super::{field::FieldElement, scalar_radix_16};
use crate::traits::ct;

#[path = "basepoint_tables.rs"]
#[rustfmt::skip]
mod basepoint_tables;
#[cfg(feature = "ed25519")]
#[path = "basepoint_wnaf5_table.rs"]
mod basepoint_wnaf5_table;

pub(crate) use self::basepoint_tables::BASEPOINT_RADIX16_TABLE;
#[cfg(feature = "ed25519")]
pub(crate) use self::basepoint_wnaf5_table::BASEPOINT_WNAF5_TABLE;

#[cfg(feature = "ed25519")]
const EDWARDS_D: FieldElement = FieldElement::from_limbs([
  929_955_233_495_203,
  466_365_720_129_213,
  1_662_059_464_998_953,
  2_033_849_074_728_123,
  1_442_794_654_840_575,
]);
#[cfg(feature = "ed25519")]
pub(crate) const EDWARDS_D2: FieldElement = FieldElement::from_limbs([
  1_859_910_466_990_425,
  932_731_440_258_426,
  1_072_319_116_312_658,
  1_815_898_335_770_999,
  633_789_495_995_903,
]);
#[cfg(feature = "ed25519")]
const BASEPOINT_X: FieldElement = FieldElement::from_limbs([
  1_738_742_601_995_546,
  1_146_398_526_822_698,
  2_070_867_633_025_821,
  562_264_141_797_630,
  587_772_402_128_613,
]);
#[cfg(feature = "ed25519")]
const BASEPOINT_Y: FieldElement = FieldElement::from_limbs([
  1_801_439_850_948_184,
  1_351_079_888_211_148,
  450_359_962_737_049,
  900_719_925_474_099,
  1_801_439_850_948_198,
]);

/// Internal extended Edwards point `(X, Y, Z, T)`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExtendedPoint {
  x: FieldElement,
  y: FieldElement,
  z: FieldElement,
  t: FieldElement,
}

/// Cached affine precompute for mixed Edwards addition (7M per add).
///
/// Used for the static basepoint table where points are precomputed at
/// build time with Z = 1.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct CachedPoint {
  y_plus_x: FieldElement,
  y_minus_x: FieldElement,
  t2d: FieldElement,
}

impl CachedPoint {
  const IDENTITY: Self = Self {
    y_plus_x: FieldElement::ONE,
    y_minus_x: FieldElement::ONE,
    t2d: FieldElement::ZERO,
  };

  /// Borrow the cached-point components.
  #[cfg(all(feature = "ed25519", target_arch = "x86_64", target_feature = "sse2"))]
  #[must_use]
  pub(crate) const fn components(&self) -> (&FieldElement, &FieldElement, &FieldElement) {
    (&self.y_plus_x, &self.y_minus_x, &self.t2d)
  }

  #[must_use]
  #[inline(always)]
  fn neg(&self) -> Self {
    Self {
      y_plus_x: self.y_minus_x,
      y_minus_x: self.y_plus_x,
      t2d: self.t2d.neg(),
    }
  }
}

/// Projective cached precompute for non-affine mixed addition (8M per add).
///
/// Stores `(Y+X, Y-X, Z, 2dT)` in projective form. Costs 1 more field
/// multiply per addition than affine `CachedPoint`, but avoids the
/// expensive field inversion required to convert runtime tables to affine.
#[derive(Clone, Copy)]
#[cfg(feature = "ed25519")]
struct ProjectiveCachedPoint {
  y_plus_x: FieldElement,
  y_minus_x: FieldElement,
  z: FieldElement,
  t2d: FieldElement,
}

#[cfg(feature = "ed25519")]
impl ProjectiveCachedPoint {
  const IDENTITY: Self = Self {
    y_plus_x: FieldElement::ONE,
    y_minus_x: FieldElement::ONE,
    z: FieldElement::ONE,
    t2d: FieldElement::ZERO,
  };

  #[must_use]
  fn from_extended(p: &ExtendedPoint) -> Self {
    Self {
      y_plus_x: p.y.add(&p.x),
      y_minus_x: p.y.sub(&p.x),
      z: p.z,
      t2d: p.t.mul(&EDWARDS_D2),
    }
  }

  #[must_use]
  fn neg(&self) -> Self {
    Self {
      y_plus_x: self.y_minus_x,
      y_minus_x: self.y_plus_x,
      z: self.z,
      t2d: self.t2d.neg(),
    }
  }
}

impl ExtendedPoint {
  /// Extended-coordinate identity point.
  #[must_use]
  pub(crate) const fn identity() -> Self {
    Self {
      x: FieldElement::ZERO,
      y: FieldElement::ONE,
      z: FieldElement::ONE,
      t: FieldElement::ZERO,
    }
  }

  /// Construct an extended point from affine coordinates.
  #[cfg(feature = "ed25519")]
  #[must_use]
  pub(crate) fn from_affine(x: FieldElement, y: FieldElement) -> Self {
    Self {
      x,
      y,
      z: FieldElement::ONE,
      t: x.mul(&y),
    }
  }

  /// Add two extended Edwards points.
  #[cfg(feature = "ed25519")]
  #[must_use]
  pub(crate) fn add(&self, rhs: &Self) -> Self {
    let a = self.y.sub(&self.x).mul(&rhs.y.sub(&rhs.x));
    let b = self.y.add(&self.x).mul(&rhs.y.add(&rhs.x));
    let c = self.t.mul(&rhs.t).mul(&EDWARDS_D2);
    let zz = self.z.mul(&rhs.z);
    let d = zz.add(&zz);
    let e = b.sub(&a);
    let f = d.sub(&c);
    let g = d.add(&c);
    let h = b.add(&a);

    Self {
      x: e.mul(&f),
      y: g.mul(&h),
      z: f.mul(&g),
      t: e.mul(&h),
    }
  }

  /// Add a cached affine point using the mixed-add path.
  #[must_use]
  pub(crate) fn add_cached(&self, rhs: &CachedPoint) -> Self {
    let a = self.y.sub(&self.x).mul(&rhs.y_minus_x);
    let b = self.y.add(&self.x).mul(&rhs.y_plus_x);
    let c = self.t.mul(&rhs.t2d);
    let d = self.z.add(&self.z);
    let e = b.sub(&a);
    let f = d.sub(&c);
    let g = d.add(&c);
    let h = b.add(&a);

    Self {
      x: e.mul(&f),
      y: g.mul(&h),
      z: f.mul(&g),
      t: e.mul(&h),
    }
  }

  /// Add a projective cached point (8M — 1 more than affine cached, but
  /// avoids the inversion needed to build affine runtime tables).
  #[cfg(feature = "ed25519")]
  #[must_use]
  fn add_projective_cached(&self, rhs: &ProjectiveCachedPoint) -> Self {
    let a = self.y.sub(&self.x).mul(&rhs.y_minus_x);
    let b = self.y.add(&self.x).mul(&rhs.y_plus_x);
    let c = self.t.mul(&rhs.t2d);
    let d = self.z.mul(&rhs.z);
    let d2 = d.add(&d);
    let e = b.sub(&a);
    let f = d2.sub(&c);
    let g = d2.add(&c);
    let h = b.add(&a);

    Self {
      x: e.mul(&f),
      y: g.mul(&h),
      z: f.mul(&g),
      t: e.mul(&h),
    }
  }

  /// Double an extended Edwards point.
  ///
  /// Dedicated `dbl-2008-hwcd` formula for `a = -1`: 4 squarings + 4
  /// multiplications, no curve-constant multiply. The general `add(self)`
  /// path costs 4 squarings + 5 multiplications and can't exploit squaring
  /// symmetry in the compiler.
  #[cfg(feature = "ed25519")]
  #[must_use]
  pub(crate) fn double(&self) -> Self {
    let a = self.x.square();
    let b = self.y.square();
    let zz = self.z.square();
    let c = zz.add(&zz); // 2·Z²
    let d = a.neg(); // a·X² = -X² since a = -1
    let e = self.x.add(&self.y).square().sub(&a).sub(&b); // (X+Y)² - X² - Y²
    let g = d.add(&b);
    let f = g.sub(&c);
    let h = d.sub(&b);

    Self {
      x: e.mul(&f),
      y: g.mul(&h),
      z: f.mul(&g),
      t: e.mul(&h),
    }
  }

  /// Compress the point into the standard Ed25519 encoding.
  #[cfg(feature = "ed25519")]
  #[must_use]
  pub(crate) fn to_bytes(self) -> Option<[u8; 32]> {
    let (x, y) = self.to_affine()?;
    Some(Self::encode_affine(x, y))
  }

  /// Encode the normalized affine coordinates `x` and `y`.
  #[cfg(feature = "ed25519")]
  #[must_use]
  pub(crate) fn encode_affine(x: FieldElement, y: FieldElement) -> [u8; 32] {
    let mut bytes = y.to_bytes();
    bytes[31] |= u8::from(x.is_negative()) << 7;
    bytes
  }

  /// Decode a compressed Ed25519 point.
  #[cfg(feature = "ed25519")]
  #[must_use]
  pub(crate) fn from_bytes(bytes: &[u8; 32]) -> Option<Self> {
    let sign = (bytes[31] >> 7) != 0;
    let mut y_bytes = *bytes;
    y_bytes[31] &= 0x7F;
    let y = FieldElement::from_bytes(&y_bytes)?;
    let y2 = y.square();
    let numerator = y2.sub(&FieldElement::ONE);
    let denominator = EDWARDS_D.mul(&y2).add(&FieldElement::ONE);
    let x = numerator.sqrt_ratio(&denominator, sign)?;
    Some(Self::from_affine(x, y))
  }

  /// Standard Ed25519 basepoint.
  #[cfg(feature = "ed25519")]
  #[must_use]
  pub(crate) fn basepoint() -> Self {
    Self::from_affine(BASEPOINT_X, BASEPOINT_Y)
  }

  /// Scalar multiplication by a little-endian 32-byte scalar.
  #[cfg(feature = "ed25519")]
  #[must_use]
  pub(crate) fn scalar_mul(&self, scalar: &[u8; 32]) -> Self {
    let mut acc = Self::identity();

    for byte in scalar.iter().rev().copied() {
      let mut shift = 8u32;
      while shift > 0 {
        shift = shift.strict_sub(1);
        acc = acc.double();
        if ((byte >> shift) & 1) == 1 {
          acc = acc.add(self);
        }
      }
    }

    acc
  }

  /// Variable-base signed radix-16 multiplication using a projective runtime
  /// table (no field inversion).
  #[cfg(feature = "ed25519")]
  #[must_use]
  pub(crate) fn scalar_mul_vartime(&self, scalar: &[u8; 32]) -> Self {
    let digits = scalar_radix_16(scalar);
    let table = projective_cached_multiples(self);
    let mut acc = Self::identity();

    for digit in digits.iter().rev().copied() {
      acc = acc.double().double().double().double();
      if digit != 0 {
        acc = add_signed_projective_cached(acc, &table, digit);
      }
    }

    acc
  }

  /// Fixed-base multiplication for the Ed25519 basepoint.
  ///
  /// Uses a positional radix-16 precompute table. Each signed nibble is added
  /// directly against its `16^i * B` cached multiple, eliminating the
  /// repeated-doubling work from the fixed-base path.
  #[must_use]
  pub(crate) fn scalar_mul_basepoint(scalar: &[u8; 32]) -> Self {
    let digits = scalar_radix_16(scalar);
    let mut acc = Self::identity();

    for (digit, table) in digits.iter().copied().zip(BASEPOINT_RADIX16_TABLE.iter()) {
      let point = select_signed_cached(table, digit);
      acc = acc.add_cached(&point);
    }

    acc
  }

  /// The group inverse `-P`: Edwards negation changes the sign of X and T and
  /// keeps Y and Z, so an affine point stays affine.
  #[cfg(feature = "ed25519")]
  #[must_use]
  pub(crate) fn neg(&self) -> Self {
    Self {
      x: self.x.neg(),
      y: self.y,
      z: self.z,
      t: self.t.neg(),
    }
  }

  /// Convert the point to affine coordinates when `Z != 0`.
  #[cfg(feature = "ed25519")]
  #[must_use]
  pub(crate) fn to_affine(self) -> Option<(FieldElement, FieldElement)> {
    if self.z.is_zero() {
      return None;
    }

    let inv_z = self.z.invert();
    Some((self.x.mul(&inv_z).normalize(), self.y.mul(&inv_z).normalize()))
  }

  /// Map the Edwards point onto the Montgomery `u`-coordinate.
  ///
  /// `u = (Z + Y) / (Z - Y)` is the standard birational map from
  /// Edwards25519 to Curve25519. The identity maps to the Montgomery
  /// 2-torsion point `u = 0`: it has `Z = Y`, and inversion by exponentiation
  /// maps zero to zero, so the map needs no branch on the secret-derived `Z - Y`.
  #[cfg(all(
    feature = "x25519",
    any(
      test,
      miri,
      not(any(
        all(
          target_arch = "aarch64",
          any(target_os = "macos", target_os = "linux"),
          not(feature = "portable-only")
        ),
        all(
          target_arch = "x86_64",
          target_feature = "sse2",
          any(target_os = "linux", target_os = "windows"),
          not(feature = "portable-only")
        )
      ))
    )
  ))]
  #[must_use]
  pub(crate) fn to_montgomery_u(self) -> FieldElement {
    let numerator = self.z.add(&self.y);
    let denominator = self.z.sub(&self.y);
    numerator.mul(&denominator.invert()).normalize()
  }

  /// Compare two extended points without converting to affine coordinates.
  #[cfg(feature = "ed25519")]
  #[must_use]
  pub(crate) fn equals_projective(&self, rhs: &Self) -> bool {
    let zero = [0u8; 32];
    let lhs_z = self.z.normalize().to_bytes();
    let rhs_z = rhs.z.normalize().to_bytes();
    let lhs_x = self.x.mul(&rhs.z).normalize().to_bytes();
    let rhs_x = rhs.x.mul(&self.z).normalize().to_bytes();
    let lhs_y = self.y.mul(&rhs.z).normalize().to_bytes();
    let rhs_y = rhs.y.mul(&self.z).normalize().to_bytes();
    let diff = ct::fixed_eq(&lhs_z, &zero).into_u8()
      | ct::fixed_eq(&rhs_z, &zero).into_u8()
      | (!ct::fixed_eq(&lhs_x, &rhs_x)).into_u8()
      | (!ct::fixed_eq(&lhs_y, &rhs_y)).into_u8();
    ct::opaque(diff) == 0
  }

  /// Construct from raw field elements (no validation).
  #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
  #[must_use]
  pub(crate) const fn from_raw(x: FieldElement, y: FieldElement, z: FieldElement, t: FieldElement) -> Self {
    Self { x, y, z, t }
  }

  /// Borrow the extended-coordinate components.
  #[cfg(any(feature = "ed25519", all(target_arch = "x86_64", target_feature = "sse2")))]
  #[must_use]
  pub(crate) const fn components(&self) -> (&FieldElement, &FieldElement, &FieldElement, &FieldElement) {
    (&self.x, &self.y, &self.z, &self.t)
  }
}

#[inline(always)]
#[must_use]
fn ct_eq_mask_u8(lhs: u8, rhs: u8) -> u64 {
  let diff = u64::from(lhs ^ rhs);
  let is_zero = ((diff | diff.wrapping_neg()) >> 63) ^ 1;
  0u64.wrapping_sub(is_zero)
}

#[inline(always)]
#[must_use]
fn ct_negative_mask_i8(value: i8) -> u64 {
  let bit = u64::from(value.to_ne_bytes()[0] >> 7);
  0u64.wrapping_sub(bit)
}

#[inline(always)]
#[must_use]
fn ct_abs_i8(value: i8) -> u8 {
  let value = value.to_ne_bytes()[0];
  let sign = value >> 7;
  let mask = 0u8.wrapping_sub(sign);
  (value ^ mask).wrapping_add(sign)
}

#[inline]
fn volatile_copy_field(field: &FieldElement) -> FieldElement {
  let mut limbs = [0u64; 5];
  for (output, input) in limbs.iter_mut().zip(field.limbs()) {
    // SAFETY: `input` is an aligned reference to an initialized `u64` that remains live for this read.
    *output = unsafe { core::ptr::read_volatile(input) };
  }
  FieldElement::from_limbs(limbs)
}

#[inline(always)]
#[must_use]
fn select_field(lhs: &FieldElement, rhs: &FieldElement, mask: u64) -> FieldElement {
  let mut out = [0u64; 5];
  for (dst, (&left, &right)) in out.iter_mut().zip(lhs.limbs().iter().zip(rhs.limbs().iter())) {
    *dst = left ^ (mask & (left ^ right));
  }
  FieldElement::from_limbs(out)
}

#[inline(always)]
#[must_use]
fn select_cached(lhs: &CachedPoint, rhs: &CachedPoint, mask: u64) -> CachedPoint {
  CachedPoint {
    y_plus_x: select_field(&lhs.y_plus_x, &rhs.y_plus_x, mask),
    y_minus_x: select_field(&lhs.y_minus_x, &rhs.y_minus_x, mask),
    t2d: select_field(&lhs.t2d, &rhs.t2d, mask),
  }
}

#[inline(always)]
#[must_use]
fn select_signed_cached(table: &[CachedPoint; 8], digit: i8) -> CachedPoint {
  let abs = ct::opaque(ct_abs_i8(digit));
  let mut selected = CachedPoint::IDENTITY;
  for (expected, candidate) in (1u8..=8).zip(table) {
    let candidate = CachedPoint {
      y_plus_x: volatile_copy_field(&candidate.y_plus_x),
      y_minus_x: volatile_copy_field(&candidate.y_minus_x),
      t2d: volatile_copy_field(&candidate.t2d),
    };
    let mask = ct::opaque(ct_eq_mask_u8(abs, expected));
    selected = select_cached(&selected, &candidate, mask);
  }

  let neg = selected.neg();
  select_cached(&selected, &neg, ct::opaque(ct_negative_mask_i8(digit)))
}

/// Add a signed digit from a projective cached table (runtime table).
#[cfg(feature = "ed25519")]
#[inline]
#[must_use]
fn add_signed_projective_cached(acc: ExtendedPoint, table: &[ProjectiveCachedPoint; 8], digit: i8) -> ExtendedPoint {
  let index = usize::from(digit.unsigned_abs()).wrapping_sub(1);
  let Some(point) = table.get(index).copied() else {
    return acc;
  };

  if digit > 0 {
    acc.add_projective_cached(&point)
  } else {
    acc.add_projective_cached(&point.neg())
  }
}

/// Build a projective cached table of `[1P, 2P, ..., 8P]` without any
/// field inversion. Each entry stores `(Y+X, Y-X, Z, 2dT)` in extended
/// projective coordinates.
#[cfg(feature = "ed25519")]
#[must_use]
fn projective_cached_multiples(point: &ExtendedPoint) -> [ProjectiveCachedPoint; 8] {
  let mut out = [ProjectiveCachedPoint::IDENTITY; 8];
  let mut acc = *point;
  out[0] = ProjectiveCachedPoint::from_extended(&acc);

  for entry in out.iter_mut().skip(1) {
    acc = acc.add(point);
    *entry = ProjectiveCachedPoint::from_extended(&acc);
  }

  out
}

/// Build odd multiples `[1P, 3P, 5P, ..., (2n-1)P]` in projective cached format.
#[cfg(feature = "ed25519")]
#[must_use]
fn odd_projective_cached_multiples<const N: usize>(point: &ExtendedPoint) -> [ProjectiveCachedPoint; N] {
  let p2 = point.double();
  let mut out = [ProjectiveCachedPoint::IDENTITY; N];
  let mut acc = *point;
  out[0] = ProjectiveCachedPoint::from_extended(&acc);

  for dst in out.iter_mut().skip(1) {
    acc = acc.add(&p2);
    *dst = ProjectiveCachedPoint::from_extended(&acc);
  }

  out
}

/// Add a signed wNAF digit from an odd-multiples projective cached table.
#[cfg(feature = "ed25519")]
#[inline]
#[must_use]
fn add_wnaf_digit_projective(acc: ExtendedPoint, table: &[ProjectiveCachedPoint], digit: i8) -> ExtendedPoint {
  let index = usize::from((digit.unsigned_abs().wrapping_sub(1)) / 2);
  let Some(point) = table.get(index).copied() else {
    return acc;
  };

  if digit > 0 {
    acc.add_projective_cached(&point)
  } else {
    acc.add_projective_cached(&point.neg())
  }
}

/// Add a signed wNAF digit from an affine cached table.
#[cfg(feature = "ed25519")]
#[inline]
#[must_use]
fn add_wnaf_digit_cached(acc: ExtendedPoint, table: &[CachedPoint], digit: i8) -> ExtendedPoint {
  let index = usize::from((digit.unsigned_abs().wrapping_sub(1)) / 2);
  let Some(point) = table.get(index).copied() else {
    return acc;
  };

  if digit > 0 {
    acc.add_cached(&point)
  } else {
    acc.add_cached(&point.neg())
  }
}

/// wNAF-based portable Straus: `[s]B + [h]A`.
///
/// Uses wNAF(5) for both scalars (8-entry odd-multiples tables).
#[cfg(feature = "ed25519")]
#[must_use]
pub(crate) fn straus_wnaf_basepoint_vartime(s: &[u8; 32], h: &[u8; 32], a: &ExtendedPoint) -> ExtendedPoint {
  let s_naf = scalar::non_adjacent_form(s, 5);
  let h_naf = scalar::non_adjacent_form(h, 5);

  let a_table: [ProjectiveCachedPoint; 8] = odd_projective_cached_multiples(a);

  let top = s_naf
    .iter()
    .enumerate()
    .rev()
    .find(|&(_, &d)| d != 0)
    .map_or(0, |(i, _)| i)
    .max(
      h_naf
        .iter()
        .enumerate()
        .rev()
        .find(|&(_, &d)| d != 0)
        .map_or(0, |(i, _)| i),
    );

  let mut acc = ExtendedPoint::identity();

  for i in (0..=top).rev() {
    acc = acc.double();
    if s_naf[i] != 0 {
      acc = add_wnaf_digit_cached(acc, &BASEPOINT_WNAF5_TABLE, s_naf[i]);
    }
    if h_naf[i] != 0 {
      acc = add_wnaf_digit_projective(acc, &a_table, h_naf[i]);
    }
  }

  acc
}

impl Default for ExtendedPoint {
  fn default() -> Self {
    Self::identity()
  }
}

impl fmt::Debug for ExtendedPoint {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("ExtendedPoint").finish_non_exhaustive()
  }
}

#[cfg(all(test, feature = "ed25519"))]
pub(crate) mod tests {
  use super::{ExtendedPoint, FieldElement};

  /// Independent subgroup check for the public encoding tests.
  pub(crate) fn is_small_order(point: &ExtendedPoint) -> bool {
    point
      .double()
      .double()
      .double()
      .equals_projective(&ExtendedPoint::identity())
  }

  fn basepoint() -> ExtendedPoint {
    ExtendedPoint::basepoint()
  }

  fn decode_hex_32(hex: &str) -> Result<[u8; 32], crate::hex::InvalidHexError> {
    let mut out = [0u8; 32];
    crate::hex::from_hex(hex, &mut out)?;
    Ok(out)
  }

  #[test]
  fn identity_has_expected_affine_coordinates() {
    let affine = ExtendedPoint::identity().to_affine();

    assert_eq!(affine, Some((FieldElement::ZERO, FieldElement::ONE)));
  }

  #[test]
  fn affine_constructor_sets_t_to_xy() {
    let point = basepoint();
    let (x, y, z, t) = point.components();

    assert_eq!(*z, FieldElement::ONE);
    assert_eq!(*t, x.mul(y));
  }

  #[test]
  fn identity_is_neutral_for_addition() {
    let point = basepoint();
    let identity = ExtendedPoint::identity();

    assert_eq!(point.add(&identity).to_affine(), point.to_affine());
    assert_eq!(identity.add(&point).to_affine(), point.to_affine());
  }

  #[test]
  fn doubling_matches_add_self() {
    let point = basepoint();

    assert_eq!(point.double().to_affine(), point.add(&point).to_affine());
  }

  #[test]
  fn basepoint_roundtrips_compressed_encoding() {
    let expected = decode_hex_32("5866666666666666666666666666666666666666666666666666666666666666").ok();
    let encoded = basepoint().to_bytes();

    assert_eq!(encoded, expected);
    assert_eq!(
      encoded
        .and_then(|bytes| ExtendedPoint::from_bytes(&bytes))
        .and_then(|point| point.to_bytes()),
      expected
    );
  }

  #[test]
  fn compressed_identity_with_sign_bit_set_is_rejected() {
    let mut bytes = [0u8; 32];
    bytes[0] = 1;
    bytes[31] = 0x80;

    assert_eq!(ExtendedPoint::from_bytes(&bytes), None);
  }

  #[test]
  fn scalar_mul_basepoint_zero_is_identity() {
    let point = ExtendedPoint::scalar_mul_basepoint(&[0u8; 32]);

    assert_eq!(point.to_affine(), Some((FieldElement::ZERO, FieldElement::ONE)));
  }

  #[test]
  fn scalar_mul_basepoint_one_is_basepoint() {
    let mut scalar = [0u8; 32];
    scalar[0] = 1;

    assert_eq!(
      ExtendedPoint::scalar_mul_basepoint(&scalar).to_bytes(),
      basepoint().to_bytes()
    );
  }

  #[test]
  fn straus_wnaf_basepoint_matches_fixed_base_when_variable_scalar_is_zero() {
    let mut s = [0u8; 32];
    s[0] = 7;
    let h = [0u8; 32];
    let result = super::straus_wnaf_basepoint_vartime(&s, &h, &ExtendedPoint::identity());
    let expected = ExtendedPoint::scalar_mul_basepoint(&s);

    assert!(result.equals_projective(&expected));
  }

  #[test]
  fn basepoint_wnaf5_table_matches_odd_basepoint_multiples() {
    for (scalar, cached) in (1u8..).step_by(2).zip(&super::BASEPOINT_WNAF5_TABLE) {
      let mut scalar_bytes = [0u8; 32];
      scalar_bytes[0] = scalar;

      let point = ExtendedPoint::identity().add_cached(cached);
      let expected = ExtendedPoint::scalar_mul_basepoint(&scalar_bytes);

      assert!(
        point.equals_projective(&expected),
        "wNAF table entry for {}B should match scalar multiplication",
        scalar
      );
    }
  }

  #[cfg(feature = "ed25519")]
  #[test]
  fn rfc8032_public_key_derivation_matches_vector_1() {
    use crate::auth::ed25519::{Ed25519SecretKey, hash::ExpandedSecret};

    let secret_bytes = decode_hex_32("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60").ok();
    assert!(secret_bytes.is_some());
    let secret = Ed25519SecretKey::from_bytes(secret_bytes.unwrap_or_default());
    let expanded = ExpandedSecret::from_secret_key(&secret);
    let public = ExtendedPoint::scalar_mul_basepoint(expanded.scalar_bytes()).to_bytes();
    let expected = decode_hex_32("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a").ok();

    assert_eq!(public, expected);
  }
}

#[cfg(all(test, not(miri), feature = "portable-only", feature = "ed25519"))]
mod binsec {
  use super::*;
  use crate::binsec::*;
  use core::ptr;

  fn select_basepoint_cached_limb_digest(digit: i8) -> [u64; 15] {
    let selected = select_signed_cached(&BASEPOINT_RADIX16_TABLE[0], digit);
    let mut out = [0u64; 15];
    out[0..5].copy_from_slice(selected.y_plus_x.limbs());
    out[5..10].copy_from_slice(selected.y_minus_x.limbs());
    out[10..15].copy_from_slice(selected.t2d.limbs());
    out
  }

  #[unsafe(no_mangle)]
  #[inline(never)]
  pub(super) extern "C" fn ct_binsec_ed25519_select_basepoint_cached() -> ! {
    // SAFETY: This pointer references a fixed harness global with static storage.
    let digit = unsafe { ptr::read_volatile(ptr::addr_of!(CT_BINSEC_ED25519_DIGIT)) };
    let limbs = select_basepoint_cached_limb_digest(digit);

    let mut acc = 0u64;
    for limb in limbs {
      acc ^= limb;
    }
    let folded = acc | (acc >> 8) | (acc >> 16) | (acc >> 24) | (acc >> 32) | (acc >> 40) | (acc >> 48) | (acc >> 56);
    ct_binsec_done(folded.to_le_bytes()[0])
  }
}
