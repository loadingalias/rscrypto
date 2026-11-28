//! Shared Curve25519 arithmetic over `2^255 - 19`.
//!
//! This is the portable 5×51 radix baseline shared by Ed25519 and X25519.
//!
//! # Arithmetic convention
//!
//! Field arithmetic is modular math (mod 2²⁵⁵ − 19). `wrapping_*` expresses
//! intentional modular arithmetic.
//! Intermediate u128 accumulators are sized so that overflow is provably
//! impossible — wrapping semantics are used for consistency, not because
//! wrap-around actually occurs.
//!
//! # Lazy reduction
//!
//! `add` is lazy: no carry propagation, limbs may exceed 51 bits.
//! `sub` uses a 16p bias and a single carry-propagation round.
//! `mul` and `square` take limbs below 2^54 and reduce their u128 columns
//! with one carry pass, as curve25519-dalek's `FieldElement51` does. Their
//! limbs are then below 2^51, except limb 1 below 2^51 + 2^13.

use core::fmt;

const FIELD_LIMBS: usize = 5;

const RADIX_BITS: u32 = 51;
const MASK51: u64 = (1u64 << RADIX_BITS) - 1;
const MODULUS_0: u64 = (1u64 << RADIX_BITS) - 19;
const MODULUS_N: u64 = MASK51;

/// Subtraction bias: 16p in radix-51. Large enough that `self + bias − rhs`
/// never underflows even when limbs are up to ~55 bits from lazy addition
/// chains.
const SUB_BIAS_0: u64 = ((1u64 << RADIX_BITS) - 19).wrapping_mul(16);
const SUB_BIAS_N: u64 = MASK51.wrapping_mul(16);
#[cfg(feature = "ed25519")]
const SQRT_M1: FieldElement = FieldElement::from_limbs([
  1_718_705_420_411_056,
  234_908_883_556_509,
  2_233_514_472_574_048,
  2_117_202_627_021_982,
  765_476_049_583_133,
]);

/// Internal field element representation for arithmetic mod `2^255 - 19`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct FieldElement([u64; FIELD_LIMBS]);

impl FieldElement {
  /// Additive identity.
  pub(crate) const ZERO: Self = Self([0, 0, 0, 0, 0]);

  /// Multiplicative identity.
  pub(crate) const ONE: Self = Self([1, 0, 0, 0, 0]);

  /// Construct a field element from raw radix-51 limbs.
  #[inline]
  #[must_use]
  pub(crate) const fn from_limbs(limbs: [u64; FIELD_LIMBS]) -> Self {
    Self(limbs)
  }

  /// Construct a small field element without reduction.
  #[inline]
  #[must_use]
  #[cfg(any(feature = "ed25519", all(target_arch = "x86_64", target_feature = "sse2")))]
  pub(crate) const fn from_small(value: u64) -> Self {
    Self([value, 0, 0, 0, 0])
  }

  /// Borrow the raw radix-51 limbs.
  #[inline]
  #[must_use]
  #[cfg(any(feature = "ed25519", feature = "x25519"))]
  pub(crate) const fn limbs(&self) -> &[u64; FIELD_LIMBS] {
    &self.0
  }

  /// Add two field elements (lazy — no carry propagation).
  #[inline]
  #[must_use]
  pub(crate) fn add(&self, rhs: &Self) -> Self {
    Self([
      self.0[0].wrapping_add(rhs.0[0]),
      self.0[1].wrapping_add(rhs.0[1]),
      self.0[2].wrapping_add(rhs.0[2]),
      self.0[3].wrapping_add(rhs.0[3]),
      self.0[4].wrapping_add(rhs.0[4]),
    ])
  }

  /// Subtract two field elements modulo `2^255 - 19`.
  ///
  /// Adds a 16p bias to guarantee non-negative intermediates, then
  /// propagates carries once to keep limbs bounded.
  #[inline]
  #[must_use]
  pub(crate) fn sub(&self, rhs: &Self) -> Self {
    Self(carry_propagate([
      self.0[0].wrapping_add(SUB_BIAS_0).wrapping_sub(rhs.0[0]),
      self.0[1].wrapping_add(SUB_BIAS_N).wrapping_sub(rhs.0[1]),
      self.0[2].wrapping_add(SUB_BIAS_N).wrapping_sub(rhs.0[2]),
      self.0[3].wrapping_add(SUB_BIAS_N).wrapping_sub(rhs.0[3]),
      self.0[4].wrapping_add(SUB_BIAS_N).wrapping_sub(rhs.0[4]),
    ]))
  }

  /// Multiply two field elements.
  ///
  /// Precomputes `g[i] * 19` at the u64 level so that the reduction trick
  /// `2^255 ≡ 19 (mod p)` uses a single u64×u64→u128 widening multiply
  /// instead of a u128×u128 triple multiply.
  #[inline]
  #[must_use]
  pub(crate) fn mul(&self, rhs: &Self) -> Self {
    let [f0, f1, f2, f3, f4] = self.0;
    let [g0, g1, g2, g3, g4] = rhs.0;

    let g1_19 = g1.wrapping_mul(19);
    let g2_19 = g2.wrapping_mul(19);
    let g3_19 = g3.wrapping_mul(19);
    let g4_19 = g4.wrapping_mul(19);

    let h0 = m(f0, g0)
      .wrapping_add(m(f1, g4_19))
      .wrapping_add(m(f2, g3_19))
      .wrapping_add(m(f3, g2_19))
      .wrapping_add(m(f4, g1_19));
    let h1 = m(f0, g1)
      .wrapping_add(m(f1, g0))
      .wrapping_add(m(f2, g4_19))
      .wrapping_add(m(f3, g3_19))
      .wrapping_add(m(f4, g2_19));
    let h2 = m(f0, g2)
      .wrapping_add(m(f1, g1))
      .wrapping_add(m(f2, g0))
      .wrapping_add(m(f3, g4_19))
      .wrapping_add(m(f4, g3_19));
    let h3 = m(f0, g3)
      .wrapping_add(m(f1, g2))
      .wrapping_add(m(f2, g1))
      .wrapping_add(m(f3, g0))
      .wrapping_add(m(f4, g4_19));
    let h4 = m(f0, g4)
      .wrapping_add(m(f1, g3))
      .wrapping_add(m(f2, g2))
      .wrapping_add(m(f3, g1))
      .wrapping_add(m(f4, g0));

    Self(reduce_wide([h0, h1, h2, h3, h4]))
  }

  /// Square a field element.
  ///
  /// Dedicated formula exploiting `f[i]*f[j] == f[j]*f[i]` symmetry:
  /// 15 wide multiplies instead of 25 in the general `mul` path.
  #[inline]
  #[must_use]
  pub(crate) fn square(&self) -> Self {
    let [f0, f1, f2, f3, f4] = self.0;

    let f0_2 = f0.wrapping_mul(2);
    let f1_2 = f1.wrapping_mul(2);
    let f1_38 = f1.wrapping_mul(38);
    let f2_38 = f2.wrapping_mul(38);
    let f3_38 = f3.wrapping_mul(38);
    let f3_19 = f3.wrapping_mul(19);
    let f4_19 = f4.wrapping_mul(19);

    let h0 = m(f0, f0).wrapping_add(m(f1_38, f4)).wrapping_add(m(f2_38, f3));
    let h1 = m(f0_2, f1).wrapping_add(m(f2_38, f4)).wrapping_add(m(f3_19, f3));
    let h2 = m(f0_2, f2).wrapping_add(m(f1, f1)).wrapping_add(m(f3_38, f4));
    let h3 = m(f0_2, f3).wrapping_add(m(f1_2, f2)).wrapping_add(m(f4_19, f4));
    let h4 = m(f0_2, f4).wrapping_add(m(f1_2, f3)).wrapping_add(m(f2, f2));

    Self(reduce_wide([h0, h1, h2, h3, h4]))
  }

  /// Negate the field element modulo `2^255 - 19`.
  #[inline]
  #[must_use]
  #[cfg(any(feature = "ed25519", feature = "x25519"))]
  pub(crate) fn neg(&self) -> Self {
    Self::ZERO.sub(self)
  }

  /// Multiplicative inverse using exponentiation by `p - 2`.
  #[must_use]
  pub(crate) fn invert(&self) -> Self {
    let (t19, t3) = self.pow22501();
    t19.pow2k(5).mul(&t3)
  }

  /// Canonically reduce the field element.
  #[inline]
  #[must_use]
  pub(crate) fn normalize(&self) -> Self {
    // Two carry rounds to fully reduce potentially wide limbs from lazy
    // add chains, then conditional subtraction of the modulus.
    let reduced = carry_propagate(carry_propagate(self.0));
    let candidate = subtract_modulus(reduced);
    let use_candidate = u64::MAX.wrapping_mul(u64::from(candidate.1));
    // SECURITY: LLVM otherwise lowers this secret reduction mask to branches
    // on RISC-V and IBM Z. Keep the mask opaque; target-specific binary CT
    // evidence is still required because `black_box` is not a CT guarantee.
    #[cfg(any(target_arch = "riscv32", target_arch = "riscv64", target_arch = "s390x"))]
    let use_candidate = core::hint::black_box(use_candidate);
    let keep_reduced = !use_candidate;
    let [r0, r1, r2, r3, r4] = reduced;
    let [c0, c1, c2, c3, c4] = candidate.0;

    Self([
      (c0 & use_candidate) | (r0 & keep_reduced),
      (c1 & use_candidate) | (r1 & keep_reduced),
      (c2 & use_candidate) | (r2 & keep_reduced),
      (c3 & use_candidate) | (r3 & keep_reduced),
      (c4 & use_candidate) | (r4 & keep_reduced),
    ])
  }

  /// Decode a canonical 32-byte field element.
  #[must_use]
  #[cfg(feature = "ed25519")]
  pub(crate) fn from_bytes(bytes: &[u8; 32]) -> Option<Self> {
    // Bit 255 and values at least 2^255 - 19 are invalid in a public Edwards coordinate.
    let [w0, w1, w2, w3] = words(bytes);
    if w3 >> 63 != 0 || (w3 == u64::MAX >> 1 && w1 & w2 == u64::MAX && w0 >= u64::MAX - 18) {
      return None;
    }
    Some(Self::from_low_255_bits(bytes))
  }

  /// The low 255 bits of `bytes`, little-endian, as limbs below 2^51. The value
  /// can be at least `p`; RFC 7748 decodes an X25519 u-coordinate this way.
  #[must_use]
  pub(crate) fn from_low_255_bits(bytes: &[u8; 32]) -> Self {
    let [w0, w1, w2, w3] = words(bytes);
    Self([
      w0 & MASK51,
      ((w0 >> 51) | (w1 << 13)) & MASK51,
      ((w1 >> 38) | (w2 << 26)) & MASK51,
      ((w2 >> 25) | (w3 << 39)) & MASK51,
      (w3 >> 12) & MASK51,
    ])
  }

  /// Encode the field element canonically.
  #[must_use]
  pub(crate) fn to_bytes(self) -> [u8; 32] {
    let [l0, l1, l2, l3, l4] = self.normalize().0;
    let words = [
      l0 | (l1 << 51),
      (l1 >> 13) | (l2 << 38),
      (l2 >> 26) | (l3 << 25),
      (l3 >> 39) | (l4 << 12),
    ];
    let mut out = [0u8; 32];
    for (bytes, word) in out.as_chunks_mut::<8>().0.iter_mut().zip(words) {
      *bytes = word.to_le_bytes();
    }
    out
  }

  /// Return `true` when the canonical field element is zero.
  #[must_use]
  #[cfg(any(feature = "ed25519", feature = "x25519"))]
  pub(crate) fn is_zero(&self) -> bool {
    // SECURITY: Inspect all limbs; `Iterator::all` can return after the first
    // nonzero secret limb even when the complete field element is nonzero.
    self.normalize().0.into_iter().fold(0u64, |acc, limb| acc | limb) == 0
  }

  /// Return the low-bit sign of the canonical encoding.
  #[must_use]
  #[cfg(feature = "ed25519")]
  pub(crate) fn is_negative(&self) -> bool {
    ((*self).to_bytes()[0] & 1) == 1
  }

  /// Square root in `GF(2^255 - 19)` when one exists.
  #[must_use]
  #[cfg(feature = "ed25519")]
  pub(crate) fn sqrt(&self) -> Option<Self> {
    let normalized = self.normalize();
    self
      .sqrt_ratio(&Self::ONE, false)
      .filter(|candidate| candidate.square().normalize() == normalized)
  }

  #[must_use]
  fn pow2k(&self, mut k: u32) -> Self {
    debug_assert!(k > 0);

    let mut acc = *self;
    while k > 0 {
      acc = acc.square();
      k = k.wrapping_sub(1);
    }
    acc
  }

  #[must_use]
  fn pow22501(&self) -> (Self, Self) {
    let t0 = self.square();
    let t1 = t0.square().square();
    let t2 = self.mul(&t1);
    let t3 = t0.mul(&t2);
    let t4 = t3.square();
    let t5 = t2.mul(&t4);
    let t6 = t5.pow2k(5);
    let t7 = t6.mul(&t5);
    let t8 = t7.pow2k(10);
    let t9 = t8.mul(&t7);
    let t10 = t9.pow2k(20);
    let t11 = t10.mul(&t9);
    let t12 = t11.pow2k(10);
    let t13 = t12.mul(&t7);
    let t14 = t13.pow2k(50);
    let t15 = t14.mul(&t13);
    let t16 = t15.pow2k(100);
    let t17 = t16.mul(&t15);
    let t18 = t17.pow2k(50);
    let t19 = t18.mul(&t13);

    (t19, t3)
  }

  #[must_use]
  #[cfg(feature = "ed25519")]
  fn pow_p58(&self) -> Self {
    let (t19, _) = self.pow22501();
    self.mul(&t19.pow2k(2))
  }

  #[must_use]
  #[cfg(feature = "ed25519")]
  pub(crate) fn sqrt_ratio(&self, denominator: &Self, negative: bool) -> Option<Self> {
    let numerator = self.normalize();
    let denominator = denominator.normalize();
    let v3 = denominator.square().mul(&denominator);
    let v7 = v3.square().mul(&denominator);
    let r = numerator.mul(&v3).mul(&numerator.mul(&v7).pow_p58());
    let check = denominator.mul(&r.square()).normalize();

    let root = if check == numerator {
      r
    } else if check == numerator.neg().normalize() {
      r.mul(&SQRT_M1)
    } else {
      return None;
    };
    let root = root.normalize();
    if negative && root == Self::ZERO {
      return None;
    }
    Some(if (root.0[0] & 1 != 0) == negative {
      root
    } else {
      root.neg().normalize()
    })
  }
}

/// The operations of the portable X25519 ladder.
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
        any(target_os = "linux", target_os = "windows"),
        not(feature = "portable-only")
      )
    ))
  )
))]
impl FieldElement {
  /// Multiply by a constant below 2^17, such as the ladder constant 121665,
  /// with one product per limb.
  #[inline]
  #[must_use]
  pub(crate) fn mul_small(&self, k: u32) -> Self {
    let k = u64::from(k);
    Self(reduce_wide(self.0.map(|limb| m(limb, k))))
  }

  /// Subtract `rhs` without a carry pass, where both operands have limbs below
  /// 2^52, as the outputs of `mul`, `square`, and `mul_small` do. The 2p bias
  /// keeps each limb non-negative, and the result below 2^53 stays within the
  /// input bound of `mul` and `square`.
  #[inline]
  #[must_use]
  pub(crate) fn sub_reduced(&self, rhs: &Self) -> Self {
    const TWO_P: [u64; FIELD_LIMBS] = [
      MODULUS_0 << 1,
      MODULUS_N << 1,
      MODULUS_N << 1,
      MODULUS_N << 1,
      MODULUS_N << 1,
    ];
    Self(core::array::from_fn(|index| {
      self.0[index].wrapping_add(TWO_P[index]).wrapping_sub(rhs.0[index])
    }))
  }

  /// Branchless conditional swap at the Rust source level.
  #[inline]
  pub(crate) fn conditional_swap(lhs: &mut Self, rhs: &mut Self, swap: u8) {
    crate::backend::curve25519_swap::conditional_swap(&mut lhs.0, &mut rhs.0, swap);
  }
}

impl Default for FieldElement {
  #[inline]
  fn default() -> Self {
    Self::ZERO
  }
}

impl fmt::Debug for FieldElement {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_tuple("FieldElement").field(&self.normalize().0).finish()
  }
}

/// Widening multiply: u64 × u64 → u128.
#[inline(always)]
#[must_use]
fn m(a: u64, b: u64) -> u128 {
  (a as u128).wrapping_mul(b as u128)
}

/// The four little-endian words of a field encoding.
#[inline]
fn words(bytes: &[u8; 32]) -> [u64; 4] {
  let (words, _) = bytes.as_chunks::<8>();
  core::array::from_fn(|index| u64::from_le_bytes(words[index]))
}

/// Low 64 bits of a column; each caller's bound makes the value fit.
#[inline(always)]
fn low_u64(value: u128) -> u64 {
  let [b0, b1, b2, b3, b4, b5, b6, b7, ..] = value.to_le_bytes();
  u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7])
}

/// One carry pass over the u128 columns of `mul`, `square`, or `mul_small`.
///
/// For input limbs below 2^54, each column is below 2^115, and the top column,
/// which has no 19-fold terms, is below 2^111 with its carry. Its carry is then
/// below 2^60, so 19 times it fits beside limb 0 (curve25519-dalek's
/// `FieldElement51` bound). The result has limbs below 2^51, except limb 1
/// below 2^51 + 2^13.
#[inline(always)]
#[must_use]
fn reduce_wide(wide: [u128; FIELD_LIMBS]) -> [u64; FIELD_LIMBS] {
  let [h0, h1, h2, h3, h4] = wide;
  let h1 = h1.wrapping_add(h0 >> RADIX_BITS);
  let h2 = h2.wrapping_add(h1 >> RADIX_BITS);
  let h3 = h3.wrapping_add(h2 >> RADIX_BITS);
  let h4 = h4.wrapping_add(h3 >> RADIX_BITS);
  let l0 = (low_u64(h0) & MASK51).wrapping_add(low_u64(h4 >> RADIX_BITS).wrapping_mul(19));
  let l1 = (low_u64(h1) & MASK51).wrapping_add(l0 >> RADIX_BITS);
  [
    l0 & MASK51,
    l1,
    low_u64(h2) & MASK51,
    low_u64(h3) & MASK51,
    low_u64(h4) & MASK51,
  ]
}

/// Single-round carry propagation on u64 limbs (sub output, normalize).
#[inline]
#[must_use]
fn carry_propagate(limbs: [u64; FIELD_LIMBS]) -> [u64; FIELD_LIMBS] {
  let [mut l0, mut l1, mut l2, mut l3, mut l4] = limbs;

  l1 = l1.wrapping_add(l0 >> RADIX_BITS);
  l0 &= MASK51;
  l2 = l2.wrapping_add(l1 >> RADIX_BITS);
  l1 &= MASK51;
  l3 = l3.wrapping_add(l2 >> RADIX_BITS);
  l2 &= MASK51;
  l4 = l4.wrapping_add(l3 >> RADIX_BITS);
  l3 &= MASK51;
  l0 = l0.wrapping_add((l4 >> RADIX_BITS).wrapping_mul(19));
  l4 &= MASK51;

  [l0, l1, l2, l3, l4]
}

#[inline]
#[must_use]
fn subtract_modulus(limbs: [u64; FIELD_LIMBS]) -> ([u64; FIELD_LIMBS], bool) {
  let [f0, f1, f2, f3, f4] = limbs;
  let (s0, borrow0) = sub_limb(f0, MODULUS_0, false);
  let (s1, borrow1) = sub_limb(f1, MODULUS_N, borrow0);
  let (s2, borrow2) = sub_limb(f2, MODULUS_N, borrow1);
  let (s3, borrow3) = sub_limb(f3, MODULUS_N, borrow2);
  let (s4, borrow4) = sub_limb(f4, MODULUS_N, borrow3);

  ([s0, s1, s2, s3, s4], !borrow4)
}

#[inline]
#[must_use]
fn sub_limb(lhs: u64, rhs: u64, borrow: bool) -> (u64, bool) {
  let diff = lhs.wrapping_sub(rhs).wrapping_sub(u64::from(borrow));
  let borrow_out = (diff >> 63) != 0;
  let correction = (1u64 << RADIX_BITS) & 0u64.wrapping_sub(u64::from(borrow_out));
  (diff.wrapping_add(correction), borrow_out)
}

/// Clamp a Curve25519 secret scalar per RFC 7748 / RFC 8032.
#[inline]
pub(crate) fn clamp_secret_scalar(bytes: &mut [u8; 32]) {
  if let Some((first, tail)) = bytes.split_first_mut() {
    *first &= 248;
    if let Some(last) = tail.last_mut() {
      *last &= 63;
      *last |= 64;
    }
  }
}

#[cfg(test)]
mod tests {
  use super::{FieldElement, MASK51, clamp_secret_scalar};

  fn from_u128(mut value: u128) -> FieldElement {
    let mut limbs = [0u64; 5];
    for limb in &mut limbs {
      *limb = u64::try_from(value & u128::from(MASK51)).expect("masked test limb fits u64");
      value >>= 51;
    }
    FieldElement::from_limbs(limbs)
  }

  fn bytes_from_u128(value: u128) -> [u8; 32] {
    let mut out = [0u8; 32];
    let raw = value.to_le_bytes();
    out[..raw.len()].copy_from_slice(&raw);
    out
  }

  #[test]
  fn add_carries_across_radix51_boundary() {
    let lhs = FieldElement::from_limbs([MASK51, 0, 0, 0, 0]);
    let rhs = FieldElement::ONE;

    assert_eq!(lhs.add(&rhs).normalize().to_bytes(), bytes_from_u128(1u128 << 51));
  }

  #[test]
  fn modulus_minus_one_wraps_with_one() {
    let modulus_minus_one = FieldElement::from_limbs([MASK51 - 19, MASK51, MASK51, MASK51, MASK51]);

    assert_eq!(
      modulus_minus_one.add(&FieldElement::ONE).to_bytes(),
      FieldElement::ZERO.to_bytes()
    );
  }

  #[test]
  fn multiply_and_square_match_for_small_values() {
    let value = from_u128(9_876_543_210);

    assert_eq!(value.square(), value.mul(&value));
  }

  #[test]
  fn small_arithmetic_matches_u128_reference() {
    let lhs = from_u128(1_234_567_890_123);
    let rhs = from_u128(9_876_543_210);

    assert_eq!(lhs.add(&rhs).to_bytes(), bytes_from_u128(1_244_444_433_333));
    assert_eq!(lhs.sub(&rhs).to_bytes(), bytes_from_u128(1_224_691_346_913));
    assert_eq!(
      lhs.mul(&rhs).to_bytes(),
      bytes_from_u128(12_193_263_112_478_341_714_830)
    );
  }

  #[test]
  #[cfg(feature = "ed25519")]
  fn canonical_roundtrip_preserves_small_values() {
    let element = from_u128(0x0102_0304_0506_0708_1112_1314_1516_1718);
    let bytes = element.to_bytes();

    assert_eq!(FieldElement::from_bytes(&bytes), Some(element.normalize()));
  }

  #[test]
  #[cfg(feature = "ed25519")]
  fn from_bytes_rejects_non_canonical_inputs() {
    let modulus = [
      0xED, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
      0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F,
    ];
    let top_bit_set = [
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x80,
    ];

    let mut boundary = modulus;
    boundary[0] = 0xec;
    assert_eq!(
      FieldElement::from_bytes(&boundary),
      Some(FieldElement::ONE.neg().normalize())
    );
    for low in 0xed..=0xff {
      boundary[0] = low;
      assert_eq!(FieldElement::from_bytes(&boundary), None);
    }
    assert_eq!(FieldElement::from_bytes(&top_bit_set), None);
  }

  #[test]
  fn inversion_roundtrips_small_nonzero_values() {
    let value = from_u128(123_456_789);
    let identity = value.mul(&value.invert()).normalize();

    assert_eq!(identity, FieldElement::ONE);
  }

  #[test]
  #[cfg(feature = "ed25519")]
  fn negation_cancels_addition() {
    let value = from_u128(42_424_242);

    assert!(value.add(&value.neg()).is_zero());
  }

  #[test]
  #[cfg(feature = "ed25519")]
  fn sqrt_recovers_square() {
    let value = from_u128(7_654_321);
    let square = value.square();
    let root = square.sqrt();

    assert_eq!(
      root.map(|candidate| candidate.square().normalize()),
      Some(square.normalize())
    );
  }

  #[test]
  fn clamp_secret_scalar_matches_curve25519_bit_rules() {
    let mut bytes = [0xFFu8; 32];
    clamp_secret_scalar(&mut bytes);

    assert_eq!(bytes[0], 0xF8);
    assert_eq!(bytes[31], 0x7F);
  }
}
