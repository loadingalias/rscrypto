//! Portable X25519: the RFC 7748 Montgomery ladder over the shared 5×51 field.
//!
//! This is the authority for the assembly backends and the backend on every
//! other target. Each ladder step costs five multiplications, four squarings,
//! and one multiplication by 121665. Its subtractions carry no limbs: every
//! operand is the output of a multiplication, so the 2p bias keeps the result
//! within the input bound of the next multiplication.

use super::POINT_LENGTH;
use crate::{
  auth::curve25519_edwards,
  backend::curve25519::{FieldElement, clamp_secret_scalar},
  secret::ZeroizingBytes,
};

/// `(A - 2) / 4` for Curve25519, `A = 486662`.
const A24: u32 = 121_665;

/// X25519 of `scalar` and the u-coordinate `point`, as RFC 7748 section 5 encodes them.
#[must_use]
pub(super) fn x25519(scalar: &[u8; POINT_LENGTH], point: &[u8; POINT_LENGTH]) -> [u8; POINT_LENGTH] {
  let scalar = clamped(scalar);
  montgomery_ladder(scalar.as_array(), &FieldElement::from_low_255_bits(point)).to_bytes()
}

/// X25519 of `scalar` and the base point `u = 9`, through the Edwards fixed-base tables.
#[must_use]
pub(super) fn x25519_base(scalar: &[u8; POINT_LENGTH]) -> [u8; POINT_LENGTH] {
  let scalar = clamped(scalar);
  curve25519_edwards::basepoint_mul_dispatch(scalar.as_array())
    .to_montgomery_u()
    .to_bytes()
}

/// The clamped scalar in an owner that clears on drop.
fn clamped(scalar: &[u8; POINT_LENGTH]) -> ZeroizingBytes<POINT_LENGTH> {
  let mut clamped = ZeroizingBytes::zeroed();
  *clamped.as_mut_array() = *scalar;
  clamp_secret_scalar(clamped.as_mut_array());
  clamped
}

#[must_use]
fn montgomery_ladder(scalar: &[u8; POINT_LENGTH], x1: &FieldElement) -> FieldElement {
  let mut x2 = FieldElement::ONE;
  let mut z2 = FieldElement::ZERO;
  let mut x3 = *x1;
  let mut z3 = FieldElement::ONE;
  let mut swap = 0u8;

  for bit in (0..255usize).rev() {
    let bit_value = (scalar[bit >> 3] >> (bit & 7)) & 1;
    swap ^= bit_value;
    FieldElement::conditional_swap(&mut x2, &mut x3, swap);
    FieldElement::conditional_swap(&mut z2, &mut z3, swap);
    swap = bit_value;

    let a = x2.add(&z2);
    let aa = a.square();
    let b = x2.sub_reduced(&z2);
    let bb = b.square();
    let e = aa.sub_reduced(&bb);
    let c = x3.add(&z3);
    let d = x3.sub_reduced(&z3);
    let da = d.mul(&a);
    let cb = c.mul(&b);

    x3 = da.add(&cb).square();
    z3 = x1.mul(&da.sub_reduced(&cb).square());
    x2 = aa.mul(&bb);
    z2 = e.mul(&aa.add(&e.mul_small(A24)));
  }

  FieldElement::conditional_swap(&mut x2, &mut x3, swap);
  FieldElement::conditional_swap(&mut z2, &mut z3, swap);

  x2.mul(&z2.invert())
}
