//! Linux and Apple AArch64 Ed25519 assembly backend.
//!
//! The embedded routines are adapted from the s2n-bignum AArch64 Ed25519
//! fixed-base multiplication and double-scalar multiplication backends. This module owns the ABI boundary; `ed25519.rs` owns
//! public-key/signature validation semantics.

use core::arch::naked_asm;

use super::{
  constants::{PUBLIC_KEY_LENGTH, SECRET_KEY_LENGTH},
  field::FieldElement,
  point::ExtendedPoint,
};

const AFFINE_POINT_LIMBS: usize = 8;
const FIELD_LIMBS: usize = 4;

/// # Safety
///
/// `out` must be valid for writes of 8 `u64` words, and `scalar` for reads of 4.
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_edwards25519_scalarmulbase_alt(out: *mut u64, scalar: *const u64) {
  #[cfg(target_os = "macos")]
  naked_asm!(
    include_str!("asm/rscrypto_ed25519_base_table.inc"),
    include_str!("asm/rscrypto_ed25519_scalarmulbase_aarch64_apple_darwin.s"),
    ".purgem rscrypto_ed25519_base_table_{me}",
    me = sym rscrypto_edwards25519_scalarmulbase_alt
  );
  #[cfg(target_os = "linux")]
  naked_asm!(
    include_str!("asm/rscrypto_ed25519_base_table.inc"),
    include_str!("asm/rscrypto_ed25519_scalarmulbase_aarch64_unknown_linux.s"),
    ".purgem rscrypto_ed25519_base_table_{me}",
    me = sym rscrypto_edwards25519_scalarmulbase_alt
  );
}

/// # Safety
///
/// `out` must be valid for writes of 8 `u64` words, and `point` for reads of 8.
/// `scalar` and `basepoint_scalar` must each be valid for reads of 4 `u64` words.
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_edwards25519_scalarmuldouble_alt(
  out: *mut u64,
  scalar: *const u64,
  point: *const u64,
  basepoint_scalar: *const u64,
) {
  #[cfg(target_os = "macos")]
  naked_asm!(
    include_str!("asm/rscrypto_ed25519_aarch64_apple_darwin.s"),
    me = sym rscrypto_edwards25519_scalarmuldouble_alt
  );
  #[cfg(target_os = "linux")]
  naked_asm!(
    include_str!("asm/rscrypto_ed25519_aarch64_unknown_linux.s"),
    me = sym rscrypto_edwards25519_scalarmuldouble_alt
  );
}

/// Compute `[s]B` and return the compressed Ed25519 point.
#[inline]
pub(super) fn basepoint_mul_encoded(s: &[u8; SECRET_KEY_LENGTH]) -> [u8; PUBLIC_KEY_LENGTH] {
  let s_words = words_from_le_bytes(s);
  let mut out = [0u64; AFFINE_POINT_LIMBS];

  // SAFETY: fixed-base scalar multiplication call because:
  // 1. This module is compiled only for supported AArch64 OS ABIs, matching the embedded assembly
  //    target.
  // 2. `out` has space for eight `u64` affine limbs.
  // 3. `s_words` has four little-endian `u64` scalar limbs, matching the s2n-bignum ABI.
  // 4. The scalar may contain secret nonce material. Generated-code timing assurance is
  //    configuration- and release-evidence-bound; see `ct.toml`.
  unsafe { rscrypto_edwards25519_scalarmulbase_alt(out.as_mut_ptr(), s_words.as_ptr()) };

  encode_affine_point(&out)
}

/// Compute `[s]B + [h]A` and return the compressed Ed25519 point.
///
/// The s2n-bignum ABI takes its scalars as four little-endian `u64` limbs and
/// its point as affine `(x, y)` field limbs. For strict Ed25519 verification,
/// callers pass `h = H(R,A,M) mod L` and the point `-A`. The public-key
/// constructors cache `Z = 1`, and negation keeps it. A projective point
/// returns `None` so the caller can use its portable fallback.
#[inline]
pub(super) fn double_scalar_basepoint_encoded(
  s: &[u8; SECRET_KEY_LENGTH],
  h: &[u8; SECRET_KEY_LENGTH],
  public_point: &ExtendedPoint,
) -> Option<[u8; PUBLIC_KEY_LENGTH]> {
  let (x, y, z, _) = public_point.components();
  if *z != FieldElement::ONE {
    return None;
  }

  let s_words = words_from_le_bytes(s);
  let h_words = words_from_le_bytes(h);
  let mut public_words = [0u64; AFFINE_POINT_LIMBS];
  public_words[..FIELD_LIMBS].copy_from_slice(&affine_words(x));
  public_words[FIELD_LIMBS..].copy_from_slice(&affine_words(y));

  let mut out = [0u64; AFFINE_POINT_LIMBS];
  // SAFETY: double-scalar multiplication call because:
  // 1. This module is compiled only for supported AArch64 OS ABIs, matching the embedded assembly
  //    target.
  // 2. `out` has space for eight `u64` affine limbs.
  // 3. `h_words`, `public_words`, and `s_words` are initialized, aligned, disjoint from `out`,
  //    and live for the call. They match the s2n-bignum ABI: scalar[4], point[8], basepoint_scalar[4].
  //    The `Z = 1` check makes X and Y affine; field encoding supplies canonical little-endian limbs.
  // 4. The assembly routine is variable-time; Ed25519 verification inputs are public.
  unsafe {
    rscrypto_edwards25519_scalarmuldouble_alt(
      out.as_mut_ptr(),
      h_words.as_ptr(),
      public_words.as_ptr(),
      s_words.as_ptr(),
    )
  };

  Some(encode_affine_point(&out))
}

/// Encode a generated public point and retain the affine coordinates computed for that encoding.
#[inline]
pub(super) fn encode_public_point(point: ExtendedPoint) -> ([u8; PUBLIC_KEY_LENGTH], ExtendedPoint) {
  let Some((x, y)) = point.to_affine() else {
    return ([0u8; PUBLIC_KEY_LENGTH], point);
  };
  let mut bytes = y.to_bytes();
  bytes[PUBLIC_KEY_LENGTH - 1] |= u8::from(x.is_negative()) << 7;
  (bytes, ExtendedPoint::from_affine(x, y))
}

/// Pack a public radix-51 coordinate into the four limbs expected by the assembly.
#[inline]
fn affine_words(value: &FieldElement) -> [u64; FIELD_LIMBS] {
  let [a, b, c, d, e] = *value.normalize().limbs();
  [
    a | (b << 51),
    (b >> 13) | (c << 38),
    (c >> 26) | (d << 25),
    (d >> 39) | (e << 12),
  ]
}

#[inline]
fn words_from_le_bytes(bytes: &[u8; SECRET_KEY_LENGTH]) -> [u64; FIELD_LIMBS] {
  let mut words = [0u64; FIELD_LIMBS];
  for (word, chunk) in words.iter_mut().zip(bytes.as_chunks::<8>().0) {
    let mut limb = [0u8; 8];
    limb.copy_from_slice(chunk);
    *word = u64::from_le_bytes(limb);
  }
  words
}

#[inline]
fn encode_affine_point(point: &[u64; AFFINE_POINT_LIMBS]) -> [u8; PUBLIC_KEY_LENGTH] {
  let mut encoded = [0u8; PUBLIC_KEY_LENGTH];

  for (dst, word) in encoded
    .as_chunks_mut::<8>()
    .0
    .iter_mut()
    .zip(point[FIELD_LIMBS..AFFINE_POINT_LIMBS].iter().copied())
  {
    dst.copy_from_slice(&word.to_le_bytes());
  }

  encoded[PUBLIC_KEY_LENGTH - 1] &= 0x7f;
  encoded[PUBLIC_KEY_LENGTH - 1] |= ((point[0] & 1) as u8) << 7;
  encoded
}
