//! AArch64 assembly backends for ECDSA curve operations.
//!
//! The embedded routines are adapted from s2n-bignum AArch64 P-256/P-384
//! Montgomery-Jacobian scalar multiplication backends. This module owns the
//! ABI boundary; `ecdsa.rs` owns scalar validation, blinding, affine
//! conversion, and public API semantics.

use core::arch::naked_asm;

use super::ZeroizingWords;

/// # Safety
///
/// `out` must be valid for writes of 4 `u64` words.
/// `input` must be valid for reads of `len` `u64` words.
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_bignum_mod_n256(out: *mut u64, len: u64, input: *const u64) {
  #[cfg(target_os = "macos")]
  naked_asm!(include_str!("asm/rscrypto_bignum_mod_n256_aarch64_apple_darwin.s"), me = sym rscrypto_bignum_mod_n256);
  #[cfg(target_os = "linux")]
  naked_asm!(include_str!("asm/rscrypto_bignum_mod_n256_aarch64_unknown_linux.s"), me = sym rscrypto_bignum_mod_n256);
}

/// # Safety
///
/// `out` must be valid for writes of 6 `u64` words.
/// `input` must be valid for reads of `len` `u64` words.
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_bignum_mod_n384(out: *mut u64, len: u64, input: *const u64) {
  #[cfg(target_os = "macos")]
  naked_asm!(include_str!("asm/rscrypto_bignum_mod_n384_aarch64_apple_darwin.s"), me = sym rscrypto_bignum_mod_n384);
  #[cfg(target_os = "linux")]
  naked_asm!(include_str!("asm/rscrypto_bignum_mod_n384_aarch64_unknown_linux.s"), me = sym rscrypto_bignum_mod_n384);
}

/// # Safety
///
/// `out`, `lhs`, and `rhs` must each be valid for 6 `u64` words.
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_bignum_montmul_p384(out: *mut u64, lhs: *const u64, rhs: *const u64) {
  #[cfg(target_os = "macos")]
  naked_asm!(
    include_str!("asm/rscrypto_bignum_montmul_p384_aarch64_apple_darwin.s"),
    options(raw)
  );
  #[cfg(target_os = "linux")]
  naked_asm!(
    include_str!("asm/rscrypto_bignum_montmul_p384_aarch64_unknown_linux.s"),
    options(raw)
  );
}

/// # Safety
///
/// `out` and `value` must each be valid for 6 `u64` words.
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_bignum_montsqr_p384(out: *mut u64, value: *const u64) {
  #[cfg(target_os = "macos")]
  naked_asm!(
    include_str!("asm/rscrypto_bignum_montsqr_p384_aarch64_apple_darwin.s"),
    options(raw)
  );
  #[cfg(target_os = "linux")]
  naked_asm!(
    include_str!("asm/rscrypto_bignum_montsqr_p384_aarch64_unknown_linux.s"),
    options(raw)
  );
}

/// # Safety
///
/// `out` and `value` must each be valid for 6 `u64` words.
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_bignum_montinv_p384(out: *mut u64, value: *const u64) {
  #[cfg(target_os = "macos")]
  naked_asm!(
    include_str!("asm/rscrypto_bignum_montinv_p384_aarch64_apple_darwin.s"),
    me = sym rscrypto_bignum_montinv_p384
  );
  #[cfg(target_os = "linux")]
  naked_asm!(
    include_str!("asm/rscrypto_bignum_montinv_p384_aarch64_unknown_linux.s"),
    me = sym rscrypto_bignum_montinv_p384
  );
}

/// # Safety
///
/// `out`, `value`, and `modulus` must each be valid for `k` `u64` words.
/// `tmp` must be valid for writes of `3 * k` `u64` words.
/// `modulus` must be odd.
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_bignum_modinv(
  k: u64,
  out: *mut u64,
  value: *const u64,
  modulus: *const u64,
  tmp: *mut u64,
) {
  #[cfg(target_os = "macos")]
  naked_asm!(include_str!("asm/rscrypto_bignum_modinv_aarch64_apple_darwin.s"), me = sym rscrypto_bignum_modinv);
  #[cfg(target_os = "linux")]
  naked_asm!(include_str!("asm/rscrypto_bignum_modinv_aarch64_unknown_linux.s"), me = sym rscrypto_bignum_modinv);
}

/// # Safety
///
/// `out` and `point` must each be valid for 18 `u64` words (Jacobian coordinates).
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_p384_montjdouble_alt(out: *mut u64, point: *const u64) {
  #[cfg(target_os = "macos")]
  naked_asm!(
    include_str!("asm/rscrypto_p384_montjdouble_alt_aarch64_apple_darwin.s"),
    options(raw)
  );
  #[cfg(target_os = "linux")]
  naked_asm!(
    include_str!("asm/rscrypto_p384_montjdouble_alt_aarch64_unknown_linux.s"),
    options(raw)
  );
}

/// # Safety
///
/// `out` and `lhs` must each be valid for 18 `u64` words (Jacobian coordinates).
/// `rhs` must be valid for reads of 12 `u64` words (affine coordinates).
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_p384_montjmixadd_alt(out: *mut u64, lhs: *const u64, rhs: *const u64) {
  #[cfg(target_os = "macos")]
  naked_asm!(
    include_str!("asm/rscrypto_p384_montjmixadd_alt_aarch64_apple_darwin.s"),
    options(raw)
  );
  #[cfg(target_os = "linux")]
  naked_asm!(
    include_str!("asm/rscrypto_p384_montjmixadd_alt_aarch64_unknown_linux.s"),
    options(raw)
  );
}

/// Reduces a 64-byte big-endian value modulo the P-256 group order.
///
/// Always returns `Some`: every supported AArch64 CPU runs the routine. The `Option` matches the
/// x86-64 backend, which needs BMI2.
#[inline]
pub(super) fn p256_reduce_order_64(bytes: &[u8; 64]) -> Option<[u64; 4]> {
  let input = ZeroizingWords::new(words_from_be_bytes_reversed::<8, 64>(bytes));
  let mut out = [0u64; 4];
  // SAFETY: P-256 order reduction call because:
  // 1. This module is compiled only for supported AArch64, matching the embedded assembly ABI.
  // 2. `out` has four `u64` limbs, which is the exact P-256 group-order output size.
  // 3. `input` has eight `u64` limbs and `len` is 8, so the assembly reads exactly the provided
  //    input.
  // 4. The routine runs a fixed-size reduction for public length 8; the reduced value may be secret.
  unsafe { rscrypto_bignum_mod_n256(out.as_mut_ptr(), 8, input.as_array().as_ptr()) };
  Some(out)
}

#[inline]
pub(super) fn p384_reduce_order_96(bytes: &[u8; 96]) -> [u64; 6] {
  let input = ZeroizingWords::new(words_from_be_bytes_reversed::<12, 96>(bytes));
  let mut out = [0u64; 6];
  // SAFETY: P-384 order reduction call because:
  // 1. This module is compiled only for supported AArch64, matching the embedded assembly ABI.
  // 2. `out` has six `u64` limbs, which is the exact P-384 group-order output size.
  // 3. `input` has twelve `u64` limbs and `len` is 12, so the assembly reads exactly the provided
  //    input.
  // 4. The routine runs a fixed-size reduction for public length 12; the reduced value may be secret.
  unsafe { rscrypto_bignum_mod_n384(out.as_mut_ptr(), 12, input.as_array().as_ptr()) };
  out
}

#[inline]
pub(super) fn p384_field_mul(lhs: &[u64; 6], rhs: &[u64; 6]) -> [u64; 6] {
  let mut out = [0u64; 6];
  // SAFETY: P-384 field Montgomery multiplication call because:
  // 1. This module is compiled only for supported AArch64, matching the embedded assembly ABI.
  // 2. `out`, `lhs`, and `rhs` are six-limb arrays, which is the exact P-384 field size.
  // 3. Callers route only P-384 field elements in Montgomery form through this wrapper.
  // 4. Field elements may be secret. Generated-code timing assurance is configuration- and
  //    release-evidence-bound; see `ct.toml`.
  unsafe { rscrypto_bignum_montmul_p384(out.as_mut_ptr(), lhs.as_ptr(), rhs.as_ptr()) };
  out
}

#[inline]
pub(super) fn p384_field_square(value: &[u64; 6]) -> [u64; 6] {
  let mut out = [0u64; 6];
  // SAFETY: P-384 field Montgomery square call because:
  // 1. This module is compiled only for supported AArch64, matching the embedded assembly ABI.
  // 2. `out` and `value` are six-limb arrays, which is the exact P-384 field size.
  // 3. Callers route only P-384 field elements in Montgomery form through this wrapper.
  // 4. Field elements may be secret. Generated-code timing assurance is configuration- and
  //    release-evidence-bound; see `ct.toml`.
  unsafe { rscrypto_bignum_montsqr_p384(out.as_mut_ptr(), value.as_ptr()) };
  out
}

#[inline]
pub(super) fn p384_field_inverse(value: &[u64; 6]) -> [u64; 6] {
  let mut out = [0u64; 6];
  // SAFETY: P-384 field Montgomery inverse call because:
  // 1. This module is compiled only for supported AArch64, matching the embedded assembly ABI.
  // 2. `out` and `value` are six-limb arrays, which is the exact P-384 field size.
  // 3. Callers route only P-384 field elements in Montgomery form through this wrapper.
  // 4. The routine has fixed public iteration structure and returns zero for zero input.
  unsafe { rscrypto_bignum_montinv_p384(out.as_mut_ptr(), value.as_ptr()) };
  out
}

#[inline]
pub(super) fn scalar_inverse<const L: usize>(value: &[u64; L], modulus: &[u64; L]) -> [u64; L] {
  let mut out = [0u64; L];
  let mut tmp = ZeroizingWords::<18>::zeroed();
  debug_assert!(L == 4 || L == 6);
  // SAFETY: scalar-order inverse call because:
  // 1. This module is compiled only for supported AArch64, matching the embedded assembly ABI.
  // 2. The wrapper is called only with L = 4 or L = 6, and `tmp` has 3 * 6 limbs, enough for both
  //    sizes.
  // 3. `value`, `modulus`, and `out` have the same fixed limb count passed as `k`.
  // 4. Callers use odd prime ECDSA group orders and non-zero nonce scalars.
  unsafe {
    rscrypto_bignum_modinv(
      L as u64,
      out.as_mut_ptr(),
      value.as_ptr(),
      modulus.as_ptr(),
      tmp.as_mut_array().as_mut_ptr(),
    )
  };
  out
}

#[inline]
pub(super) fn p384_point_double(point: &[u64; 18]) -> [u64; 18] {
  let mut out = [0u64; 18];
  // SAFETY: P-384 Jacobian doubling call because:
  // 1. This module is compiled only for supported AArch64, matching the embedded assembly ABI.
  // 2. `out` and `point` are 18-limb arrays laid out as x/y/z P-384 Montgomery coordinates.
  // 3. Callers preserve the Rust-level infinity flag and select the infinity result when required.
  // 4. Point coordinates may be secret. Generated-code timing assurance is configuration- and
  //    release-evidence-bound; see `ct.toml`.
  unsafe { rscrypto_p384_montjdouble_alt(out.as_mut_ptr(), point.as_ptr()) };
  out
}

#[inline]
pub(super) fn p384_point_mixadd(lhs: &[u64; 18], rhs: &[u64; 12]) -> [u64; 18] {
  let mut out = [0u64; 18];
  // SAFETY: P-384 mixed-addition call because:
  // 1. This module is compiled only for supported AArch64, matching the embedded assembly ABI.
  // 2. `out` and `lhs` are 18-limb Jacobian arrays; `rhs` is a 12-limb affine x/y array.
  // 3. Callers preserve the Rust-level infinity and zero-digit handling around this raw point
  //    operation.
  // 4. Point coordinates may be secret. Generated-code timing assurance is configuration- and
  //    release-evidence-bound; see `ct.toml`.
  unsafe { rscrypto_p384_montjmixadd_alt(out.as_mut_ptr(), lhs.as_ptr(), rhs.as_ptr()) };
  out
}

#[inline]
fn words_from_be_bytes_reversed<const WORDS: usize, const BYTES: usize>(bytes: &[u8; BYTES]) -> [u64; WORDS] {
  let mut out = [0u64; WORDS];
  for (word, chunk) in out.iter_mut().zip(bytes.rchunks_exact(8)) {
    let mut limb = [0u8; 8];
    limb.copy_from_slice(chunk);
    *word = u64::from_be_bytes(limb);
  }
  out
}
