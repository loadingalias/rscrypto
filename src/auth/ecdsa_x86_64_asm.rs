//! x86-64 System V assembly backends for ECDSA curve operations.
//!
//! The embedded routines are adapted from s2n-bignum x86-64 P-256 fixed-base,
//! P-256 order reduction, P-384 field, and scalar-inversion backends. Linux and
//! Windows call them through `extern "sysv64"`. This module owns the ABI
//! boundary; `ecdsa.rs` owns scalar validation, blinding, affine conversion,
//! and public API semantics.

use core::arch::naked_asm;

use super::ZeroizingWords;
use crate::platform::{self, caps::x86};

/// # Safety
///
/// `out` must be valid for writes of 4 `u64` words.
/// `input` must be valid for reads of `len` `u64` words.
/// The CPU must support BMI2.
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "sysv64" fn rscrypto_bignum_mod_n256(out: *mut u64, len: u64, input: *const u64) {
  naked_asm!(
    include_str!("asm/rscrypto_bignum_mod_n256_x86_64_sysv.S"),
    me = sym rscrypto_bignum_mod_n256,
    options(att_syntax)
  );
}

/// # Safety
///
/// `out`, `value`, and `modulus` must each be valid for `k` `u64` words.
/// `tmp` must be valid for writes of `3 * k` `u64` words.
/// `modulus` must be odd.
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "sysv64" fn rscrypto_bignum_modinv(
  k: u64,
  out: *mut u64,
  value: *const u64,
  modulus: *const u64,
  tmp: *mut u64,
) {
  naked_asm!(
    include_str!("asm/rscrypto_bignum_modinv_x86_64_sysv.S"),
    me = sym rscrypto_bignum_modinv,
    options(att_syntax)
  );
}

/// # Safety
///
/// `out`, `lhs`, and `rhs` must each be valid for 6 `u64` words.
/// The CPU must support BMI2 and ADX.
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "sysv64" fn rscrypto_bignum_montmul_p384(out: *mut u64, lhs: *const u64, rhs: *const u64) {
  naked_asm!(
    include_str!("asm/rscrypto_bignum_montmul_p384_x86_64_sysv.S"),
    options(att_syntax, raw)
  );
}

/// # Safety
///
/// `out`, `lhs`, and `rhs` must each be valid for 6 `u64` words.
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "sysv64" fn rscrypto_bignum_montmul_p384_alt(out: *mut u64, lhs: *const u64, rhs: *const u64) {
  naked_asm!(
    include_str!("asm/rscrypto_bignum_montmul_p384_alt_x86_64_sysv.S"),
    options(att_syntax, raw)
  );
}

/// # Safety
///
/// `out` and `value` must each be valid for 6 `u64` words.
/// The CPU must support BMI2 and ADX.
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "sysv64" fn rscrypto_bignum_montsqr_p384(out: *mut u64, value: *const u64) {
  naked_asm!(
    include_str!("asm/rscrypto_bignum_montsqr_p384_x86_64_sysv.S"),
    options(att_syntax, raw)
  );
}

/// # Safety
///
/// `out` and `value` must each be valid for 6 `u64` words.
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "sysv64" fn rscrypto_bignum_montsqr_p384_alt(out: *mut u64, value: *const u64) {
  naked_asm!(
    include_str!("asm/rscrypto_bignum_montsqr_p384_alt_x86_64_sysv.S"),
    options(att_syntax, raw)
  );
}

/// # Safety
///
/// `out` and `value` must each be valid for 6 `u64` words.
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "sysv64" fn rscrypto_bignum_montinv_p384(out: *mut u64, value: *const u64) {
  naked_asm!(
    include_str!("asm/rscrypto_bignum_montinv_p384_x86_64_sysv.S"),
    me = sym rscrypto_bignum_montinv_p384,
    options(att_syntax)
  );
}

#[inline]
fn has_bmi2_adx() -> bool {
  platform::caps().has(x86::BMI2.union(x86::ADX))
}

/// Reduces a 64-byte big-endian value modulo the P-256 group order.
///
/// Returns `None` when the CPU lacks BMI2: the routine uses `mulx`. The caller then takes the
/// portable reduction.
#[inline]
pub(super) fn p256_reduce_order_64(bytes: &[u8; 64]) -> Option<[u64; 4]> {
  if !platform::caps().has(x86::BMI2) {
    return None;
  }
  let input = ZeroizingWords::new(words_from_be_bytes_reversed::<8, 64>(bytes));
  let mut out = [0u64; 4];
  // SAFETY: P-256 order reduction call because:
  // 1. The `extern "sysv64"` declaration matches the embedded System V assembly ABI.
  // 2. Runtime capabilities prove BMI2, which the routine's `mulx` needs.
  // 3. `out` has four `u64` limbs, which is the exact P-256 group-order output size.
  // 4. `input` has eight `u64` limbs and `len` is 8, so the assembly reads exactly the provided
  //    input.
  // 5. The routine runs a fixed-size reduction for public length 8; the reduced value may be secret.
  unsafe { rscrypto_bignum_mod_n256(out.as_mut_ptr(), 8, input.as_array().as_ptr()) };
  Some(out)
}

#[inline]
pub(super) fn p384_field_mul(lhs: &[u64; 6], rhs: &[u64; 6]) -> [u64; 6] {
  let mut out = [0u64; 6];

  if has_bmi2_adx() {
    // SAFETY: BMI2/ADX P-384 field Montgomery multiplication call because:
    // 1. The `extern "sysv64"` declaration matches the embedded System V assembly ABI.
    // 2. `out`, `lhs`, and `rhs` are six-limb arrays, which is the exact P-384 field size.
    // 3. Runtime capabilities prove BMI2 and ADX before selecting this backend.
    // 4. Callers route only P-384 field elements in Montgomery form through this wrapper.
    // 5. Field elements may be secret. Generated-code timing assurance is configuration- and
    //    release-evidence-bound; see `ct.toml`.
    unsafe { rscrypto_bignum_montmul_p384(out.as_mut_ptr(), lhs.as_ptr(), rhs.as_ptr()) };
  } else {
    // SAFETY: baseline P-384 field Montgomery multiplication call because:
    // 1. The `extern "sysv64"` declaration matches the embedded System V assembly ABI.
    // 2. `out`, `lhs`, and `rhs` are six-limb arrays, which is the exact P-384 field size.
    // 3. The `_alt` routine is the baseline x86-64 backend and does not require BMI2 or ADX.
    // 4. Callers route only P-384 field elements in Montgomery form through this wrapper.
    // 5. Field elements may be secret. Generated-code timing assurance is configuration- and
    //    release-evidence-bound; see `ct.toml`.
    unsafe { rscrypto_bignum_montmul_p384_alt(out.as_mut_ptr(), lhs.as_ptr(), rhs.as_ptr()) };
  }

  out
}

#[inline]
pub(super) fn p384_field_square(value: &[u64; 6]) -> [u64; 6] {
  let mut out = [0u64; 6];

  if has_bmi2_adx() {
    // SAFETY: BMI2/ADX P-384 field Montgomery square call because:
    // 1. The `extern "sysv64"` declaration matches the embedded System V assembly ABI.
    // 2. `out` and `value` are six-limb arrays, which is the exact P-384 field size.
    // 3. Runtime capabilities prove BMI2 and ADX before selecting this backend.
    // 4. Callers route only P-384 field elements in Montgomery form through this wrapper.
    // 5. Field elements may be secret. Generated-code timing assurance is configuration- and
    //    release-evidence-bound; see `ct.toml`.
    unsafe { rscrypto_bignum_montsqr_p384(out.as_mut_ptr(), value.as_ptr()) };
  } else {
    // SAFETY: baseline P-384 field Montgomery square call because:
    // 1. The `extern "sysv64"` declaration matches the embedded System V assembly ABI.
    // 2. `out` and `value` are six-limb arrays, which is the exact P-384 field size.
    // 3. The `_alt` routine is the baseline x86-64 backend and does not require BMI2 or ADX.
    // 4. Callers route only P-384 field elements in Montgomery form through this wrapper.
    // 5. Field elements may be secret. Generated-code timing assurance is configuration- and
    //    release-evidence-bound; see `ct.toml`.
    unsafe { rscrypto_bignum_montsqr_p384_alt(out.as_mut_ptr(), value.as_ptr()) };
  }

  out
}

#[inline]
pub(super) fn p384_field_inverse(value: &[u64; 6]) -> [u64; 6] {
  let mut out = [0u64; 6];
  // SAFETY: P-384 field Montgomery inverse call because:
  // 1. The `extern "sysv64"` declaration matches the embedded System V assembly ABI.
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
  // 1. The `extern "sysv64"` declaration matches the embedded System V assembly ABI.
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
fn words_from_be_bytes_reversed<const WORDS: usize, const BYTES: usize>(bytes: &[u8; BYTES]) -> [u64; WORDS] {
  let mut out = [0u64; WORDS];
  for (word, chunk) in out.iter_mut().zip(bytes.rchunks_exact(8)) {
    let mut limb = [0u8; 8];
    limb.copy_from_slice(chunk);
    *word = u64::from_be_bytes(limb);
  }
  out
}
