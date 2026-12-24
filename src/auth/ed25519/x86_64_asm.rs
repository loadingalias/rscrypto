//! Linux x86-64 Ed25519 signing assembly backend.
//!
//! The embedded routine is adapted from the s2n-bignum x86-64 Ed25519
//! fixed-base multiplication backend. This module owns the ABI boundary;
//! `ed25519.rs` owns signing semantics.

use core::arch::naked_asm;

use super::scalar::Scalar;
use crate::platform::{self, caps::x86};

/// # Safety
///
/// `out` must be valid for writes of 8 `u64` words, and `scalar` for reads of 4.
/// The CPU must support BMI2 and ADX.
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_edwards25519_scalarmulbase(out: *mut u64, scalar: *const u64) {
  naked_asm!(
    include_str!("asm/rscrypto_ed25519_base_table.inc"),
    include_str!("asm/rscrypto_ed25519_scalarmulbase_x86_64_unknown_linux.s"),
    ".purgem rscrypto_ed25519_base_table_{me}",
    me = sym rscrypto_edwards25519_scalarmulbase,
    options(att_syntax)
  );
}

/// # Safety
///
/// `out` must be valid for writes of 8 `u64` words, and `scalar` for reads of 4.
/// `out` must not overlap an input.
#[unsafe(naked)]
unsafe extern "C" fn rscrypto_edwards25519_scalarmulbase_alt(out: *mut u64, scalar: *const u64) {
  naked_asm!(
    include_str!("asm/rscrypto_ed25519_base_table.inc"),
    include_str!("asm/rscrypto_ed25519_scalarmulbase_alt_x86_64_unknown_linux.s"),
    ".purgem rscrypto_ed25519_base_table_{me}",
    me = sym rscrypto_edwards25519_scalarmulbase_alt,
    options(att_syntax)
  );
}

#[inline]
fn has_bmi2_adx() -> bool {
  platform::caps().has(x86::BMI2.union(x86::ADX))
}

/// The canonical affine coordinates `[x, y]` of `[s]B`, in little-endian words.
#[inline]
pub(super) fn basepoint_mul(s: &Scalar) -> [[u64; 4]; 2] {
  let mut out = [[0u64; 4]; 2];

  if has_bmi2_adx() {
    // SAFETY: BMI2/ADX fixed-base scalar multiplication call because:
    // 1. This module is compiled only for Linux x86-64 System V, matching the embedded assembly ABI.
    // 2. `out` has space for eight contiguous `u64` affine limbs.
    // 3. `s` has four little-endian `u64` scalar limbs, matching the s2n-bignum ABI.
    // 4. Runtime capabilities prove BMI2 and ADX before selecting this backend.
    // 5. The scalar is a secret key or a nonce. Generated-code timing assurance is
    //    configuration- and release-evidence-bound; see `ct.toml`.
    unsafe { rscrypto_edwards25519_scalarmulbase(out.as_mut_ptr().cast(), s.as_ptr()) };
  } else {
    // SAFETY: baseline fixed-base scalar multiplication call because:
    // 1. This module is compiled only for Linux x86-64 System V, matching the embedded assembly ABI.
    // 2. `out` has space for eight contiguous `u64` affine limbs.
    // 3. `s` has four little-endian `u64` scalar limbs, matching the s2n-bignum ABI.
    // 4. The `_alt` routine is the baseline x86-64 backend and does not require BMI2 or ADX.
    // 5. The scalar is a secret key or a nonce. Generated-code timing assurance is
    //    configuration- and release-evidence-bound; see `ct.toml`.
    unsafe { rscrypto_edwards25519_scalarmulbase_alt(out.as_mut_ptr().cast(), s.as_ptr()) };
  }

  out
}
