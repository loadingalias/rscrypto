//! Linux and Apple AArch64 Ed25519 fixed-base multiplication from s2n-bignum.

use core::arch::naked_asm;

use super::scalar::Scalar;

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

/// The canonical affine coordinates `[x, y]` of `[s]B`, in little-endian words.
#[inline]
pub(super) fn basepoint_mul(s: &Scalar) -> [[u64; 4]; 2] {
  let mut out = [[0u64; 4]; 2];

  // SAFETY: fixed-base scalar multiplication call because:
  // 1. This module is compiled only for supported AArch64 OS ABIs, matching the embedded assembly
  //    target.
  // 2. `out` has space for eight contiguous `u64` affine limbs.
  // 3. `s` has four little-endian `u64` scalar limbs, matching the s2n-bignum ABI.
  // 4. The scalar is a secret key or a nonce. Generated-code timing assurance is
  //    configuration- and release-evidence-bound; see `ct.toml`.
  unsafe { rscrypto_edwards25519_scalarmulbase_alt(out.as_mut_ptr().cast(), s.as_ptr()) };

  out
}
