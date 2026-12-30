//! A CI run on an emulated CPU must select the kernel that uses the x86-64 SHA-512 instructions.
//!
//! No CI host has these instructions, so CI runs the SHA-512 suites on an emulated CPU. A change to
//! the emulator, detection, or dispatch could move those suites to another kernel in silence. That
//! run sets `RSCRYPTO_REQUIRE_X86_SHA512`, and then this test fails unless dispatch selects the kernel.

#![cfg(all(
  target_arch = "x86_64",
  feature = "sha2",
  feature = "std",
  not(feature = "portable-only"),
  not(miri)
))]

use rscrypto::{Sha512, hashes::introspect::kernel_for};

#[test]
fn a_required_sha512_cpu_selects_the_sha512_instructions() {
  if std::env::var_os("RSCRYPTO_REQUIRE_X86_SHA512").is_none() {
    return;
  }
  assert_eq!(kernel_for::<Sha512>(128), "x86-sha512");
}
