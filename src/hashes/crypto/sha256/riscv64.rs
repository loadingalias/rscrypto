//! SHA-256 RISC-V Zknh kernel.
//!
//! Uses the RISC-V Scalar Cryptographic Hash extension (Zknh) instructions
//! `sha256sum0`, `sha256sum1`, `sha256sig0`, `sha256sig1` to accelerate the
//! sigma/sum operations in SHA-256 compression. Each replaces 5-10 base
//! instructions (shifts, rotates, XORs) with a single dedicated instruction.
//! Stable `asm!` issues each instruction, so the kernel builds on the MSRV.
//! On RV64 each instruction reads bits 31:0 and sign-extends its result.
//!
//! # Safety
//!
//! All functions require the `zknh` target feature.

use super::BLOCK_LEN;

crate::hashes::crypto::zknh_wrappers!(u32: sum0 = "sha256sum0", sum1 = "sha256sum1", sig0 = "sha256sig0", sig1 = "sha256sig1");

/// SHA-256 multi-block compression using Zknh scalar crypto instructions.
///
/// # Safety
///
/// Caller must ensure `zknh` CPU feature is available.
#[target_feature(enable = "zknh")]
pub(crate) unsafe fn compress_blocks_zknh(state: &mut [u32; 8], blocks: &[u8]) {
  let (chunks, remainder) = blocks.as_chunks::<BLOCK_LEN>();
  debug_assert!(remainder.is_empty());
  for block in chunks {
    super::compress_block_with(state, block, sum0, sum1, sig0, sig1);
  }
}
