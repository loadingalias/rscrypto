//! IBM Z PCC scalar multiplication for validated NIST inputs: ECDH agreement, and the
//! fixed-base products of ECDH and ECDSA.
//!
//! The parameter layouts follow z/Architecture Principles of Operation, SA22-7832-14,
//! figures 7-372 and 7-373. Each coordinate and scalar is unsigned and big-endian.

use crate::{platform, traits::ct};

#[repr(align(8))]
struct ParameterBlock([u8; 4096]);

impl Drop for ParameterBlock {
  fn drop(&mut self) {
    ct::zeroize(&mut self.0);
  }
}

/// The P-256 generator: big-endian affine x, then y (FIPS 186-5 / SP 800-186).
const P256_GENERATOR: [u8; 64] = [
  0x6b, 0x17, 0xd1, 0xf2, 0xe1, 0x2c, 0x42, 0x47, 0xf8, 0xbc, 0xe6, 0xe5, 0x63, 0xa4, 0x40, 0xf2, 0x77, 0x03, 0x7d,
  0x81, 0x2d, 0xeb, 0x33, 0xa0, 0xf4, 0xa1, 0x39, 0x45, 0xd8, 0x98, 0xc2, 0x96, 0x4f, 0xe3, 0x42, 0xe2, 0xfe, 0x1a,
  0x7f, 0x9b, 0x8e, 0xe7, 0xeb, 0x4a, 0x7c, 0x0f, 0x9e, 0x16, 0x2b, 0xce, 0x33, 0x57, 0x6b, 0x31, 0x5e, 0xce, 0xcb,
  0xb6, 0x40, 0x68, 0x37, 0xbf, 0x51, 0xf5,
];

/// The P-384 generator: big-endian affine x, then y (FIPS 186-5 / SP 800-186).
const P384_GENERATOR: [u8; 96] = [
  0xaa, 0x87, 0xca, 0x22, 0xbe, 0x8b, 0x05, 0x37, 0x8e, 0xb1, 0xc7, 0x1e, 0xf3, 0x20, 0xad, 0x74, 0x6e, 0x1d, 0x3b,
  0x62, 0x8b, 0xa7, 0x9b, 0x98, 0x59, 0xf7, 0x41, 0xe0, 0x82, 0x54, 0x2a, 0x38, 0x55, 0x02, 0xf2, 0x5d, 0xbf, 0x55,
  0x29, 0x6c, 0x3a, 0x54, 0x5e, 0x38, 0x72, 0x76, 0x0a, 0xb7, 0x36, 0x17, 0xde, 0x4a, 0x96, 0x26, 0x2c, 0x6f, 0x5d,
  0x9e, 0x98, 0xbf, 0x92, 0x92, 0xdc, 0x29, 0xf8, 0xf4, 0x1d, 0xbd, 0x28, 0x9a, 0x14, 0x7c, 0xe9, 0xda, 0x31, 0x13,
  0xb5, 0xf0, 0xb8, 0xc0, 0x0a, 0x60, 0xb1, 0xce, 0x1d, 0x7e, 0x81, 0x9d, 0x7a, 0x43, 0x1d, 0x7c, 0x90, 0xea, 0x0e,
  0x5f,
];

/// Multiply the curve generator by a nonzero scalar below the curve order, as [`multiply`] does.
pub(super) fn multiply_generator<const N: usize>(scalar: &[u8; N], result: &mut [u8]) -> bool {
  let generator: &[u8] = if N == 32 { &P256_GENERATOR } else { &P384_GENERATOR };
  multiply(scalar, generator, result)
}

/// Multiply a validated affine point by a nonzero scalar below the curve order.
/// Write the requested coordinates. Return false when the hardware function is unavailable.
pub(super) fn multiply<const N: usize>(scalar: &[u8; N], coordinates: &[u8], result: &mut [u8]) -> bool {
  const { assert!(N == 32 || N == 48) };
  let point_bytes = N.strict_mul(2);
  assert_eq!(coordinates.len(), point_bytes);
  assert!(result.len() == N || result.len() == point_bytes);
  if !platform::caps().has(platform::caps::s390x::MSA9) {
    return false;
  }

  let mut functions = [0u64; 2];
  // SAFETY: MSA9 provides PCC query. GR1 points to its writable 16-byte result.
  // The query changes condition codes. It leaves both general registers unchanged.
  unsafe {
    core::arch::asm!(
      ".insn rre,0xb92c0000,0,0",
      in("r0") 0u64,
      in("r1") functions.as_mut_ptr(),
      options(nostack),
    );
  }
  // Query bits 64 and 65 are the high bits of the second big-endian word.
  let (function, mask) = if N == 32 { (64u64, 1 << 63) } else { (65, 1 << 62) };
  if functions[1] & mask == 0 {
    return false;
  }

  let mut block = ParameterBlock([0; 4096]);
  let (point, tail) = block.0[point_bytes..].split_at_mut(point_bytes);
  point.copy_from_slice(coordinates);
  tail[..N].copy_from_slice(scalar);
  let status: u64;
  // SAFETY: The query advertised this function. The full aligned block is writable and exclusive.
  // PCC consumes the scalar and point there. CC3 resumes with the same continuation state.
  // Shifting the IPM result right by 28 exposes the final two condition-code bits.
  unsafe {
    core::arch::asm!(
      "2:",
      ".insn rre,0xb92c0000,0,0",
      "jo 2b",
      "ipm {status}",
      status = lateout(reg) status,
      in("r0") function,
      in("r1") block.0.as_mut_ptr(),
      options(nostack),
    );
  }
  assert_eq!((status >> 28) & 3, 0, "validated finite point and nonzero scalar");
  result.copy_from_slice(&block.0[..result.len()]);
  true
}
