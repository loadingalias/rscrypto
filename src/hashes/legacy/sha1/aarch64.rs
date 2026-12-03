//! AArch64 SHA-1 compression with the A64 SHA1 instructions.
//!
//! The Arm Architecture Reference Manual defines the instructions. `SHA1C`, `SHA1P`, and `SHA1M`
//! run four rounds with Ch, Parity, and Maj on A, B, C, and D in lanes 0 to 3, on E, and on
//! `W[t..t + 4] + K`. `SHA1H` gives `rotl(A, 30)`, which is E after four rounds. `SHA1SU0` and
//! `SHA1SU1` compute the next four schedule words of FIPS 180-4 section 6.1.2.

use core::arch::aarch64::*;

use super::ROUND_CONSTANTS;

/// Runs four rounds of `$rounds` on the schedule words `$w` plus the constants `$k`.
macro_rules! rounds4 {
  ($rounds:ident, $abcd:ident, $e:ident, $w:expr, $k:expr) => {
    let next_e = vsha1h_u32(vgetq_lane_u32($abcd, 0));
    $abcd = $rounds($abcd, $e, vaddq_u32($w, $k));
    $e = next_e;
  };
}

/// Replaces `$w0`, which holds `W[t - 16..t - 12]`, with `W[t..t + 4]`.
macro_rules! schedule4 {
  ($w0:ident, $w1:ident, $w2:ident, $w3:ident) => {
    $w0 = vsha1su1q_u32(vsha1su0q_u32($w0, $w1, $w2), $w3);
  };
}

/// Compresses one SHA-1 block with AArch64 SHA instructions.
///
/// # Safety
///
/// The caller must establish the AArch64 `sha2` target feature before entry.
#[target_feature(enable = "sha2")]
pub(super) unsafe fn compress(state: &mut [u32; 5], block: &[u8; 64]) {
  // SAFETY: The target-feature contract makes every SHA and NEON intrinsic legal. The vector state
  // load and store touch exactly state[0..4]. The four unaligned block loads read block[0..64] in
  // 16-byte steps, so each pointer stays inside the 64-byte array. No pointer or reference escapes.
  unsafe {
    let bytes = block.as_ptr();
    let mut w0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(bytes)));
    let mut w1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(bytes.add(16))));
    let mut w2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(bytes.add(32))));
    let mut w3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(bytes.add(48))));
    let k0 = vdupq_n_u32(ROUND_CONSTANTS[0]);
    let k1 = vdupq_n_u32(ROUND_CONSTANTS[1]);
    let k2 = vdupq_n_u32(ROUND_CONSTANTS[2]);
    let k3 = vdupq_n_u32(ROUND_CONSTANTS[3]);

    let abcd_in = vld1q_u32(state.as_ptr());
    let e_in = state[4];
    let mut abcd = abcd_in;
    let mut e = e_in;

    rounds4!(vsha1cq_u32, abcd, e, w0, k0);
    rounds4!(vsha1cq_u32, abcd, e, w1, k0);
    rounds4!(vsha1cq_u32, abcd, e, w2, k0);
    rounds4!(vsha1cq_u32, abcd, e, w3, k0);
    schedule4!(w0, w1, w2, w3);
    rounds4!(vsha1cq_u32, abcd, e, w0, k0);

    schedule4!(w1, w2, w3, w0);
    rounds4!(vsha1pq_u32, abcd, e, w1, k1);
    schedule4!(w2, w3, w0, w1);
    rounds4!(vsha1pq_u32, abcd, e, w2, k1);
    schedule4!(w3, w0, w1, w2);
    rounds4!(vsha1pq_u32, abcd, e, w3, k1);
    schedule4!(w0, w1, w2, w3);
    rounds4!(vsha1pq_u32, abcd, e, w0, k1);
    schedule4!(w1, w2, w3, w0);
    rounds4!(vsha1pq_u32, abcd, e, w1, k1);

    schedule4!(w2, w3, w0, w1);
    rounds4!(vsha1mq_u32, abcd, e, w2, k2);
    schedule4!(w3, w0, w1, w2);
    rounds4!(vsha1mq_u32, abcd, e, w3, k2);
    schedule4!(w0, w1, w2, w3);
    rounds4!(vsha1mq_u32, abcd, e, w0, k2);
    schedule4!(w1, w2, w3, w0);
    rounds4!(vsha1mq_u32, abcd, e, w1, k2);
    schedule4!(w2, w3, w0, w1);
    rounds4!(vsha1mq_u32, abcd, e, w2, k2);

    schedule4!(w3, w0, w1, w2);
    rounds4!(vsha1pq_u32, abcd, e, w3, k3);
    schedule4!(w0, w1, w2, w3);
    rounds4!(vsha1pq_u32, abcd, e, w0, k3);
    schedule4!(w1, w2, w3, w0);
    rounds4!(vsha1pq_u32, abcd, e, w1, k3);
    schedule4!(w2, w3, w0, w1);
    rounds4!(vsha1pq_u32, abcd, e, w2, k3);
    schedule4!(w3, w0, w1, w2);
    rounds4!(vsha1pq_u32, abcd, e, w3, k3);

    vst1q_u32(state.as_mut_ptr(), vaddq_u32(abcd, abcd_in));
    state[4] = e.wrapping_add(e_in);
  }
}
