//! x86_64 SHA-NI compression for SHA-1.
//!
//! The Intel SDM defines the instructions. `SHA1RNDS4` runs four rounds on A, B, C, and D in lanes
//! 3 to 0, and takes `W[t] + E` and `W[t + 1..t + 4]` in lanes 3 to 0. After four rounds, E is
//! `rotl(A, 30)` of A at their start, and `SHA1NEXTE` adds that value to the next `W[t]`.
//! `SHA1MSG1` and `SHA1MSG2` compute the next four schedule words of FIPS 180-4 section 6.1.2.

use core::arch::x86_64::*;

/// Runs four rounds with logical function `$f` on the schedule words `$w`. `$previous` holds A of
/// the four rounds before, from which `SHA1NEXTE` makes E.
macro_rules! rounds4 {
  ($abcd:ident, $previous:ident, $w:expr, $f:literal) => {
    let e_w = _mm_sha1nexte_epu32($previous, $w);
    $previous = $abcd;
    $abcd = _mm_sha1rnds4_epu32($abcd, e_w, $f);
  };
}

/// Replaces `$w0`, which holds `W[t - 16..t - 12]`, with `W[t..t + 4]`.
macro_rules! schedule4 {
  ($w0:ident, $w1:ident, $w2:ident, $w3:ident) => {
    $w0 = _mm_sha1msg2_epu32(_mm_xor_si128(_mm_sha1msg1_epu32($w0, $w1), $w2), $w3);
  };
}

/// Compresses one SHA-1 block with x86 SHA-NI.
///
/// # Safety
///
/// The caller must establish `sha`, `ssse3`, and `sse4.1` before entry. SSE2
/// is part of the x86_64 baseline.
#[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
pub(super) unsafe fn compress(state: &mut [u32; 5], block: &[u8; 64]) {
  // SAFETY: The target-feature contract makes every intrinsic legal. The unaligned state load and
  // store touch exactly state[0..4]. The four unaligned block loads read block[0..64] in 16-byte
  // steps, so each pointer stays inside the 64-byte array. No pointer or reference escapes.
  unsafe {
    // Reverses the 16 bytes of a vector, so big-endian words 0 to 3 land in lanes 3 to 0.
    let reverse = _mm_set_epi64x(0x0001_0203_0405_0607, 0x0809_0a0b_0c0d_0e0f);
    let bytes = block.as_ptr();
    let mut w0 = _mm_shuffle_epi8(_mm_loadu_si128(bytes.cast()), reverse);
    let mut w1 = _mm_shuffle_epi8(_mm_loadu_si128(bytes.add(16).cast()), reverse);
    let mut w2 = _mm_shuffle_epi8(_mm_loadu_si128(bytes.add(32).cast()), reverse);
    let mut w3 = _mm_shuffle_epi8(_mm_loadu_si128(bytes.add(48).cast()), reverse);

    // A, B, C, and D in lanes 3 to 0, and E in lane 3.
    let abcd_in = _mm_shuffle_epi32(_mm_loadu_si128(state.as_ptr().cast()), 0b00_01_10_11);
    let e_in = _mm_set_epi32(i32::from_ne_bytes(state[4].to_ne_bytes()), 0, 0, 0);

    let mut abcd = abcd_in;
    let mut previous = abcd;
    abcd = _mm_sha1rnds4_epu32(abcd, _mm_add_epi32(e_in, w0), 0);
    rounds4!(abcd, previous, w1, 0);
    rounds4!(abcd, previous, w2, 0);
    rounds4!(abcd, previous, w3, 0);
    schedule4!(w0, w1, w2, w3);
    rounds4!(abcd, previous, w0, 0);

    schedule4!(w1, w2, w3, w0);
    rounds4!(abcd, previous, w1, 1);
    schedule4!(w2, w3, w0, w1);
    rounds4!(abcd, previous, w2, 1);
    schedule4!(w3, w0, w1, w2);
    rounds4!(abcd, previous, w3, 1);
    schedule4!(w0, w1, w2, w3);
    rounds4!(abcd, previous, w0, 1);
    schedule4!(w1, w2, w3, w0);
    rounds4!(abcd, previous, w1, 1);

    schedule4!(w2, w3, w0, w1);
    rounds4!(abcd, previous, w2, 2);
    schedule4!(w3, w0, w1, w2);
    rounds4!(abcd, previous, w3, 2);
    schedule4!(w0, w1, w2, w3);
    rounds4!(abcd, previous, w0, 2);
    schedule4!(w1, w2, w3, w0);
    rounds4!(abcd, previous, w1, 2);
    schedule4!(w2, w3, w0, w1);
    rounds4!(abcd, previous, w2, 2);

    schedule4!(w3, w0, w1, w2);
    rounds4!(abcd, previous, w3, 3);
    schedule4!(w0, w1, w2, w3);
    rounds4!(abcd, previous, w0, 3);
    schedule4!(w1, w2, w3, w0);
    rounds4!(abcd, previous, w1, 3);
    schedule4!(w2, w3, w0, w1);
    rounds4!(abcd, previous, w2, 3);
    schedule4!(w3, w0, w1, w2);
    rounds4!(abcd, previous, w3, 3);

    // The final E is rotl(A, 30) of A at the start of rounds 76 to 79.
    let e = _mm_sha1nexte_epu32(previous, e_in);
    let abcd = _mm_shuffle_epi32(_mm_add_epi32(abcd, abcd_in), 0b00_01_10_11);
    _mm_storeu_si128(state.as_mut_ptr().cast(), abcd);
    state[4] = u32::from_ne_bytes(_mm_extract_epi32(e, 3).to_ne_bytes());
  }
}
