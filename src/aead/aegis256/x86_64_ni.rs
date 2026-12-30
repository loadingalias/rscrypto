use core::arch::x86_64::*;

use super::{Aegis256Tag, Backend, Block, KEY_SIZE, NONCE_SIZE, Payload};

/// AES-NI and AVX.
struct AesNi {
  /// Whether the CPU also has AVX-512F and AVX-512VL.
  avx512vl: bool,
}

impl Backend for AesNi {
  type Vector = __m128i;

  #[inline(always)]
  fn load(&self, block: &Block) -> __m128i {
    // SAFETY: `block` provides 16 readable bytes for this unaligned SSE2 load.
    unsafe { _mm_loadu_si128(block.as_ptr().cast()) }
  }

  #[inline(always)]
  fn store(&self, vector: __m128i) -> Block {
    let mut block = [0; 16];
    // SAFETY: `block` provides 16 writable bytes for this unaligned SSE2 store.
    unsafe { _mm_storeu_si128(block.as_mut_ptr().cast(), vector) };
    block
  }

  #[inline(always)]
  fn xor(&self, a: __m128i, b: __m128i) -> __m128i {
    // SAFETY: SSE2 is a target feature of this build.
    unsafe { _mm_xor_si128(a, b) }
  }

  #[inline(always)]
  fn transform(&self, &[_, s1, s2, s3, s4, s5]: &[__m128i; 6], data: __m128i) -> __m128i {
    // SAFETY: SSE2 is a target feature of this build, and `avx512vl` proves AVX-512F and AVX-512VL.
    unsafe {
      if self.avx512vl {
        return xor_keystream_avx512vl(data, s1, s2, s3, s4, s5);
      }
      let keystream = _mm_xor_si128(_mm_xor_si128(s1, s4), _mm_xor_si128(s5, _mm_and_si128(s2, s3)));
      _mm_xor_si128(data, keystream)
    }
  }

  #[inline(always)]
  fn update(&self, state: &mut [__m128i; 6], message: __m128i) {
    let [s0, s1, s2, s3, s4, s5] = *state;
    // SAFETY: `AesNi` proves AES-NI and AVX.
    *state = unsafe {
      [
        _mm_xor_si128(_mm_aesenc_si128(s5, s0), message),
        _mm_aesenc_si128(s0, s1),
        _mm_aesenc_si128(s1, s2),
        _mm_aesenc_si128(s2, s3),
        _mm_aesenc_si128(s3, s4),
        _mm_aesenc_si128(s4, s5),
      ]
    };
  }
}

/// `data ^ keystream` in three instructions, with `s1` and `s4` in the last step.
///
/// When a record opens, the new `s0` takes this block, and `s1` is the last state word that the
/// round before makes ready. Through two-input XORs, `s1` reached `s0` after four of them, and
/// the path from `s1` back to `s1` set the pace of the loop: a 64 KiB record opened 4% to 11%
/// slower than it sealed. The assembly keeps the order of the two three-input steps. Sealing
/// uses the same steps, because they are two instructions fewer.
///
/// # Safety
///
/// Caller must ensure the CPU supports `avx512f` and `avx512vl`.
#[inline(always)]
unsafe fn xor_keystream_avx512vl(
  data: __m128i,
  s1: __m128i,
  s2: __m128i,
  s3: __m128i,
  s4: __m128i,
  s5: __m128i,
) -> __m128i {
  // SAFETY: SSE2 is part of the x86_64 baseline, and the caller guarantees AVX-512F and
  // AVX-512VL. The block reads and writes only its register operands. 0x78 is `a ^ (b & c)` and
  // 0x96 is `a ^ b ^ c`. `s5` and the data are ready first, so they join first.
  unsafe {
    let mut block = _mm_xor_si128(data, s5);
    core::arch::asm!(
      "vpternlogq {block}, {s2}, {s3}, 0x78",
      "vpternlogq {block}, {s1}, {s4}, 0x96",
      block = inout(xmm_reg) block,
      s1 = in(xmm_reg) s1,
      s2 = in(xmm_reg) s2,
      s3 = in(xmm_reg) s3,
      s4 = in(xmm_reg) s4,
      options(pure, nomem, nostack, preserves_flags),
    );
    block
  }
}

/// # Safety
///
/// The CPU must support `aes` and `avx`.
#[target_feature(enable = "aes,avx")]
pub(super) unsafe fn crypt<const OPEN: bool>(
  key: &[u8; KEY_SIZE],
  nonce: &[u8; NONCE_SIZE],
  aad: &[u8],
  payload: Payload<'_>,
) -> Aegis256Tag {
  use crate::platform::caps::x86;
  let avx512vl = cfg!(not(miri)) && crate::platform::caps().has(x86::AVX512F.union(x86::AVX512VL));
  super::crypt::<_, OPEN>(&AesNi { avx512vl }, key, nonce, aad, payload)
}
