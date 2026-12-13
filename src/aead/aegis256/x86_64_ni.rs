use core::arch::x86_64::*;

use super::{BLOCK_SIZE, C0, C1, KEY_SIZE, NONCE_SIZE, TAG_SIZE};

#[inline]
fn load(bytes: &[u8; BLOCK_SIZE]) -> __m128i {
  // SAFETY: SSE2 is an x86_64 baseline feature; `bytes` provides 16 readable bytes, and the load is unaligned.
  unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
}

#[inline]
fn store(value: __m128i, out: &mut [u8; BLOCK_SIZE]) {
  // SAFETY: SSE2 is an x86_64 baseline feature; `out` provides 16 writable bytes, and the store is unaligned.
  unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), value) };
}

type StateMut<'a> = (
  &'a mut __m128i,
  &'a mut __m128i,
  &'a mut __m128i,
  &'a mut __m128i,
  &'a mut __m128i,
  &'a mut __m128i,
);

#[derive(Clone, Copy)]
struct AesNi {
  _private: (),
}

impl AesNi {
  /// Creates an AES-NI capability token.
  ///
  /// # Safety
  ///
  /// The current CPU must support AES-NI and AVX for the token's entire lifetime.
  #[inline]
  unsafe fn new() -> Self {
    Self { _private: () }
  }

  #[inline(always)]
  fn update(self, (s0, s1, s2, s3, s4, s5): StateMut<'_>, message: __m128i) {
    let old_s5 = *s5;
    // SAFETY: this module constructs `AesNi` only through `new`, whose caller guarantees AES-NI and AVX support.
    unsafe {
      *s5 = _mm_aesenc_si128(*s4, *s5);
      *s4 = _mm_aesenc_si128(*s3, *s4);
      *s3 = _mm_aesenc_si128(*s2, *s3);
      *s2 = _mm_aesenc_si128(*s1, *s2);
      *s1 = _mm_aesenc_si128(*s0, *s1);
      *s0 = _mm_xor_si128(_mm_aesenc_si128(old_s5, *s0), message);
    }
  }
}

#[inline]
fn keystream(s1: __m128i, s2: __m128i, s3: __m128i, s4: __m128i, s5: __m128i) -> __m128i {
  // SAFETY: SSE2 is part of the x86_64 baseline.
  unsafe { _mm_xor_si128(_mm_xor_si128(s1, s4), _mm_xor_si128(s5, _mm_and_si128(s2, s3))) }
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

/// Whether the cached CPU capabilities include AVX-512F and AVX-512VL.
#[inline(always)]
fn has_avx512vl() -> bool {
  use crate::platform::caps::x86;
  cfg!(not(miri)) && crate::platform::caps().has(x86::AVX512F.union(x86::AVX512VL))
}

#[target_feature(enable = "aes,avx")]
/// # Safety
///
/// Caller must ensure the CPU supports `aes` and `avx`.
pub(super) unsafe fn crypt_fused<const OPEN: bool>(
  key: &[u8; KEY_SIZE],
  nonce: &[u8; NONCE_SIZE],
  aad: &[u8],
  payload: super::Payload<'_>,
) -> [u8; TAG_SIZE] {
  // SAFETY: this function's caller guarantees AES-NI and AVX support.
  let aesni = unsafe { AesNi::new() };
  let (kh0, kh1) = super::split_halves(key);
  let (nh0, nh1) = super::split_halves(nonce);
  let k0 = load(kh0);
  let k1 = load(kh1);
  let n0 = load(nh0);
  let n1 = load(nh1);
  let c0 = load(&C0);
  let c1 = load(&C1);
  let k0_xor_n0 = _mm_xor_si128(k0, n0);
  let k1_xor_n1 = _mm_xor_si128(k1, n1);
  let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5) = (
    k0_xor_n0,
    k1_xor_n1,
    c1,
    c0,
    _mm_xor_si128(k0, c0),
    _mm_xor_si128(k1, c1),
  );
  for _ in 0..4 {
    aesni.update((&mut s0, &mut s1, &mut s2, &mut s3, &mut s4, &mut s5), k0);
    aesni.update((&mut s0, &mut s1, &mut s2, &mut s3, &mut s4, &mut s5), k1);
    aesni.update((&mut s0, &mut s1, &mut s2, &mut s3, &mut s4, &mut s5), k0_xor_n0);
    aesni.update((&mut s0, &mut s1, &mut s2, &mut s3, &mut s4, &mut s5), k1_xor_n1);
  }

  let (aad_blocks, aad_tail) = aad.as_chunks::<BLOCK_SIZE>();
  for block in aad_blocks {
    aesni.update((&mut s0, &mut s1, &mut s2, &mut s3, &mut s4, &mut s5), load(block));
  }
  if !aad_tail.is_empty() {
    let mut pad = [0u8; BLOCK_SIZE];
    let (pad_tail, _) = pad.split_at_mut(aad_tail.len());
    pad_tail.copy_from_slice(aad_tail);
    aesni.update((&mut s0, &mut s1, &mut s2, &mut s3, &mut s4, &mut s5), load(&pad));
  }

  let msg_len = payload.len();
  let three_input = has_avx512vl();
  payload.transform_blocks(
    #[inline(always)]
    |input, used| {
      let data = load(&input);
      let transformed = if three_input {
        // SAFETY: `three_input` holds only on a CPU with AVX-512F and AVX-512VL.
        unsafe { xor_keystream_avx512vl(data, s1, s2, s3, s4, s5) }
      } else {
        _mm_xor_si128(data, keystream(s1, s2, s3, s4, s5))
      };
      let mut output = [0; BLOCK_SIZE];
      store(transformed, &mut output);
      let plain = if OPEN && used != BLOCK_SIZE {
        output[used..].fill(0);
        load(&output)
      } else if OPEN {
        transformed
      } else {
        data
      };
      aesni.update((&mut s0, &mut s1, &mut s2, &mut s3, &mut s4, &mut s5), plain);
      output
    },
  );

  let ad_bits = (aad.len() as u64).strict_mul(8);
  let msg_bits = (msg_len as u64).strict_mul(8);
  let len_block = _mm_set_epi64x(
    i64::from_ne_bytes(msg_bits.to_ne_bytes()),
    i64::from_ne_bytes(ad_bits.to_ne_bytes()),
  );
  let t = _mm_xor_si128(s3, len_block);
  for _ in 0..7 {
    aesni.update((&mut s0, &mut s1, &mut s2, &mut s3, &mut s4, &mut s5), t);
  }
  let tag_vec = _mm_xor_si128(
    _mm_xor_si128(_mm_xor_si128(s0, s1), _mm_xor_si128(s2, s3)),
    _mm_xor_si128(s4, s5),
  );
  let mut tag = [0u8; TAG_SIZE];
  store(tag_vec, &mut tag);
  tag
}
