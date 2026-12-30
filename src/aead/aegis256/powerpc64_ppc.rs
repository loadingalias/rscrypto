use core::{
  arch::asm,
  simd::{ToBytes, i64x2, u8x16},
};

use super::{Aegis256Tag, Backend, Block, KEY_SIZE, NONCE_SIZE, Payload};

/// Single AES round: vcipher(state, round_key).
///
/// vcipher computes ShiftRows → SubBytes → MixColumns → XOR(round_key),
/// matching x86 AESENC / aarch64 AESE+AESMC+EOR semantics.
#[target_feature(enable = "altivec,vsx,power8-vector,power8-crypto")]
#[inline]
/// # Safety
///
/// Caller must ensure POWER8 vector crypto support is available.
unsafe fn aes_round(block: i64x2, round_key: i64x2) -> i64x2 {
  let out: i64x2;
  // SAFETY: the caller guarantees POWER8 vector crypto support. `vcipher` reads only its register
  // operands and writes only `out`, so the block is `pure`: LLVM may schedule it with the
  // surrounding state XORs instead of keeping every round in program order.
  unsafe {
    asm!(
      "vcipher {out}, {block}, {rk}",
      out = lateout(vreg) out,
      block = in(vreg) block,
      rk = in(vreg) round_key,
      options(nomem, nostack, pure),
    )
  };
  out
}

/// POWER8 vector crypto.
struct Power8(());

impl Backend for Power8 {
  type Vector = i64x2;

  // Both reversals stay in the vector registers. A load through general registers put the
  // decrypted block, and with it the state chain, through two register-file transfers.
  #[inline(always)]
  fn load(&self, block: &Block) -> i64x2 {
    i64x2::from_ne_bytes(u8x16::from_array(*block).reverse())
  }

  #[inline(always)]
  fn store(&self, vector: i64x2) -> Block {
    vector.to_ne_bytes().reverse().to_array()
  }

  #[inline(always)]
  fn xor(&self, a: i64x2, b: i64x2) -> i64x2 {
    a ^ b
  }

  #[inline(always)]
  fn transform(&self, &[_, s1, s2, s3, s4, s5]: &[i64x2; 6], data: i64x2) -> i64x2 {
    data ^ (s1 ^ s4) ^ (s5 ^ (s2 & s3))
  }

  #[inline(always)]
  fn update(&self, state: &mut [i64x2; 6], message: i64x2) {
    let [s0, s1, s2, s3, s4, s5] = *state;
    // SAFETY: `Power8` proves POWER8 vector crypto.
    *state = unsafe {
      [
        aes_round(s5, s0) ^ message,
        aes_round(s0, s1),
        aes_round(s1, s2),
        aes_round(s2, s3),
        aes_round(s3, s4),
        aes_round(s4, s5),
      ]
    };
  }
}

/// # Safety
///
/// The CPU must support POWER8 vector crypto.
#[target_feature(enable = "altivec,vsx,power8-vector,power8-crypto")]
pub(super) unsafe fn crypt<const OPEN: bool>(
  key: &[u8; KEY_SIZE],
  nonce: &[u8; NONCE_SIZE],
  aad: &[u8],
  payload: Payload<'_>,
) -> Aegis256Tag {
  super::crypt::<_, OPEN>(&Power8(()), key, nonce, aad, payload)
}
