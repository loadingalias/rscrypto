use core::arch::aarch64::*;

use super::{Aegis256Tag, Backend, Block, KEY_SIZE, NONCE_SIZE, Payload};

/// AES-CE and NEON.
struct Ce(());

impl Backend for Ce {
  type Vector = uint8x16_t;

  #[inline(always)]
  fn load(&self, block: &Block) -> uint8x16_t {
    // SAFETY: `Ce` proves NEON, and `block` provides 16 initialized bytes for this unaligned load.
    unsafe { vld1q_u8(block.as_ptr()) }
  }

  #[inline(always)]
  fn store(&self, vector: uint8x16_t) -> Block {
    let mut block = [0; 16];
    // SAFETY: `Ce` proves NEON, and `block` provides 16 writable bytes for this unaligned store.
    unsafe { vst1q_u8(block.as_mut_ptr(), vector) };
    block
  }

  #[inline(always)]
  fn xor(&self, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
    // SAFETY: `Ce` proves NEON.
    unsafe { veorq_u8(a, b) }
  }

  #[inline(always)]
  fn transform(&self, &[_, s1, s2, s3, s4, s5]: &[uint8x16_t; 6], data: uint8x16_t) -> uint8x16_t {
    // SAFETY: `Ce` proves NEON.
    unsafe { veorq_u8(data, veorq_u8(veorq_u8(s1, s4), veorq_u8(s5, vandq_u8(s2, s3)))) }
  }

  #[inline(always)]
  fn update(&self, state: &mut [uint8x16_t; 6], message: uint8x16_t) {
    let round = |block, key| {
      // SAFETY: `Ce` proves AES-CE and NEON.
      unsafe {
        let zero = vdupq_n_u8(0);
        // AESE adds its round key before SubBytes, so the zero can be either operand. AESE writes its
        // first operand. Apple cores take the state there. Other cores take the zero there, which keeps
        // the old state word for the next round.
        let sub = cfg_select! {
          target_vendor = "apple" => vaeseq_u8(block, zero),
          _ => vaeseq_u8(zero, block),
        };
        veorq_u8(vaesmcq_u8(sub), key)
      }
    };
    let [s0, s1, s2, s3, s4, s5] = *state;
    *state = [
      self.xor(round(s5, s0), message),
      round(s0, s1),
      round(s1, s2),
      round(s2, s3),
      round(s3, s4),
      round(s4, s5),
    ];
  }
}

/// # Safety
///
/// The CPU must support `aes` and `neon`.
#[target_feature(enable = "aes,neon")]
pub(super) unsafe fn crypt<const OPEN: bool>(
  key: &[u8; KEY_SIZE],
  nonce: &[u8; NONCE_SIZE],
  aad: &[u8],
  payload: Payload<'_>,
) -> Aegis256Tag {
  super::crypt::<_, OPEN>(&Ce(()), key, nonce, aad, payload)
}
