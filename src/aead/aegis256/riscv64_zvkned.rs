use core::arch::asm;

use super::{Aegis256Tag, Backend, Block, KEY_SIZE, NONCE_SIZE, Payload, Portable};

/// Single AES round via Zvkned: SubBytes + ShiftRows + MixColumns + AddRoundKey.
#[target_feature(enable = "v", enable = "zvkned")]
#[inline]
/// # Safety
///
/// Caller must ensure the CPU supports the RISC-V `v` and `zvkned`
/// extensions.
unsafe fn aes_round(block: &Block, round_key: &Block) -> Block {
  let mut out = [0u8; 16];

  // SAFETY: caller guarantees the RISC-V vector AES extension is available.
  unsafe {
    asm!(
      "vsetivli zero, 4, e32, m1, ta, ma",
      "vle32.v v1, ({block})",
      "vle32.v v2, ({rk})",
      "vaesem.vs v1, v2",
      "vse32.v v1, ({out})",
      block = in(reg) block.as_ptr(),
      rk = in(reg) round_key.as_ptr(),
      out = in(reg) out.as_mut_ptr(),
      out("v1") _,
      out("v2") _,
      options(nostack),
    );
  }

  out
}

/// Vector AES. Each block is in memory between two rounds.
struct Zvkned(());

impl Backend for Zvkned {
  type Vector = Block;

  #[inline(always)]
  fn load(&self, block: &Block) -> Block {
    *block
  }

  #[inline(always)]
  fn store(&self, vector: Block) -> Block {
    vector
  }

  #[inline(always)]
  fn xor(&self, a: Block, b: Block) -> Block {
    Portable.xor(a, b)
  }

  #[inline(always)]
  fn transform(&self, state: &[Block; 6], data: Block) -> Block {
    Portable.transform(state, data)
  }

  #[inline(always)]
  fn update(&self, state: &mut [Block; 6], message: Block) {
    let [s0, s1, s2, s3, s4, s5] = &*state;
    // SAFETY: `Zvkned` proves `v` and `zvkned`.
    *state = unsafe {
      [
        self.xor(aes_round(s5, s0), message),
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
/// The CPU must support `v` and `zvkned`.
#[target_feature(enable = "v,zvkned")]
pub(super) unsafe fn crypt<const OPEN: bool>(
  key: &[u8; KEY_SIZE],
  nonce: &[u8; NONCE_SIZE],
  aad: &[u8],
  payload: Payload<'_>,
) -> Aegis256Tag {
  super::crypt::<_, OPEN>(&Zvkned(()), key, nonce, aad, payload)
}
