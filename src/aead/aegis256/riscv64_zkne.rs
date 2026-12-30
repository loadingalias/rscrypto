use super::{Aegis256Tag, Backend, Block, KEY_SIZE, NONCE_SIZE, Payload};

crate::aead::rv64_aes_wrappers!("zkne": aes64esm(rs1, rs2));

/// Scalar AES. A block is in the two registers of the RV64 AES instructions.
///
/// Each register holds eight state bytes in little-endian order. The ratified scalar crypto
/// specification (v1.0.1) defines `aes64esm` by the Sail model, in which
/// `aes_rv64_shiftrows_fwd` selects state byte `i` of a register as
/// `getbyte(x, i) = x[8i+7..8i]` (sail-riscv `model/extensions/K/types_kext.sail`).
struct Zkne(());

/// One AES round.
#[inline(always)]
fn aes_round([lo, hi]: [u64; 2], [key_lo, key_hi]: [u64; 2]) -> [u64; 2] {
  [aes64esm(lo, hi) ^ key_lo, aes64esm(hi, lo) ^ key_hi]
}

impl Backend for Zkne {
  type Vector = [u64; 2];

  #[inline(always)]
  fn load(&self, block: &Block) -> [u64; 2] {
    let halves = block.as_chunks().0;
    [u64::from_le_bytes(halves[0]), u64::from_le_bytes(halves[1])]
  }

  #[inline(always)]
  fn store(&self, [lo, hi]: [u64; 2]) -> Block {
    ((u128::from(hi) << 64) | u128::from(lo)).to_le_bytes()
  }

  #[inline(always)]
  fn xor(&self, a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
    [a[0] ^ b[0], a[1] ^ b[1]]
  }

  #[inline(always)]
  fn transform(&self, [_, s1, s2, s3, s4, s5]: &[[u64; 2]; 6], data: [u64; 2]) -> [u64; 2] {
    core::array::from_fn(|i| data[i] ^ s1[i] ^ s4[i] ^ s5[i] ^ (s2[i] & s3[i]))
  }

  #[inline(always)]
  fn update(&self, state: &mut [[u64; 2]; 6], message: [u64; 2]) {
    let [s0, s1, s2, s3, s4, s5] = *state;
    *state = [
      self.xor(aes_round(s5, s0), message),
      aes_round(s0, s1),
      aes_round(s1, s2),
      aes_round(s2, s3),
      aes_round(s3, s4),
      aes_round(s4, s5),
    ];
  }
}

/// # Safety
///
/// The CPU must support `zkne`.
#[target_feature(enable = "zkne")]
pub(super) unsafe fn crypt<const OPEN: bool>(
  key: &[u8; KEY_SIZE],
  nonce: &[u8; NONCE_SIZE],
  aad: &[u8],
  payload: Payload<'_>,
) -> Aegis256Tag {
  super::crypt::<_, OPEN>(&Zkne(()), key, nonce, aad, payload)
}
