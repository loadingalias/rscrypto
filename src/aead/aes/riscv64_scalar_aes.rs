crate::aead::rv64_aes_wrappers!("zkne": aes64es(rs1, rs2), aes64esm(rs1, rs2));
#[cfg(feature = "aes-gcm")]
crate::aead::rv64_aes_wrappers!("zknd": aes64ds(rs1, rs2), aes64dsm(rs1, rs2), aes64im(rs1));

/// AES-256 round keys stored as 15 pairs of 64-bit halves for scalar AES.
///
/// Each round key is split into the two register halves that [`load_halves`]
/// describes.
#[repr(C, align(64))]
pub(super) struct RvScalarRoundKeys {
  rk: [(u64, u64); 15],
}

impl RvScalarRoundKeys {
  /// Zeroize all round keys via volatile writes.
  pub(super) fn zeroize(&mut self) {
    // SAFETY: [(u64, u64); 15] is layout-compatible with [u8; 240].
    let bytes = unsafe { core::slice::from_raw_parts_mut(self.rk.as_mut_ptr().cast::<u8>(), 15usize.strict_mul(16)) };
    crate::traits::ct::zeroize(bytes);
  }
}

/// Convert portable round keys (60 × big-endian u32) to scalar-Zkne format.
pub(super) fn from_portable(rk: &[u32; 60]) -> RvScalarRoundKeys {
  let mut keys = [(0u64, 0u64); 15];
  for (key, words) in keys.iter_mut().zip(rk.as_chunks::<4>().0) {
    *key = round_key_halves(words);
  }
  RvScalarRoundKeys { rk: keys }
}

/// Split one round key of the portable schedule into the registers that [`load_halves`] describes.
///
/// Word `w` holds round-key bytes `4w..4w + 4`, most significant first (FIPS 197). The halves come
/// from the words in registers, so no byte copy of the round key exists.
#[inline(always)]
fn round_key_halves(words: &[u32; 4]) -> (u64, u64) {
  let half = |first: u32, second: u32| u64::from(first.swap_bytes()) | (u64::from(second.swap_bytes()) << 32);
  (half(words[0], words[1]), half(words[2], words[3]))
}

/// Split an AES state or round key into the two registers of the RV64 AES instructions.
///
/// Each register holds eight state bytes in little-endian order: bytes 0..8 form the low register
/// and bytes 8..16 the high one. The ratified scalar crypto specification (v1.0.1) defines
/// `aes64es` and its siblings by the Sail model, in which `aes_rv64_shiftrows_fwd` selects state
/// byte `i` of a register as `getbyte(x, i) = x[8i+7..8i]` (sail-riscv
/// `model/extensions/K/types_kext.sail`).
#[inline(always)]
fn load_halves(block: &[u8; 16]) -> (u64, u64) {
  let (lo, hi) = block.split_at(8);
  (
    u64::from_le_bytes(lo.try_into().expect("eight-byte half")),
    u64::from_le_bytes(hi.try_into().expect("eight-byte half")),
  )
}

/// Inverse of [`load_halves`].
#[inline(always)]
fn store_halves(block: &mut [u8; 16], lo: u64, hi: u64) {
  block[0..8].copy_from_slice(&lo.to_le_bytes());
  block[8..16].copy_from_slice(&hi.to_le_bytes());
}

/// Encrypt a single 16-byte block using AES-256 with scalar RV64 AES.
///
/// The scalar AES instructions transform one 64-bit half of the AES state at
/// a time. The second instruction for each round reverses the source register
/// order, exactly as described in the RISC-V scalar crypto specification.
///
/// # Safety
/// Caller must ensure the CPU supports Zkne.
#[target_feature(enable = "zkne")]
pub(super) unsafe fn encrypt_block(keys: &RvScalarRoundKeys, block: &mut [u8; 16]) {
  let (mut lo, mut hi) = load_halves(block);

  let (rk0_lo, rk0_hi) = keys.rk[0];
  lo ^= rk0_lo;
  hi ^= rk0_hi;

  let mut round = 1usize;
  while round < 14 {
    let next_lo = aes64esm(lo, hi);
    let next_hi = aes64esm(hi, lo);
    let (rk_lo, rk_hi) = keys.rk[round];
    lo = next_lo ^ rk_lo;
    hi = next_hi ^ rk_hi;
    round = round.strict_add(1);
  }

  let next_lo = aes64es(lo, hi);
  let next_hi = aes64es(hi, lo);
  let (rk_lo, rk_hi) = keys.rk[14];
  lo = next_lo ^ rk_lo;
  hi = next_hi ^ rk_hi;

  store_halves(block, lo, hi);
}

/// Load four blocks as `[lo0, hi0, lo1, hi1, ..]` and add the first round key.
#[inline(always)]
fn load4(blocks: &[[u8; 16]; 4], (rk_lo, rk_hi): (u64, u64)) -> [u64; 8] {
  let mut state = [0u64; 8];
  for (pair, block) in state.as_chunks_mut::<2>().0.iter_mut().zip(blocks) {
    let (lo, hi) = load_halves(block);
    *pair = [lo ^ rk_lo, hi ^ rk_hi];
  }
  state
}

/// Apply one round instruction to both halves of four blocks, then add the round key.
///
/// The kernels write their rounds out: LLVM costs each `asm!` statement as a call, so it does not
/// unroll a loop of four-block rounds.
#[inline(always)]
fn round4(state: [u64; 8], round: impl Fn(u64, u64) -> u64, (rk_lo, rk_hi): (u64, u64)) -> [u64; 8] {
  [
    round(state[0], state[1]) ^ rk_lo,
    round(state[1], state[0]) ^ rk_hi,
    round(state[2], state[3]) ^ rk_lo,
    round(state[3], state[2]) ^ rk_hi,
    round(state[4], state[5]) ^ rk_lo,
    round(state[5], state[4]) ^ rk_hi,
    round(state[6], state[7]) ^ rk_lo,
    round(state[7], state[6]) ^ rk_hi,
  ]
}

/// Inverse of [`load4`], after the last round.
#[inline(always)]
fn store4(blocks: &mut [[u8; 16]; 4], state: [u64; 8]) {
  for (block, pair) in blocks.iter_mut().zip(state.as_chunks::<2>().0) {
    store_halves(block, pair[0], pair[1]);
  }
}

/// Encrypt four independent 16-byte blocks using AES-256 with scalar RV64 AES.
///
/// # Safety
/// Caller must ensure the CPU supports Zkne.
#[target_feature(enable = "zkne")]
pub(super) unsafe fn encrypt_4blocks(keys: &RvScalarRoundKeys, blocks: &mut [[u8; 16]; 4]) {
  let rk = &keys.rk;
  let mut state = load4(blocks, rk[0]);
  state = round4(state, aes64esm, rk[1]);
  state = round4(state, aes64esm, rk[2]);
  state = round4(state, aes64esm, rk[3]);
  state = round4(state, aes64esm, rk[4]);
  state = round4(state, aes64esm, rk[5]);
  state = round4(state, aes64esm, rk[6]);
  state = round4(state, aes64esm, rk[7]);
  state = round4(state, aes64esm, rk[8]);
  state = round4(state, aes64esm, rk[9]);
  state = round4(state, aes64esm, rk[10]);
  state = round4(state, aes64esm, rk[11]);
  state = round4(state, aes64esm, rk[12]);
  state = round4(state, aes64esm, rk[13]);
  store4(blocks, round4(state, aes64es, rk[14]));
}

// AES-128 (11 round keys, 10 rounds)

/// AES-128 round keys stored as 11 pairs of 64-bit halves for scalar AES.
#[repr(C, align(64))]
pub(super) struct RvScalar128RoundKeys {
  rk: [(u64, u64); 11],
}

impl RvScalar128RoundKeys {
  /// Zeroize all round keys via volatile writes.
  pub(super) fn zeroize(&mut self) {
    // SAFETY: [(u64, u64); 11] is layout-compatible with [u8; 176].
    let bytes = unsafe { core::slice::from_raw_parts_mut(self.rk.as_mut_ptr().cast::<u8>(), 11usize.strict_mul(16)) };
    crate::traits::ct::zeroize(bytes);
  }
}

/// Convert portable round keys (44 × big-endian u32) to scalar-Zkne format.
pub(super) fn from_portable_128(rk: &[u32; 44]) -> RvScalar128RoundKeys {
  let mut keys = [(0u64, 0u64); 11];
  for (key, words) in keys.iter_mut().zip(rk.as_chunks::<4>().0) {
    *key = round_key_halves(words);
  }
  RvScalar128RoundKeys { rk: keys }
}

/// Convert the portable AES-128 schedule into the equivalent inverse cipher schedule
/// (FIPS 197 section 5.3.5) for Zknd.
///
/// The schedule is the encryption schedule reversed, with `aes64im` (InvMixColumns) applied to the
/// nine middle round keys, because `aes64dsm` applies InvMixColumns before the key is added.
///
/// # Safety
/// Caller must ensure the CPU supports Zknd.
#[cfg(feature = "aes-gcm")]
#[target_feature(enable = "zknd")]
pub(super) unsafe fn decrypt_keys_from_portable_128(rk: &[u32; 44]) -> RvScalar128RoundKeys {
  let mut keys = [(0u64, 0u64); 11];
  for (round, (key, words)) in keys.iter_mut().zip(rk.as_chunks::<4>().0.iter().rev()).enumerate() {
    let (lo, hi) = round_key_halves(words);
    *key = if round == 0 || round == 10 {
      (lo, hi)
    } else {
      (aes64im(lo), aes64im(hi))
    };
  }
  RvScalar128RoundKeys { rk: keys }
}

/// Decrypt a single 16-byte block using AES-128 with scalar RV64 AES.
///
/// # Safety
/// Caller must ensure the CPU supports Zknd, and `keys` must come from
/// [`decrypt_keys_from_portable_128`].
#[cfg(feature = "aes-gcm")]
#[target_feature(enable = "zknd")]
pub(super) unsafe fn decrypt_block_128(keys: &RvScalar128RoundKeys, block: &mut [u8; 16]) {
  let (mut lo, mut hi) = load_halves(block);

  let (rk0_lo, rk0_hi) = keys.rk[0];
  lo ^= rk0_lo;
  hi ^= rk0_hi;

  let mut round = 1usize;
  while round < 10 {
    let next_lo = aes64dsm(lo, hi);
    let next_hi = aes64dsm(hi, lo);
    let (rk_lo, rk_hi) = keys.rk[round];
    lo = next_lo ^ rk_lo;
    hi = next_hi ^ rk_hi;
    round = round.strict_add(1);
  }

  let next_lo = aes64ds(lo, hi);
  let next_hi = aes64ds(hi, lo);
  let (rk_lo, rk_hi) = keys.rk[10];
  store_halves(block, next_lo ^ rk_lo, next_hi ^ rk_hi);
}

/// Encrypt a single 16-byte block using AES-128 with scalar RV64 AES.
///
/// # Safety
/// Caller must ensure the CPU supports Zkne.
#[target_feature(enable = "zkne")]
pub(super) unsafe fn encrypt_block_128(keys: &RvScalar128RoundKeys, block: &mut [u8; 16]) {
  let (mut lo, mut hi) = load_halves(block);

  let (rk0_lo, rk0_hi) = keys.rk[0];
  lo ^= rk0_lo;
  hi ^= rk0_hi;

  let mut round = 1usize;
  while round < 10 {
    let next_lo = aes64esm(lo, hi);
    let next_hi = aes64esm(hi, lo);
    let (rk_lo, rk_hi) = keys.rk[round];
    lo = next_lo ^ rk_lo;
    hi = next_hi ^ rk_hi;
    round = round.strict_add(1);
  }

  let next_lo = aes64es(lo, hi);
  let next_hi = aes64es(hi, lo);
  let (rk_lo, rk_hi) = keys.rk[10];
  lo = next_lo ^ rk_lo;
  hi = next_hi ^ rk_hi;

  store_halves(block, lo, hi);
}

/// Encrypt four independent 16-byte blocks using AES-128 with scalar RV64 AES.
///
/// # Safety
/// Caller must ensure the CPU supports Zkne.
#[target_feature(enable = "zkne")]
pub(super) unsafe fn encrypt_4blocks_128(keys: &RvScalar128RoundKeys, blocks: &mut [[u8; 16]; 4]) {
  let rk = &keys.rk;
  let mut state = load4(blocks, rk[0]);
  state = round4(state, aes64esm, rk[1]);
  state = round4(state, aes64esm, rk[2]);
  state = round4(state, aes64esm, rk[3]);
  state = round4(state, aes64esm, rk[4]);
  state = round4(state, aes64esm, rk[5]);
  state = round4(state, aes64esm, rk[6]);
  state = round4(state, aes64esm, rk[7]);
  state = round4(state, aes64esm, rk[8]);
  state = round4(state, aes64esm, rk[9]);
  store4(blocks, round4(state, aes64es, rk[10]));
}

#[cfg(test)]
mod tests {
  /// The Sail model reads state byte `i` of a register from bits `8i + 7..8i` (`getbyte` in sail-riscv
  /// `model/extensions/K/types_kext.sail`), so round-key bytes 0..8 are the low register, least
  /// significant first. The words are the FIPS 197 schedule words of round-key bytes 0x00..0x0f.
  #[test]
  fn round_key_halves_place_byte_i_in_bits_8i_upward() {
    let words = [0x0001_0203, 0x0405_0607, 0x0809_0a0b, 0x0c0d_0e0f];
    assert_eq!(
      super::round_key_halves(&words),
      (0x0706_0504_0302_0100, 0x0f0e_0d0c_0b0a_0908)
    );
  }
}
