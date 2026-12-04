crate::aead::rv64_aes_wrappers!("zkne": aes64es(rs1, rs2), aes64esm(rs1, rs2), aes64ks2(rs1, rs2));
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

/// SubWord of the last word of `rs1`, with RotWord and round constant `RNUM` when `RNUM` is below
/// 10, in both words of the result (`aes64ks1i`).
///
/// Zkne and Zknd both define `aes64ks1i` and `aes64ks2`, so the encryption and decryption schedules
/// share them.
#[inline(always)]
fn aes64ks1i<const RNUM: u32>(rs1: u64) -> u64 {
  let out: u64;
  // SAFETY: only the key schedules of this module call the wrapper, after dispatch establishes Zkne or
  // Zknd. The instruction reads and writes registers, and it touches no memory, stack, or flags.
  unsafe {
    core::arch::asm!(
      ".option push",
      ".option arch, +zkne",
      "aes64ks1i {out}, {rs1}, {rnum}",
      ".option pop",
      out = lateout(reg) out,
      rs1 = in(reg) rs1,
      rnum = const RNUM,
      options(pure, nomem, nostack, preserves_flags),
    );
  }
  out
}

/// The round key that follows `previous`: `previous ^ t` word by word, with the prefix XOR that the
/// key schedule of FIPS 197 section 5.2 forms. `t` comes from [`aes64ks1i`].
#[inline(always)]
fn next_round_key(t: u64, (lo, hi): (u64, u64)) -> (u64, u64) {
  let lo = aes64ks2(t, lo);
  (lo, aes64ks2(lo, hi))
}

/// Expand an AES-256 key into the scalar schedule (FIPS 197 section 5.2).
///
/// Round key `i` follows round key `i - 2`. For even `i`, `t` takes RotWord and round constant
/// `i / 2 - 1`; for odd `i`, it takes SubWord alone (`aes64ks1i` with 10).
///
/// # Safety
/// Caller must ensure the CPU supports Zkne.
#[target_feature(enable = "zkne")]
pub(super) unsafe fn expand_key(key: &[u8; 32]) -> RvScalarRoundKeys {
  let (first, second) = key.split_at(16);
  let mut rk = [(0, 0); 15];
  rk[0] = load_halves(first.try_into().expect("16-byte half"));
  rk[1] = load_halves(second.try_into().expect("16-byte half"));
  rk[2] = next_round_key(aes64ks1i::<0>(rk[1].1), rk[0]);
  rk[3] = next_round_key(aes64ks1i::<10>(rk[2].1), rk[1]);
  rk[4] = next_round_key(aes64ks1i::<1>(rk[3].1), rk[2]);
  rk[5] = next_round_key(aes64ks1i::<10>(rk[4].1), rk[3]);
  rk[6] = next_round_key(aes64ks1i::<2>(rk[5].1), rk[4]);
  rk[7] = next_round_key(aes64ks1i::<10>(rk[6].1), rk[5]);
  rk[8] = next_round_key(aes64ks1i::<3>(rk[7].1), rk[6]);
  rk[9] = next_round_key(aes64ks1i::<10>(rk[8].1), rk[7]);
  rk[10] = next_round_key(aes64ks1i::<4>(rk[9].1), rk[8]);
  rk[11] = next_round_key(aes64ks1i::<10>(rk[10].1), rk[9]);
  rk[12] = next_round_key(aes64ks1i::<5>(rk[11].1), rk[10]);
  rk[13] = next_round_key(aes64ks1i::<10>(rk[12].1), rk[11]);
  rk[14] = next_round_key(aes64ks1i::<6>(rk[13].1), rk[12]);
  RvScalarRoundKeys { rk }
}

/// Expand an AES-128 key into its 11 round keys: round key `i` takes RotWord and round constant
/// `i - 1` (FIPS 197 section 5.2). Zkne and Zknd both define the instructions.
#[inline(always)]
fn expand_round_keys_128(key: &[u8; 16]) -> [(u64, u64); 11] {
  let mut rk = [(0, 0); 11];
  rk[0] = load_halves(key);
  rk[1] = next_round_key(aes64ks1i::<0>(rk[0].1), rk[0]);
  rk[2] = next_round_key(aes64ks1i::<1>(rk[1].1), rk[1]);
  rk[3] = next_round_key(aes64ks1i::<2>(rk[2].1), rk[2]);
  rk[4] = next_round_key(aes64ks1i::<3>(rk[3].1), rk[3]);
  rk[5] = next_round_key(aes64ks1i::<4>(rk[4].1), rk[4]);
  rk[6] = next_round_key(aes64ks1i::<5>(rk[5].1), rk[5]);
  rk[7] = next_round_key(aes64ks1i::<6>(rk[6].1), rk[6]);
  rk[8] = next_round_key(aes64ks1i::<7>(rk[7].1), rk[7]);
  rk[9] = next_round_key(aes64ks1i::<8>(rk[8].1), rk[8]);
  rk[10] = next_round_key(aes64ks1i::<9>(rk[9].1), rk[9]);
  rk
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

/// Expand an AES-128 key into the scalar encryption schedule.
///
/// # Safety
/// Caller must ensure the CPU supports Zkne.
#[target_feature(enable = "zkne")]
pub(super) unsafe fn expand_key_128(key: &[u8; 16]) -> RvScalar128RoundKeys {
  RvScalar128RoundKeys {
    rk: expand_round_keys_128(key),
  }
}

/// Expand an AES-128 key into the equivalent inverse cipher schedule (FIPS 197 section 5.3.5)
/// for Zknd.
///
/// The schedule is the encryption schedule reversed, with `aes64im` (InvMixColumns) applied to the
/// nine middle round keys, because `aes64dsm` applies InvMixColumns before the key is added.
///
/// # Safety
/// Caller must ensure the CPU supports Zknd.
#[cfg(feature = "aes-gcm")]
#[target_feature(enable = "zknd")]
pub(super) unsafe fn expand_decrypt_key_128(key: &[u8; 16]) -> RvScalar128RoundKeys {
  let mut rk = expand_round_keys_128(key);
  rk.reverse();
  for (lo, hi) in &mut rk[1..10] {
    *lo = aes64im(*lo);
    *hi = aes64im(*hi);
  }
  RvScalar128RoundKeys { rk }
}

/// Decrypt a single 16-byte block using AES-128 with scalar RV64 AES.
///
/// # Safety
/// Caller must ensure the CPU supports Zknd, and `keys` must come from
/// [`expand_decrypt_key_128`].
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
