crate::aead::rv64_aes_wrappers!("zkne": aes64es(rs1, rs2), aes64esm(rs1, rs2), aes64ks2(rs1, rs2));
#[cfg(feature = "aes-gcm")]
crate::aead::rv64_aes_wrappers!("zknd": aes64ds(rs1, rs2), aes64dsm(rs1, rs2), aes64im(rs1));

/// AES round keys stored as `N` pairs of 64-bit halves for scalar AES: 11 for AES-128 and 15 for
/// AES-256.
///
/// Each round key is split into the two register halves that [`load_halves`]
/// describes.
#[repr(C, align(16))]
pub(super) struct RvScalarRoundKeys<const N: usize> {
  rk: [(u64, u64); N],
}

impl<const N: usize> RvScalarRoundKeys<N> {
  /// The storage that a key expansion fills.
  pub(super) const ZERO: Self = Self { rk: [(0, 0); N] };
}

impl<const N: usize> Drop for RvScalarRoundKeys<N> {
  fn drop(&mut self) {
    // SAFETY: [(u64, u64); N] is layout-compatible with [u8; N * 16].
    let bytes = unsafe { core::slice::from_raw_parts_mut(self.rk.as_mut_ptr().cast::<u8>(), N.strict_mul(16)) };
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

/// Expand an AES-128 (`N` = 11) or AES-256 (`N` = 15) key into its round keys (FIPS 197 section 5.2).
///
/// With a key of `p` blocks, round key `j` follows round key `j - p`. When `p` divides `j`, `t` takes
/// RotWord and a round constant; otherwise it takes SubWord alone (`aes64ks1i` with 10). Zkne and Zknd
/// both define the instructions.
#[inline(always)]
fn expand_round_keys<const N: usize>(key: &[u8]) -> [(u64, u64); N] {
  // A key of `p` blocks has `4p + 6` rounds.
  let period = N.strict_sub(7).strict_div(4);
  let mut rk = [(0, 0); N];
  for (round_key, block) in rk.iter_mut().zip(key.as_chunks::<16>().0) {
    *round_key = load_halves(block);
  }
  for j in period..N {
    let last = rk[j.strict_sub(1)].1;
    let t = if j.strict_rem(period) == 0 {
      // `aes64ks1i` takes its round constant as an immediate. The first constant is 1, and the
      // difference to constant `j / p - 1` goes to both words.
      let constant = super::fixslice64::ROUND_CONSTANTS[j.strict_div(period).strict_sub(1)] ^ 1;
      aes64ks1i::<0>(last) ^ u64::from(constant).strict_mul(0x1_0000_0001)
    } else {
      aes64ks1i::<10>(last)
    };
    rk[j] = next_round_key(t, rk[j.strict_sub(period)]);
  }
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

/// Encrypt a single 16-byte block using AES with scalar RV64 AES.
///
/// The scalar AES instructions transform one 64-bit half of the AES state at
/// a time. The second instruction for each round reverses the source register
/// order, exactly as described in the RISC-V scalar crypto specification.
///
/// # Safety
/// Caller must ensure the CPU supports Zkne.
#[target_feature(enable = "zkne")]
pub(super) unsafe fn encrypt_block<const N: usize>(keys: &RvScalarRoundKeys<N>, block: &mut [u8; 16]) {
  let (mut lo, mut hi) = load_halves(block);

  let (rk0_lo, rk0_hi) = keys.rk[0];
  lo ^= rk0_lo;
  hi ^= rk0_hi;

  let mut round = 1usize;
  while round < N.strict_sub(1) {
    let next_lo = aes64esm(lo, hi);
    let next_hi = aes64esm(hi, lo);
    let (rk_lo, rk_hi) = keys.rk[round];
    lo = next_lo ^ rk_lo;
    hi = next_hi ^ rk_hi;
    round = round.strict_add(1);
  }

  let next_lo = aes64es(lo, hi);
  let next_hi = aes64es(hi, lo);
  let (rk_lo, rk_hi) = keys.rk[N.strict_sub(1)];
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

/// Encrypt four independent 16-byte blocks using AES with scalar RV64 AES.
///
/// # Safety
/// Caller must ensure the CPU supports Zkne.
#[target_feature(enable = "zkne")]
pub(super) unsafe fn encrypt_4blocks<const N: usize>(keys: &RvScalarRoundKeys<N>, blocks: &mut [[u8; 16]; 4]) {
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
  if N == 15 {
    state = round4(state, aes64esm, rk[9]);
    state = round4(state, aes64esm, rk[10]);
    state = round4(state, aes64esm, rk[11]);
    state = round4(state, aes64esm, rk[12]);
  }
  state = round4(state, aes64esm, rk[N.strict_sub(2)]);
  store4(blocks, round4(state, aes64es, rk[N.strict_sub(1)]));
}

/// Expand an AES-128 (`N` = 11) or AES-256 (`N` = 15) key into the scalar encryption schedule.
///
/// # Safety
/// Caller must ensure the CPU supports Zkne.
#[target_feature(enable = "zkne")]
pub(super) unsafe fn expand_key<const N: usize>(key: &[u8]) -> RvScalarRoundKeys<N> {
  RvScalarRoundKeys {
    rk: expand_round_keys(key),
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
pub(super) unsafe fn expand_decrypt_key_128(key: &[u8; 16]) -> RvScalarRoundKeys<11> {
  let mut rk = expand_round_keys::<11>(key);
  rk.reverse();
  for (lo, hi) in &mut rk[1..10] {
    *lo = aes64im(*lo);
    *hi = aes64im(*hi);
  }
  RvScalarRoundKeys { rk }
}

/// Decrypt a single 16-byte block using AES-128 with scalar RV64 AES.
///
/// # Safety
/// Caller must ensure the CPU supports Zknd, and `keys` must come from
/// [`expand_decrypt_key_128`].
#[cfg(feature = "aes-gcm")]
#[target_feature(enable = "zknd")]
pub(super) unsafe fn decrypt_block_128(keys: &RvScalarRoundKeys<11>, block: &mut [u8; 16]) {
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
