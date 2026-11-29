//! Table-free 64-bit scalar AES fallback.
//!
//! This is a focused adaptation of the RustCrypto AES 0.8.4 64-bit fixslice
//! backend, reduced to AES-128 and AES-256 encryption over four parallel blocks. The
//! original code is MIT OR Apache-2.0 and derives from Alexandre Adomnicai's
//! fixsliced AES implementation. It is the portable authority on every target, and the backend
//! of every target without AES hardware. It uses only bitwise operations, with no table and no
//! multiplication, and it evaluates the 64 S-boxes of four blocks at once.
//!
//! The AES-128 inverse cipher here is rscrypto's own. It runs plain (not
//! fixsliced) bitsliced rounds and builds InvSubBytes from the forward S-box
//! circuit. [`inv_sub_bytes`] gives the proof.
//!
//! Reference: Adomnicai et al., "Fixslicing AES-like Ciphers",
//! <https://eprint.iacr.org/2020/1123.pdf>.

use super::{BLOCK_SIZE, KEY_SIZE, KEY_SIZE_128};

use crate::aead::aes_fixslice_round::{
  State, bitslice, define_mix_columns, delta_swap_1, inv_bitslice, mix_columns_0, ror, ror_distance, rotate_rows_2,
  shift_rows_1, sub_bytes, sub_bytes_nots,
};

pub(super) struct FixsliceRoundKeys {
  keys: [u64; 120],
}

impl FixsliceRoundKeys {
  /// The storage that [`Self::expand`] fills, for example inside a new allocation.
  pub(super) const ZERO: Self = Self { keys: [0; 120] };

  /// Expand `key` into these round keys in place, as [`Fixslice128RoundKeys::expand`] does.
  #[inline]
  pub(super) fn expand(&mut self, key: &[u8; KEY_SIZE]) {
    aes256_key_schedule(key, &mut self.keys);
  }

  #[inline]
  pub(super) fn zeroize(&mut self) {
    // SAFETY: `[u64; 120]` is contiguous and valid to view as bytes for its
    // exact initialized size.
    crate::traits::ct::zeroize(unsafe {
      core::slice::from_raw_parts_mut(self.keys.as_mut_ptr().cast::<u8>(), self.keys.len().strict_mul(8))
    });
  }
}

/// Bitsliced AES-128 round keys (10 rounds → 11 round keys × 8 u64 per group).
pub(super) struct Fixslice128RoundKeys {
  keys: [u64; 88],
}

impl Fixslice128RoundKeys {
  /// The storage that [`Self::expand`] fills, for example inside a new allocation.
  pub(super) const ZERO: Self = Self { keys: [0; 88] };

  /// Expand `key` into these round keys in place.
  ///
  /// The schedule never moves by value, so no frame below this call holds a copy of it.
  #[inline]
  pub(super) fn expand(&mut self, key: &[u8; KEY_SIZE_128]) {
    aes128_key_schedule(key, &mut self.keys);
  }

  #[inline]
  pub(super) fn zeroize(&mut self) {
    // SAFETY: `[u64; 88]` is contiguous and valid to view as bytes for its
    // exact initialized size.
    crate::traits::ct::zeroize(unsafe {
      core::slice::from_raw_parts_mut(self.keys.as_mut_ptr().cast::<u8>(), self.keys.len().strict_mul(8))
    });
  }
}

#[inline]
pub(super) fn encrypt_block(rkeys: &FixsliceRoundKeys, block: &mut [u8; BLOCK_SIZE]) {
  let mut blocks = [*block; 4];
  encrypt_4blocks(rkeys, &mut blocks);
  *block = blocks[0];
}

#[inline]
pub(super) fn encrypt_4blocks(rkeys: &FixsliceRoundKeys, blocks: &mut [[u8; BLOCK_SIZE]; 4]) {
  let mut state = State::default();
  bitslice(&mut state, &blocks[0], &blocks[1], &blocks[2], &blocks[3]);

  add_round_key(&mut state, &rkeys.keys[..8]);

  let mut rk_off = 8usize;
  loop {
    sub_bytes(&mut state);
    mix_columns_1(&mut state);
    add_round_key(&mut state, &rkeys.keys[rk_off..rk_off.strict_add(8)]);
    rk_off = rk_off.strict_add(8);

    if rk_off == 112 {
      break;
    }

    sub_bytes(&mut state);
    mix_columns_2(&mut state);
    add_round_key(&mut state, &rkeys.keys[rk_off..rk_off.strict_add(8)]);
    rk_off = rk_off.strict_add(8);

    sub_bytes(&mut state);
    mix_columns_3(&mut state);
    add_round_key(&mut state, &rkeys.keys[rk_off..rk_off.strict_add(8)]);
    rk_off = rk_off.strict_add(8);

    sub_bytes(&mut state);
    mix_columns_0(&mut state);
    add_round_key(&mut state, &rkeys.keys[rk_off..rk_off.strict_add(8)]);
    rk_off = rk_off.strict_add(8);
  }

  shift_rows_2(&mut state);
  sub_bytes(&mut state);
  add_round_key(&mut state, &rkeys.keys[112..]);

  *blocks = inv_bitslice(&state);
}

/// Encrypt each block of `blocks` in place, four in each bitsliced call.
#[inline]
pub(super) fn encrypt_blocks(rkeys: &FixsliceRoundKeys, blocks: &mut [[u8; BLOCK_SIZE]]) {
  let (batches, tail) = blocks.as_chunks_mut::<4>();
  for batch in batches {
    encrypt_4blocks(rkeys, batch);
  }
  if !tail.is_empty() {
    let mut last = [[0u8; BLOCK_SIZE]; 4];
    last[..tail.len()].copy_from_slice(tail);
    encrypt_4blocks(rkeys, &mut last);
    tail.copy_from_slice(&last[..tail.len()]);
    crate::traits::ct::zeroize(last.as_flattened_mut());
  }
}

#[inline]
pub(super) fn encrypt_block_128(rkeys: &Fixslice128RoundKeys, block: &mut [u8; BLOCK_SIZE]) {
  let mut blocks = [*block; 4];
  encrypt_4blocks_128(rkeys, &mut blocks);
  *block = blocks[0];
}

#[inline]
pub(super) fn encrypt_4blocks_128(rkeys: &Fixslice128RoundKeys, blocks: &mut [[u8; BLOCK_SIZE]; 4]) {
  let mut state = State::default();
  bitslice(&mut state, &blocks[0], &blocks[1], &blocks[2], &blocks[3]);

  add_round_key(&mut state, &rkeys.keys[..8]);

  let mut rk_off = 8usize;
  loop {
    sub_bytes(&mut state);
    mix_columns_1(&mut state);
    add_round_key(&mut state, &rkeys.keys[rk_off..rk_off.strict_add(8)]);
    rk_off = rk_off.strict_add(8);

    if rk_off == 80 {
      break;
    }

    sub_bytes(&mut state);
    mix_columns_2(&mut state);
    add_round_key(&mut state, &rkeys.keys[rk_off..rk_off.strict_add(8)]);
    rk_off = rk_off.strict_add(8);

    sub_bytes(&mut state);
    mix_columns_3(&mut state);
    add_round_key(&mut state, &rkeys.keys[rk_off..rk_off.strict_add(8)]);
    rk_off = rk_off.strict_add(8);

    sub_bytes(&mut state);
    mix_columns_0(&mut state);
    add_round_key(&mut state, &rkeys.keys[rk_off..rk_off.strict_add(8)]);
    rk_off = rk_off.strict_add(8);
  }

  shift_rows_2(&mut state);
  sub_bytes(&mut state);
  add_round_key(&mut state, &rkeys.keys[80..]);

  *blocks = inv_bitslice(&state);
}

/// Encrypt each block of `blocks` in place, four in each bitsliced call.
#[inline]
pub(super) fn encrypt_blocks_128(rkeys: &Fixslice128RoundKeys, blocks: &mut [[u8; BLOCK_SIZE]]) {
  let (batches, tail) = blocks.as_chunks_mut::<4>();
  for batch in batches {
    encrypt_4blocks_128(rkeys, batch);
  }
  if !tail.is_empty() {
    let mut last = [[0u8; BLOCK_SIZE]; 4];
    last[..tail.len()].copy_from_slice(tail);
    encrypt_4blocks_128(rkeys, &mut last);
    tail.copy_from_slice(&last[..tail.len()]);
    crate::traits::ct::zeroize(last.as_flattened_mut());
  }
}

fn aes128_key_schedule(key: &[u8; KEY_SIZE_128], rkeys: &mut [u64; 88]) {
  aes128_plain_key_schedule(key, rkeys);

  // Fold the cumulative ShiftRows rotation into the keys for rounds whose
  // mix_columns variant in the encrypt loop is non-zero. Pattern mirrors
  // [`aes256_key_schedule`] adapted to AES-128's 10-round count.
  let mut i = 8usize;
  while i < 72 {
    inv_shift_rows_1(&mut rkeys[i..i.strict_add(8)]);
    inv_shift_rows_2(&mut rkeys[i.strict_add(8)..i.strict_add(16)]);
    inv_shift_rows_3(&mut rkeys[i.strict_add(16)..i.strict_add(24)]);
    i = i.strict_add(32);
  }
  inv_shift_rows_1(&mut rkeys[72..80]);

  // Account for the NOTs absorbed by sub_bytes during the schedule above.
  i = 1;
  while i < 11 {
    sub_bytes_nots(&mut rkeys[i.strict_mul(8)..i.strict_mul(8).strict_add(8)]);
    i = i.strict_add(1);
  }
}

/// Write the eleven AES-128 round keys to `rkeys`, each bitsliced in the plain (not fixsliced) layout.
///
/// Each word is written before it is read, so the previous contents of `rkeys` do not matter.
fn aes128_plain_key_schedule(key: &[u8; KEY_SIZE_128], rkeys: &mut [u64; 88]) {
  bitslice(&mut rkeys[..8], key, key, key, key);

  let mut rk_off = 0usize;
  let mut rcon = 0usize;
  while rcon < 10 {
    memshift32(rkeys, rk_off);
    rk_off = rk_off.strict_add(8);

    sub_bytes(&mut rkeys[rk_off..rk_off.strict_add(8)]);
    sub_bytes_nots(&mut rkeys[rk_off..rk_off.strict_add(8)]);

    if rcon < 8 {
      add_round_constant_bit(&mut rkeys[rk_off..rk_off.strict_add(8)], rcon);
    } else if rcon == 8 {
      // RCON byte for round 9 is 0x1b = bits 0, 1, 3, 4.
      add_round_constant_bit(&mut rkeys[rk_off..rk_off.strict_add(8)], 0);
      add_round_constant_bit(&mut rkeys[rk_off..rk_off.strict_add(8)], 1);
      add_round_constant_bit(&mut rkeys[rk_off..rk_off.strict_add(8)], 3);
      add_round_constant_bit(&mut rkeys[rk_off..rk_off.strict_add(8)], 4);
    } else {
      // RCON byte for round 10 is 0x36 = bits 1, 2, 4, 5.
      add_round_constant_bit(&mut rkeys[rk_off..rk_off.strict_add(8)], 1);
      add_round_constant_bit(&mut rkeys[rk_off..rk_off.strict_add(8)], 2);
      add_round_constant_bit(&mut rkeys[rk_off..rk_off.strict_add(8)], 4);
      add_round_constant_bit(&mut rkeys[rk_off..rk_off.strict_add(8)], 5);
    }

    xor_columns(rkeys, rk_off, 8, ror_distance(1, 3));
    rcon = rcon.strict_add(1);
  }
}

/// Bitsliced AES-128 decryption round keys: the plain schedule, used in reverse order.
#[cfg(feature = "aes-gcm")]
pub(super) struct Fixslice128InvRoundKeys {
  keys: [u64; 88],
}

#[cfg(feature = "aes-gcm")]
impl Fixslice128InvRoundKeys {
  /// The storage that [`Self::expand`] fills, for example inside a new allocation.
  pub(super) const ZERO: Self = Self { keys: [0; 88] };

  /// Expand `key` into these round keys in place, as [`Fixslice128RoundKeys::expand`] does.
  #[inline]
  pub(super) fn expand(&mut self, key: &[u8; KEY_SIZE_128]) {
    aes128_plain_key_schedule(key, &mut self.keys);
  }

  #[inline]
  pub(super) fn zeroize(&mut self) {
    // SAFETY: `[u64; 88]` is contiguous and valid to view as bytes for its
    // exact initialized size.
    crate::traits::ct::zeroize(unsafe {
      core::slice::from_raw_parts_mut(self.keys.as_mut_ptr().cast::<u8>(), self.keys.len().strict_mul(8))
    });
  }
}

/// Decrypt one block with the AES-128 inverse cipher (FIPS 197 section 5.3).
#[cfg(feature = "aes-gcm")]
#[inline]
pub(super) fn decrypt_block_128(rkeys: &Fixslice128InvRoundKeys, block: &mut [u8; BLOCK_SIZE]) {
  let mut blocks = [*block; 4];
  decrypt_4blocks_128(rkeys, &mut blocks);
  *block = blocks[0];
  crate::traits::ct::zeroize(blocks.as_flattened_mut());
}

/// Decrypt four blocks with the AES-128 inverse cipher (FIPS 197 section 5.3).
///
/// Each round is InvShiftRows, InvSubBytes, AddRoundKey, then InvMixColumns, on the plain
/// bitsliced layout in which `shift_rows_1` and `mix_columns_0` are the standard ShiftRows and
/// MixColumns. The last round omits InvMixColumns.
#[cfg(feature = "aes-gcm")]
#[inline]
pub(super) fn decrypt_4blocks_128(rkeys: &Fixslice128InvRoundKeys, blocks: &mut [[u8; BLOCK_SIZE]; 4]) {
  let mut state = State::default();
  bitslice(&mut state, &blocks[0], &blocks[1], &blocks[2], &blocks[3]);

  let mut rk_off = 80usize;
  add_round_key(&mut state, &rkeys.keys[rk_off..]);
  loop {
    // `shift_rows_3` rotates each row three times as far as ShiftRows, which is InvShiftRows.
    shift_rows_3(&mut state);
    inv_sub_bytes(&mut state);
    rk_off = rk_off.strict_sub(8);
    add_round_key(&mut state, &rkeys.keys[rk_off..rk_off.strict_add(8)]);
    if rk_off == 0 {
      break;
    }
    inv_mix_columns(&mut state);
  }

  *blocks = inv_bitslice(&state);
  crate::traits::ct::zeroize_words(&mut state);
}

/// Bitsliced AES InvSubBytes, built from the forward S-box circuit.
///
/// Proof. Let `inv` be inversion in GF(2^8) (with `inv(0) = 0`), `A` the AES affine matrix, and
/// `L = A^-1`. FIPS 197 defines `S(x) = A(inv(x)) ^ 0x63`. [`sub_bytes`] computes
/// `sb(x) = A(inv(x))`, the S-box without its constant. Then:
///
/// 1. `S^-1(y) = inv(L(y ^ 0x63)) = inv(L(y) ^ 0x05)`, because `L` is linear and
///    `L(0x63) = 0x05`.
/// 2. `inv(z) = L(sb(z))` for every `z`, by the definition of `sb`.
/// 3. So `S^-1(y) = L(sb(L(y) ^ 0x05))`.
///
/// `L(y) = rotl(y, 1) ^ rotl(y, 3) ^ rotl(y, 6)` (FIPS 197 equation 5.6). Bit `i` of
/// `rotl(y, k)` is bit `i - k` of `y`, and plane `i` of the bitsliced state holds bit `i` of every
/// byte, so plane `i` of `L(y)` is the XOR of planes `i - 1`, `i - 3`, and `i - 6` (mod 8). The
/// constant `0x05` sets bits 0 and 2, so it inverts planes 0 and 2. Every step is a fixed sequence
/// of bitwise operations, with no data-dependent branch or index. A test checks all 256 inputs
/// against the portable inverse S-box.
#[cfg(feature = "aes-gcm")]
#[inline]
pub(super) fn inv_sub_bytes(state: &mut State) {
  inv_affine_linear(state);
  state[0] ^= 0xffffffffffffffff;
  state[2] ^= 0xffffffffffffffff;
  sub_bytes(state);
  inv_affine_linear(state);
}

/// The linear part of the AES inverse affine map, `L(y) = rotl(y, 1) ^ rotl(y, 3) ^ rotl(y, 6)`,
/// on every byte of the bitsliced state.
#[cfg(feature = "aes-gcm")]
#[inline(always)]
fn inv_affine_linear(state: &mut State) {
  let s = *state;
  let mut i = 0usize;
  while i < 8 {
    state[i] = s[i.strict_add(7) & 7] ^ s[i.strict_add(5) & 7] ^ s[i.strict_add(2) & 7];
    i = i.strict_add(1);
  }
}

/// AES InvMixColumns as three MixColumns.
///
/// Proof. MixColumns multiplies each column by `c(x) = 03x^3 + 01x^2 + 01x + 02` modulo
/// `x^4 + 1` (FIPS 197 equation 5.5). Squaring in characteristic 2 squares each coefficient and
/// doubles each exponent, so `c(x)^2 = 05x^6 + 01x^4 + 01x^2 + 04 = 04x^2 + 05`, and
/// `c(x)^4 = 10x^4 + 11 = 01`. So `c(x)^3 = c(x)^-1`, which is the InvMixColumns polynomial.
#[cfg(feature = "aes-gcm")]
#[inline]
fn inv_mix_columns(state: &mut State) {
  mix_columns_0(state);
  mix_columns_0(state);
  mix_columns_0(state);
}

/// Write the fifteen fixsliced AES-256 round keys to `rkeys`.
///
/// Each word is written before it is read, so the previous contents of `rkeys` do not matter.
fn aes256_key_schedule(key: &[u8; KEY_SIZE], rkeys: &mut [u64; 120]) {
  bitslice(&mut rkeys[..8], &key[..16], &key[..16], &key[..16], &key[..16]);
  bitslice(&mut rkeys[8..16], &key[16..], &key[16..], &key[16..], &key[16..]);

  let mut rk_off = 8usize;
  let mut rcon = 0usize;
  loop {
    memshift32(rkeys, rk_off);
    rk_off = rk_off.strict_add(8);

    sub_bytes(&mut rkeys[rk_off..rk_off.strict_add(8)]);
    sub_bytes_nots(&mut rkeys[rk_off..rk_off.strict_add(8)]);

    add_round_constant_bit(&mut rkeys[rk_off..rk_off.strict_add(8)], rcon);
    xor_columns(rkeys, rk_off, 16, ror_distance(1, 3));
    rcon = rcon.strict_add(1);

    if rcon == 7 {
      break;
    }

    memshift32(rkeys, rk_off);
    rk_off = rk_off.strict_add(8);

    sub_bytes(&mut rkeys[rk_off..rk_off.strict_add(8)]);
    sub_bytes_nots(&mut rkeys[rk_off..rk_off.strict_add(8)]);

    xor_columns(rkeys, rk_off, 16, ror_distance(0, 3));
  }

  let mut i = 8usize;
  while i < 104 {
    inv_shift_rows_1(&mut rkeys[i..i.strict_add(8)]);
    inv_shift_rows_2(&mut rkeys[i.strict_add(8)..i.strict_add(16)]);
    inv_shift_rows_3(&mut rkeys[i.strict_add(16)..i.strict_add(24)]);
    i = i.strict_add(32);
  }
  inv_shift_rows_1(&mut rkeys[104..112]);

  i = 1;
  while i < 15 {
    sub_bytes_nots(&mut rkeys[i.strict_mul(8)..i.strict_mul(8).strict_add(8)]);
    i = i.strict_add(1);
  }
}

define_mix_columns!(mix_columns_1, rotate_rows_and_columns_1_1, rotate_rows_and_columns_2_2);
define_mix_columns!(mix_columns_2, rotate_rows_and_columns_1_2, rotate_rows_2);
define_mix_columns!(mix_columns_3, rotate_rows_and_columns_1_3, rotate_rows_and_columns_2_2);

#[inline]
fn shift_rows_2(state: &mut [u64]) {
  debug_assert_eq!(state.len(), 8);
  for x in state {
    delta_swap_1(x, 8, 0x00ff000000ff0000);
  }
}

#[inline]
fn shift_rows_3(state: &mut [u64]) {
  debug_assert_eq!(state.len(), 8);
  for x in state {
    delta_swap_1(x, 8, 0x000f00ff00f00000);
    delta_swap_1(x, 4, 0x0f0f00000f0f0000);
  }
}

#[inline(always)]
fn inv_shift_rows_1(state: &mut [u64]) {
  shift_rows_3(state);
}

#[inline(always)]
fn inv_shift_rows_2(state: &mut [u64]) {
  shift_rows_2(state);
}

#[inline(always)]
fn inv_shift_rows_3(state: &mut [u64]) {
  shift_rows_1(state);
}

fn xor_columns(rkeys: &mut [u64], offset: usize, idx_xor: usize, idx_ror: u32) {
  let mut i = 0usize;
  while i < 8 {
    let off_i = offset.strict_add(i);
    let rk = rkeys[off_i.strict_sub(idx_xor)] ^ (0x000f000f000f000f & ror(rkeys[off_i], idx_ror));
    rkeys[off_i] =
      rk ^ (0xfff0fff0fff0fff0 & (rk << 4)) ^ (0xff00ff00ff00ff00 & (rk << 8)) ^ (0xf000f000f000f000 & (rk << 12));
    i = i.strict_add(1);
  }
}

fn memshift32(buffer: &mut [u64], src_offset: usize) {
  debug_assert_eq!(src_offset % 8, 0);

  let dst_offset = src_offset.strict_add(8);
  debug_assert!(dst_offset.strict_add(8) <= buffer.len());

  let mut i = 8usize;
  while i > 0 {
    i = i.strict_sub(1);
    buffer[dst_offset.strict_add(i)] = buffer[src_offset.strict_add(i)];
  }
}

#[inline]
fn add_round_key(state: &mut State, rkey: &[u64]) {
  debug_assert_eq!(rkey.len(), 8);
  let mut i = 0usize;
  while i < 8 {
    state[i] ^= rkey[i];
    i = i.strict_add(1);
  }
}

#[inline(always)]
fn add_round_constant_bit(state: &mut [u64], bit: usize) {
  state[bit] ^= 0x00000000f0000000;
}

#[inline(always)]
#[rustfmt::skip]
fn rotate_rows_and_columns_1_1(x: u64) -> u64 {
  (ror(x, ror_distance(1, 1)) & 0x0fff0fff0fff0fff) |
  (ror(x, ror_distance(0, 1)) & 0xf000f000f000f000)
}

#[inline(always)]
#[rustfmt::skip]
fn rotate_rows_and_columns_1_2(x: u64) -> u64 {
  (ror(x, ror_distance(1, 2)) & 0x00ff00ff00ff00ff) |
  (ror(x, ror_distance(0, 2)) & 0xff00ff00ff00ff00)
}

#[inline(always)]
#[rustfmt::skip]
fn rotate_rows_and_columns_1_3(x: u64) -> u64 {
  (ror(x, ror_distance(1, 3)) & 0x000f000f000f000f) |
  (ror(x, ror_distance(0, 3)) & 0xfff0fff0fff0fff0)
}

#[inline(always)]
#[rustfmt::skip]
fn rotate_rows_and_columns_2_2(x: u64) -> u64 {
  (ror(x, ror_distance(2, 2)) & 0x00ff00ff00ff00ff) |
  (ror(x, ror_distance(1, 2)) & 0xff00ff00ff00ff00)
}
