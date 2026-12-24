//! Table-free, bitsliced AES on 64-bit words.
//!
//! This is the portable authority on every target, and the backend of every target without AES
//! hardware. Each call encrypts four blocks in the bitsliced [`State`] with the steps of the
//! `aes_fixslice_round` module, so it uses no table, multiplication, or secret-dependent branch.
//!
//! The cipher is fixsliced (Adomnicai and Peyrin, "Fixslicing AES-like Ciphers", TCHES 2021,
//! <https://eprint.iacr.org/2020/1123>): no full round applies ShiftRows. Let `SR` be ShiftRows,
//! `x[i]` the FIPS 197 state after round `i`, and `y[i] = SR^-i(x[i])`. SubBytes commutes with each
//! byte permutation, so `y[i] = SR^-i(MixColumns(SR^i(SubBytes(y[i - 1])))) ^ SR^-i(K[i])`.
//! [`mix_columns`] computes that twisted MixColumns for `i` mod 4, and the schedule stores
//! `SR^-i(K[i])`. The last round is `x[Nr] = SR^Nr(SubBytes(y[Nr - 1])) ^ K[Nr]`, and `SR^Nr` is
//! `SR^2` for 10 and 14 rounds.
//!
//! [`sub_bytes`] omits the SubBytes constant 0x63. MixColumns is linear, and it maps a state with
//! 0x63 in each byte to itself, because 2 ^ 3 ^ 1 ^ 1 = 1. Each byte permutation also keeps that
//! state. So the schedule adds the constant to round keys 1 to Nr.
//!
//! The AES-128 inverse cipher runs plain (not fixsliced) bitsliced rounds on the plain schedule,
//! and builds InvSubBytes from the forward S-box circuit. [`inv_sub_bytes`] gives the proof.
//!
//! The functions that expand a key or process blocks do not inline. Their callers also hold the
//! paths with AES instructions, and those paths must not pay for the stack frame of this cipher.

use super::{BLOCK_SIZE, KEY_SIZE, KEY_SIZE_128};
use crate::aead::aes_fixslice_round::{
  State, add_sbox_constant, mix_columns, pack, rotate, shift_rows, sub_bytes, unpack,
};

/// The key schedule round constants of FIPS 197 section 5.2.
const ROUND_CONSTANTS: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

/// Column 0 of each row lane.
const COLUMN_0: u64 = 0x000f_000f_000f_000f;

/// The fixsliced encryption schedule of an AES key: 11 round keys for AES-128, 15 for AES-256.
pub(super) struct RoundKeys<const N: usize> {
  keys: [State; N],
}

/// The fixsliced AES-256 encryption schedule.
pub(super) type FixsliceRoundKeys = RoundKeys<15>;

/// The fixsliced AES-128 encryption schedule.
pub(super) type Fixslice128RoundKeys = RoundKeys<11>;

impl<const N: usize> RoundKeys<N> {
  /// The storage that `expand` fills, for example inside a new allocation.
  pub(super) const ZERO: Self = Self { keys: [[0; 8]; N] };

  #[inline]
  pub(super) fn zeroize(&mut self) {
    crate::traits::ct::zeroize_words(self.keys.as_flattened_mut());
  }

  /// Writes the fixsliced schedule of `key` in place, so the schedule never moves by value.
  #[inline(never)]
  fn expand_key(&mut self, key: &[u8]) {
    const { assert!(N == 11 || N == 15) };
    let keys = &mut self.keys;
    expand_plain(keys, key);
    // Round key `i` from 1 to Nr - 1 becomes `SR^-i(K[i])`, and `SR^-i` is `SR^(-i mod 4)`. Each
    // shift count is a constant, so no round number selects code. Round Nr - 1 is 1 mod 4.
    let (groups, _) = keys[1..N.strict_sub(2)].as_chunks_mut::<4>();
    for [key_1, key_2, key_3, _] in groups {
      shift_rows::<3>(key_1);
      shift_rows::<2>(key_2);
      shift_rows::<1>(key_3);
    }
    shift_rows::<3>(&mut keys[N.strict_sub(2)]);
    for round_key in &mut keys[1..] {
      add_sbox_constant(round_key);
    }
  }
}

impl FixsliceRoundKeys {
  /// Expands `key` into these round keys in place.
  #[inline]
  pub(super) fn expand(&mut self, key: &[u8; KEY_SIZE]) {
    self.expand_key(key);
  }
}

impl Fixslice128RoundKeys {
  /// Expands `key` into these round keys in place.
  #[inline]
  pub(super) fn expand(&mut self, key: &[u8; KEY_SIZE_128]) {
    self.expand_key(key);
  }
}

/// Writes the round keys of FIPS 197 section 5.2 to `keys`, each bitsliced into all four lanes.
///
/// `key` has 16 or 32 bytes, so it gives the first `p = 1` or `p = 2` round keys. Each later round
/// key `K[j]` is `K[j - p]` with a prefix XOR over its columns, after SubWord of the last column of
/// `K[j - 1]` is added to column 0. When `p` divides `j`, RotWord and a round constant also apply.
/// Each round key is built in its own slot, and each word is written before it is read, so the
/// previous contents of `keys` do not matter.
fn expand_plain<const N: usize>(keys: &mut [State; N], key: &[u8]) {
  let (chunks, _) = key.as_chunks::<BLOCK_SIZE>();
  for (round_key, chunk) in keys.iter_mut().zip(chunks) {
    *round_key = pack([chunk; 4]);
  }

  let period = chunks.len();
  for j in period..N {
    let (previous, rest) = keys.split_at_mut(j);
    let next = &mut rest[0];
    *next = previous[j.strict_sub(1)];
    sub_bytes(next);
    add_sbox_constant(next);
    let rotated = j.strict_rem(period) == 0;
    let constant = if rotated {
      ROUND_CONSTANTS[j.strict_div(period).strict_sub(1)]
    } else {
      0
    };
    for (bit, (plane, base)) in next.iter_mut().zip(&previous[j.strict_sub(period)]).enumerate() {
      // Column 3 moves to column 0, one row up when RotWord applies. The round constant goes to
      // row 0, column 0 of each lane.
      let moved = if rotated {
        rotate::<1, 3>(*plane)
      } else {
        rotate::<0, 3>(*plane)
      };
      let constant_bit = if (constant >> bit) & 1 == 1 { 0xf } else { 0 };
      let x = base ^ (moved & COLUMN_0) ^ constant_bit;
      // Column `c` of each row becomes the XOR of columns 0 to `c`.
      let x = x ^ ((x << 4) & 0xfff0_fff0_fff0_fff0);
      *plane = x ^ ((x << 8) & 0xff00_ff00_ff00_ff00);
    }
  }
}

#[inline(always)]
fn add_round_key(state: &mut State, round_key: &State) {
  for (word, key) in state.iter_mut().zip(round_key) {
    *word ^= key;
  }
}

/// One fixsliced round: SubBytes, MixColumns with the twist of the round, and AddRoundKey.
#[inline(always)]
fn round<const TWIST: u32>(state: &mut State, round_key: &State) {
  sub_bytes(state);
  mix_columns::<TWIST>(state);
  add_round_key(state, round_key);
}

/// Encrypts four blocks with the fixsliced cipher of the module documentation.
#[inline]
fn encrypt4<const N: usize>(keys: &RoundKeys<N>, blocks: [&[u8; BLOCK_SIZE]; 4]) -> [[u8; BLOCK_SIZE]; 4] {
  const { assert!(N == 11 || N == 15) };
  let keys = &keys.keys;
  let mut state = pack(blocks);
  add_round_key(&mut state, &keys[0]);
  // The twists of rounds 1 to Nr - 2 repeat with period 4, and round Nr - 1 has twist 1.
  let (groups, _) = keys[1..N.strict_sub(2)].as_chunks::<4>();
  for [key_1, key_2, key_3, key_0] in groups {
    round::<1>(&mut state, key_1);
    round::<2>(&mut state, key_2);
    round::<3>(&mut state, key_3);
    round::<0>(&mut state, key_0);
  }
  round::<1>(&mut state, &keys[N.strict_sub(2)]);
  sub_bytes(&mut state);
  shift_rows::<2>(&mut state);
  add_round_key(&mut state, &keys[N.strict_sub(1)]);
  unpack(&state)
}

#[inline(never)]
pub(super) fn encrypt_block<const N: usize>(keys: &RoundKeys<N>, block: &mut [u8; BLOCK_SIZE]) {
  let [ciphertext, ..] = encrypt4(keys, [&*block; 4]);
  *block = ciphertext;
}

/// Encrypt each block of `blocks` in place, four in each bitsliced call.
#[inline(never)]
pub(super) fn encrypt_blocks<const N: usize>(keys: &RoundKeys<N>, blocks: &mut [[u8; BLOCK_SIZE]]) {
  let (batches, tail) = blocks.as_chunks_mut::<4>();
  for batch in batches {
    *batch = encrypt4(keys, batch.each_ref());
  }
  if let Some(last) = tail.last() {
    // The lanes after the tail repeat its last block.
    let mut output = encrypt4(keys, core::array::from_fn(|lane| tail.get(lane).unwrap_or(last)));
    for (block, ciphertext) in tail.iter_mut().zip(&output) {
      *block = *ciphertext;
    }
    crate::traits::ct::zeroize(output.as_flattened_mut());
  }
}

/// Bitsliced AES-128 decryption round keys: the plain schedule, used in reverse order.
#[cfg(feature = "aes-gcm")]
pub(super) struct Fixslice128InvRoundKeys {
  keys: [State; 11],
}

#[cfg(feature = "aes-gcm")]
impl Fixslice128InvRoundKeys {
  /// The storage that [`Self::expand`] fills, for example inside a new allocation.
  pub(super) const ZERO: Self = Self { keys: [[0; 8]; 11] };

  /// Expand `key` into these round keys in place, as [`Fixslice128RoundKeys::expand`] does.
  #[inline(never)]
  pub(super) fn expand(&mut self, key: &[u8; KEY_SIZE_128]) {
    expand_plain(&mut self.keys, key);
  }

  #[inline]
  pub(super) fn zeroize(&mut self) {
    crate::traits::ct::zeroize_words(self.keys.as_flattened_mut());
  }
}

/// Decrypt one block with the AES-128 inverse cipher (FIPS 197 section 5.3).
///
/// Each round is InvShiftRows, InvSubBytes, AddRoundKey, then InvMixColumns, on the plain
/// bitsliced layout. The last round omits InvMixColumns.
#[cfg(feature = "aes-gcm")]
#[inline(never)]
pub(super) fn decrypt_block_128(keys: &Fixslice128InvRoundKeys, block: &mut [u8; BLOCK_SIZE]) {
  let [key_0, middle @ .., key_10] = &keys.keys;
  let mut state = pack([&*block; 4]);
  add_round_key(&mut state, key_10);
  for round_key in middle.iter().rev() {
    inv_round(&mut state, round_key);
    inv_mix_columns(&mut state);
  }
  inv_round(&mut state, key_0);

  let mut blocks = unpack(&state);
  *block = blocks[0];
  crate::traits::ct::zeroize(blocks.as_flattened_mut());
  crate::traits::ct::zeroize_words(&mut state);
}

/// InvShiftRows, InvSubBytes, and AddRoundKey.
#[cfg(feature = "aes-gcm")]
#[inline(always)]
fn inv_round(state: &mut State, round_key: &State) {
  // Three ShiftRows rotate each row three times as far, which is InvShiftRows.
  shift_rows::<3>(state);
  inv_sub_bytes(state);
  add_round_key(state, round_key);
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
  state[0] = !state[0];
  state[2] = !state[2];
  sub_bytes(state);
  inv_affine_linear(state);
}

/// The linear part of the AES inverse affine map, `L(y) = rotl(y, 1) ^ rotl(y, 3) ^ rotl(y, 6)`,
/// on every byte of the bitsliced state.
#[cfg(feature = "aes-gcm")]
#[inline(always)]
fn inv_affine_linear(state: &mut State) {
  let s = *state;
  *state = core::array::from_fn(|i| s[i.strict_add(7) & 7] ^ s[i.strict_add(5) & 7] ^ s[i.strict_add(2) & 7]);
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
  mix_columns::<0>(state);
  mix_columns::<0>(state);
  mix_columns::<0>(state);
}
