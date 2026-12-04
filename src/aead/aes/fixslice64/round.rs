//! Bitsliced AES steps on four blocks at once.
//!
//! The portable AES cipher in the parent module and the portable AEGIS-256 update share these steps.
//! Each step uses only bitwise operations, shifts, and rotations, with no table, multiplication,
//! secret-dependent branch, or secret-dependent index.

const BLOCK_SIZE: usize = 16;

/// Four AES states, bitsliced. Word `i` holds bit `i` of each of the 64 bytes.
///
/// Bit `16 * r + 4 * c + k` of a word belongs to the byte at row `r` and column `c` of block `k`.
/// So a 16-bit rotation of a word moves each row by one, and a 4-bit rotation of a 16-bit row lane
/// moves each column by one.
pub(in crate::aead) type State = [u64; 8];

#[inline]
#[cfg(feature = "aegis256")]
/// One AEGIS-256 state update: state word `i - 1` passes through one AES round and is XORed into
/// word `i`, and the message block is XORed into the new word 0. The six rounds run as two
/// 4-lane bitsliced batches read straight from the state; the second batch repeats its two inputs
/// in the spare lanes, so no block is copied or zero-filled.
pub(in crate::aead) fn aegis256_update(s: &mut [[u8; BLOCK_SIZE]; 6], m: &[u8; BLOCK_SIZE]) {
  let mut first = pack([&s[4], &s[3], &s[2], &s[1]]);
  let mut second = pack([&s[0], &s[5], &s[0], &s[5]]);
  for state in [&mut first, &mut second] {
    sub_bytes(state);
    add_sbox_constant(state);
    shift_rows::<1>(state);
    mix_columns::<0>(state);
  }

  // Every round input was read above, so each word can now take its round output in place.
  let rounds = unpack(&first);
  xor_block(&mut s[5], &rounds[0]);
  xor_block(&mut s[4], &rounds[1]);
  xor_block(&mut s[3], &rounds[2]);
  xor_block(&mut s[2], &rounds[3]);
  let rounds = unpack(&second);
  xor_block(&mut s[1], &rounds[0]);
  xor_block(&mut s[0], &rounds[1]);
  xor_block(&mut s[0], m);
}

/// Bitslices four blocks into a [`State`].
pub(in crate::aead) fn pack(blocks: [&[u8; BLOCK_SIZE]; 4]) -> State {
  // FIPS 197 section 3.4 puts input byte `r + 4 * c` at row `r`, column `c`. Word `k` takes the
  // bytes of block `k` in columns 0 and 2, and word `k + 4` the bytes in columns 1 and 3. Byte
  // `2 * r + j` of the word is row `r`, column `2 * j` (or `2 * j + 1`). The transpose moves bit `i`
  // of byte `q` of word `m` to bit `8 * q + m` of word `i`, which is bit `16 * r + 4 * c + k`.
  let mut words = core::array::from_fn(|m| {
    let b = blocks[m & 3];
    if m < 4 {
      u64::from_le_bytes([b[0], b[8], b[1], b[9], b[2], b[10], b[3], b[11]])
    } else {
      u64::from_le_bytes([b[4], b[12], b[5], b[13], b[6], b[14], b[7], b[15]])
    }
  });
  transpose(&mut words);
  words
}

/// Unbitslices a [`State`] into four blocks. This is the inverse of [`pack`].
pub(in crate::aead) fn unpack(state: &State) -> [[u8; BLOCK_SIZE]; 4] {
  let mut words = *state;
  transpose(&mut words);
  core::array::from_fn(|k| {
    let [e0, e1, e2, e3, e4, e5, e6, e7] = words[k].to_le_bytes();
    let [o0, o1, o2, o3, o4, o5, o6, o7] = words[k | 4].to_le_bytes();
    [e0, e2, e4, e6, o0, o2, o4, o6, e1, e3, e5, e7, o1, o3, o5, o7]
  })
}

/// Transposes the 8x8 bit matrix at each byte position: bit `i` of byte `q` of word `m` moves to
/// bit `m` of byte `q` of word `i`. The transpose is its own inverse.
#[inline(always)]
fn transpose(words: &mut State) {
  // Swap the off-diagonal 1x1 blocks, then the 2x2 blocks, then the 4x4 blocks of each matrix.
  for (shift, mask, pairs) in [
    (1, 0x5555_5555_5555_5555, [(0, 1), (2, 3), (4, 5), (6, 7)]),
    (2, 0x3333_3333_3333_3333, [(0, 2), (1, 3), (4, 6), (5, 7)]),
    (4, 0x0f0f_0f0f_0f0f_0f0f, [(0, 4), (1, 5), (2, 6), (3, 7)]),
  ] {
    for (low, high) in pairs {
      let t = ((words[low] >> shift) ^ words[high]) & mask;
      words[high] ^= t;
      words[low] ^= t << shift;
    }
  }
}

/// SubBytes without its constant on every byte: `A(inv(x))`, where `inv` is inversion in
/// GF(2^8) and `A` is the linear part of the affine map of FIPS 197 section 5.1.1.
///
/// This is the S-box circuit of Boyar and Peralta (IACR ePrint 2009/191), with its four XNOR gates
/// written as XOR. Those gates add the constant 0x63, which [`add_sbox_constant`] adds. The circuit
/// has 113 gates: 32 AND and 81 XOR. Input `u0` and output `s0` are the most significant bits.
pub(in crate::aead) fn sub_bytes(state: &mut State) {
  let [u7, u6, u5, u4, u3, u2, u1, u0] = *state;

  // Top linear transform.
  let y14 = u3 ^ u5;
  let y13 = u0 ^ u6;
  let y9 = u0 ^ u3;
  let y8 = u0 ^ u5;
  let t0 = u1 ^ u2;
  let y1 = t0 ^ u7;
  let y4 = y1 ^ u3;
  let y12 = y13 ^ y14;
  let y2 = y1 ^ u0;
  let y5 = y1 ^ u6;
  let y3 = y5 ^ y8;
  let t1 = u4 ^ y12;
  let y15 = t1 ^ u5;
  let y20 = t1 ^ u1;
  let y6 = y15 ^ u7;
  let y10 = y15 ^ t0;
  let y11 = y20 ^ y9;
  let y7 = u7 ^ y11;
  let y17 = y10 ^ y11;
  let y19 = y10 ^ y8;
  let y16 = t0 ^ y11;
  let y21 = y13 ^ y16;
  let y18 = u0 ^ y16;

  // Shared nonlinear middle: inversion in GF(2^8).
  let t2 = y12 & y15;
  let t3 = y3 & y6;
  let t4 = t3 ^ t2;
  let t5 = y4 & u7;
  let t6 = t5 ^ t2;
  let t7 = y13 & y16;
  let t8 = y5 & y1;
  let t9 = t8 ^ t7;
  let t10 = y2 & y7;
  let t11 = t10 ^ t7;
  let t12 = y9 & y11;
  let t13 = y14 & y17;
  let t14 = t13 ^ t12;
  let t15 = y8 & y10;
  let t16 = t15 ^ t12;
  let t17 = t4 ^ y20;
  let t18 = t6 ^ t16;
  let t19 = t9 ^ t14;
  let t20 = t11 ^ t16;
  let t21 = t17 ^ t14;
  let t22 = t18 ^ y19;
  let t23 = t19 ^ y21;
  let t24 = t20 ^ y18;
  let t25 = t21 ^ t22;
  let t26 = t21 & t23;
  let t27 = t24 ^ t26;
  let t28 = t25 & t27;
  let t29 = t28 ^ t22;
  let t30 = t23 ^ t24;
  let t31 = t22 ^ t26;
  let t32 = t31 & t30;
  let t33 = t32 ^ t24;
  let t34 = t23 ^ t33;
  let t35 = t27 ^ t33;
  let t36 = t24 & t35;
  let t37 = t36 ^ t34;
  let t38 = t27 ^ t36;
  let t39 = t29 & t38;
  let t40 = t25 ^ t39;
  let t41 = t40 ^ t37;
  let t42 = t29 ^ t33;
  let t43 = t29 ^ t40;
  let t44 = t33 ^ t37;
  let t45 = t42 ^ t41;
  let z0 = t44 & y15;
  let z1 = t37 & y6;
  let z2 = t33 & u7;
  let z3 = t43 & y16;
  let z4 = t40 & y1;
  let z5 = t29 & y7;
  let z6 = t42 & y11;
  let z7 = t45 & y17;
  let z8 = t41 & y10;
  let z9 = t44 & y12;
  let z10 = t37 & y3;
  let z11 = t33 & y4;
  let z12 = t43 & y13;
  let z13 = t40 & y5;
  let z14 = t29 & y2;
  let z15 = t42 & y9;
  let z16 = t45 & y14;
  let z17 = t41 & y8;

  // Bottom linear transform.
  let tc1 = z15 ^ z16;
  let tc2 = z10 ^ tc1;
  let tc3 = z9 ^ tc2;
  let tc4 = z0 ^ z2;
  let tc5 = z1 ^ z0;
  let tc6 = z3 ^ z4;
  let tc7 = z12 ^ tc4;
  let tc8 = z7 ^ tc6;
  let tc9 = z8 ^ tc7;
  let tc10 = tc8 ^ tc9;
  let tc11 = tc6 ^ tc5;
  let tc12 = z3 ^ z5;
  let tc13 = z13 ^ tc1;
  let tc14 = tc4 ^ tc12;
  let s3 = tc3 ^ tc11;
  let tc16 = z6 ^ tc8;
  let tc17 = z14 ^ tc10;
  let tc18 = tc13 ^ tc14;
  let s7 = z12 ^ tc18;
  let tc20 = z15 ^ tc16;
  let tc21 = tc2 ^ z11;
  let s0 = tc3 ^ tc16;
  let s6 = tc10 ^ tc18;
  let s4 = tc14 ^ s3;
  let s1 = s3 ^ tc16;
  let tc26 = tc17 ^ tc20;
  let s2 = tc26 ^ z17;
  let s5 = tc21 ^ tc17;

  *state = [s7, s6, s5, s4, s3, s2, s1, s0];
}

/// Adds the SubBytes constant 0x63 (bits 0, 1, 5, and 6) to every byte. [`sub_bytes`] omits it.
#[inline(always)]
pub(in crate::aead) fn add_sbox_constant(state: &mut State) {
  for bit in [0, 1, 5, 6] {
    state[bit] = !state[bit];
  }
}

/// Applies ShiftRows `TIMES` times: row `r` of each block rotates left by `TIMES * r` columns.
#[inline(always)]
pub(in crate::aead) fn shift_rows<const TIMES: u32>(state: &mut State) {
  // In each row lane, the 8-bit swap exchanges columns two apart, and the 4-bit swap exchanges
  // adjacent columns. Together they rotate the four columns by one or three.
  for word in state {
    *word = match const { TIMES % 4 } {
      1 => swap_bits(swap_bits(*word, 8, 0x00f0_00ff_000f_0000), 4, 0x0f0f_0000_0f0f_0000),
      2 => swap_bits(*word, 8, 0x00ff_0000_00ff_0000),
      3 => swap_bits(swap_bits(*word, 8, 0x000f_00ff_00f0_0000), 4, 0x0f0f_0000_0f0f_0000),
      _ => *word,
    };
  }
}

/// Swaps the bits of `x` that `mask` selects with the bits `shift` places above them.
#[inline(always)]
fn swap_bits(x: u64, shift: u32, mask: u64) -> u64 {
  let t = (x ^ (x >> shift)) & mask;
  x ^ t ^ (t << shift)
}

/// Moves the byte at row `r + ROWS` and column `c + COLS` (each mod 4) to row `r` and column `c`,
/// in each block of one bit plane.
#[inline(always)]
pub(in crate::aead) fn rotate<const ROWS: u32, const COLS: u32>(x: u64) -> u64 {
  // The source bit is `16 * ROWS + 4 * COLS` places higher. When `c + COLS` passes column 3, the
  // source wraps within its row lane, so it is 16 places lower than that.
  let near = const { (16 * ROWS + 4 * COLS) % 64 };
  let wrapped = const { (16 * ROWS + 4 * COLS + 48) % 64 };
  // The columns below `4 - COLS` of each row lane, which do not wrap.
  let mask = const { ((1u64 << (16 - 4 * COLS)) - 1) * 0x0001_0001_0001_0001 };
  (x.rotate_right(near) & mask) | (x.rotate_right(wrapped) & !mask)
}

/// MixColumns of a twisted state: `SR^-t(MixColumns(SR^t(x)))` for `t = TWIST`, where `SR` is
/// ShiftRows. `TWIST = 0` gives MixColumns.
///
/// For the output byte at row `r` and column `c`, the input byte `j` rows down comes from column
/// `c + j * t`. FIPS 197 section 5.1.3 gives `a'[r] = 2 a[r] ^ 3 a[r + 1] ^ a[r + 2] ^ a[r + 3]`.
/// With `b = a[r + 1]` and `c = a[r] ^ b`, this is `2 c ^ b ^ c[r + 2]`.
#[inline(always)]
pub(in crate::aead) fn mix_columns<const TWIST: u32>(state: &mut State) {
  let next = state.map(rotate::<1, TWIST>);
  let sum: State = core::array::from_fn(|i| state[i] ^ next[i]);
  // Multiplication by 2 (FIPS 197 section 4.2.1) shifts each byte by one bit and reduces by 0x1b,
  // which sets bits 0, 1, 3, and 4.
  let [c0, c1, c2, c3, c4, c5, c6, c7] = sum;
  let doubled = [c7, c0 ^ c7, c1, c2 ^ c7, c3 ^ c7, c4, c5, c6];
  for (((word, next), doubled), sum) in state.iter_mut().zip(next).zip(doubled).zip(sum) {
    // Two rows on, the twist moves the column by `2 * TWIST`, which is 0 or 2 mod 4.
    let far = if TWIST & 1 == 0 {
      rotate::<2, 0>(sum)
    } else {
      rotate::<2, 2>(sum)
    };
    *word = next ^ doubled ^ far;
  }
}

#[inline(always)]
#[cfg(feature = "aegis256")]
fn xor_block(dst: &mut [u8; BLOCK_SIZE], src: &[u8; BLOCK_SIZE]) {
  for (d, s) in dst.as_chunks_mut::<8>().0.iter_mut().zip(src.as_chunks::<8>().0) {
    *d = (u64::from_ne_bytes(*d) ^ u64::from_ne_bytes(*s)).to_ne_bytes();
  }
}

#[cfg(all(test, not(miri), feature = "portable-only"))]
mod binsec {
  use super::*;
  use crate::binsec::*;

  /// One AES round on one block through the bitsliced steps: SubBytes, ShiftRows, MixColumns, and
  /// AddRoundKey.
  #[unsafe(no_mangle)]
  #[inline(never)]
  pub(super) extern "C" fn ct_binsec_aes_round_portable() -> ! {
    // SAFETY: These pointers reference fixed harness globals with static storage.
    let block = unsafe { array_from_global(&raw const CT_BINSEC_TAG_16) };
    // SAFETY: These pointers reference fixed harness globals with static storage.
    let round_key = unsafe { array_from_global(&raw const CT_BINSEC_KEY_16) };
    let mut state = pack([&block; 4]);
    sub_bytes(&mut state);
    add_sbox_constant(&mut state);
    shift_rows::<1>(&mut state);
    mix_columns::<0>(&mut state);
    let [out, ..] = unpack(&state);
    let mut acc = 0u8;
    for (byte, key) in out.iter().zip(&round_key) {
      acc ^= byte ^ key;
    }
    ct_binsec_done(acc)
  }
}
