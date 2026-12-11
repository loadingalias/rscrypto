use core::arch::aarch64::{
  uint32x4_t, vaddq_u32, vcombine_u32, vdupq_n_u32, veorq_u32, vget_high_u32, vget_low_u32, vld1q_u8, vld1q_u32,
  vreinterpretq_u8_u32, vreinterpretq_u16_u32, vreinterpretq_u32_u8, vreinterpretq_u32_u16, vrev32q_u16, vshrq_n_u32,
  vsliq_n_u32, vst1q_u8, vzip1q_u32, vzip2q_u32,
};

use super::{BLOCK_SIZE, KEY_SIZE, NONCE_SIZE, load_u32_le, xor_keystream_portable};

const BLOCKS_PER_BATCH: usize = 4;
const DOUBLE_BATCH_BYTES: usize = 2 * BLOCKS_PER_BATCH * BLOCK_SIZE;
const COUNTERS_PER_BATCH: u32 = 4;
const COUNTERS_PER_DOUBLE_BATCH: u32 = 8;

/// Generate and XOR a ChaCha20 stream with the NEON kernel.
///
/// # Safety
///
/// The caller must ensure that NEON is available and that `buffer`'s 64-byte block count fits the counter range
/// starting at `initial_counter`.
#[inline]
pub(super) unsafe fn xor_keystream(
  key: &[u8; KEY_SIZE],
  initial_counter: u32,
  nonce: &[u8; NONCE_SIZE],
  buffer: &mut [u8],
) {
  // SAFETY: Production validates the counter range and detects `aarch64::NEON`; direct test and diagnostic callers
  // establish the same conditions. `xor_keystream_impl` enables NEON.
  unsafe { xor_keystream_impl(key, initial_counter, nonce, buffer) }
}

/// Transform complete eight-block batches. Each source load supplies the transform and the MAC.
/// Return the next stream counter for the final partial batch.
///
/// # Safety
///
/// The caller must establish NEON support, equal batch counts, and a valid record length for the counter starting at one.
#[cfg(feature = "xchacha20poly1305")]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn xor_direct_batches<const OPEN: bool>(
  key: &[u8; KEY_SIZE],
  nonce: &[u8; NONCE_SIZE],
  input: &[[u8; DOUBLE_BATCH_BYTES]],
  out: &mut [[core::mem::MaybeUninit<u8>; DOUBLE_BATCH_BYTES]],
  mut absorb: impl FnMut(&[u8]),
) -> u32 {
  let words = fixed_words(key, nonce);
  let mut counter = 1u32;
  let mut ciphertext = [core::mem::MaybeUninit::<u8>::uninit(); DOUBLE_BATCH_BYTES];
  for (source, dest) in input.iter().zip(out) {
    // SAFETY: every callback handles a complete 16-byte vector in the three disjoint arrays.
    // The byte loads and stores permit any alignment. The caller established the counter bound.
    unsafe {
      eight_blocks(&words, counter, |offset, stream| {
        let loaded = vreinterpretq_u32_u8(vld1q_u8(source.as_ptr().add(offset)));
        let transformed = veorq_u32(loaded, stream);
        vst1q_u8(
          dest.as_mut_ptr().cast::<u8>().add(offset),
          vreinterpretq_u8_u32(transformed),
        );
        let authenticated = if OPEN { loaded } else { transformed };
        vst1q_u8(
          ciphertext.as_mut_ptr().cast::<u8>().add(offset),
          vreinterpretq_u8_u32(authenticated),
        );
      });
    }
    // SAFETY: eight_blocks emitted all 32 disjoint 16-byte groups. This array contains only ciphertext.
    absorb(unsafe { ciphertext.assume_init_ref() });
    counter = counter.strict_add(COUNTERS_PER_DOUBLE_BATCH);
  }
  counter
}

/// # Safety
///
/// The caller must ensure that NEON is available and that `buffer`'s 64-byte block count fits the counter range
/// starting at `initial_counter`.
#[target_feature(enable = "neon")]
#[inline]
unsafe fn xor_keystream_impl(key: &[u8; KEY_SIZE], initial_counter: u32, nonce: &[u8; NONCE_SIZE], buffer: &mut [u8]) {
  if buffer.len() < BLOCKS_PER_BATCH * BLOCK_SIZE {
    return xor_keystream_portable(key, initial_counter, nonce, buffer);
  }
  let words = fixed_words(key, nonce);
  let mut counter = initial_counter;
  let (double_batches, double_remainder) = buffer.as_chunks_mut::<DOUBLE_BATCH_BYTES>();
  for chunk in double_batches {
    // SAFETY: every offset selects a complete 16-byte group of this initialized batch.
    // The caller establishes NEON support and the full counter range.
    unsafe {
      eight_blocks(&words, counter, |offset, stream| {
        xor_in_place(chunk.as_mut_ptr().add(offset), stream)
      });
    }
    counter = counter.wrapping_add(COUNTERS_PER_DOUBLE_BATCH);
  }

  let [c0, c1, c2, c3, k4, k5, k6, k7, k8, k9, k10, k11, n13, n14, n15] = words.0;
  let (batches, remainder) = double_remainder.as_chunks_mut::<{ BLOCK_SIZE * BLOCKS_PER_BATCH }>();
  for chunk in batches {
    debug_assert!(counter.checked_add(COUNTERS_PER_BATCH.strict_sub(1)).is_some());

    let mut x0 = c0;
    let mut x1 = c1;
    let mut x2 = c2;
    let mut x3 = c3;
    let mut x4 = k4;
    let mut x5 = k5;
    let mut x6 = k6;
    let mut x7 = k7;
    let mut x8 = k8;
    let mut x9 = k9;
    let mut x10 = k10;
    let mut x11 = k11;
    let counter_words = [
      counter,
      counter.wrapping_add(1),
      counter.wrapping_add(2),
      counter.wrapping_add(3),
    ];
    // SAFETY: `counter_words` is a properly aligned local array with four initialized `u32` lanes.
    let mut x12 = unsafe { vld1q_u32(counter_words.as_ptr()) };
    let mut x13 = n13;
    let mut x14 = n14;
    let mut x15 = n15;

    let o0 = x0;
    let o1 = x1;
    let o2 = x2;
    let o3 = x3;
    let o4 = x4;
    let o5 = x5;
    let o6 = x6;
    let o7 = x7;
    let o8 = x8;
    let o9 = x9;
    let o10 = x10;
    let o11 = x11;
    let o12 = x12;
    let o13 = x13;
    let o14 = x14;
    let o15 = x15;

    macro_rules! double_round {
      () => {{
        quarter_round(&mut x0, &mut x4, &mut x8, &mut x12);
        quarter_round(&mut x1, &mut x5, &mut x9, &mut x13);
        quarter_round(&mut x2, &mut x6, &mut x10, &mut x14);
        quarter_round(&mut x3, &mut x7, &mut x11, &mut x15);

        quarter_round(&mut x0, &mut x5, &mut x10, &mut x15);
        quarter_round(&mut x1, &mut x6, &mut x11, &mut x12);
        quarter_round(&mut x2, &mut x7, &mut x8, &mut x13);
        quarter_round(&mut x3, &mut x4, &mut x9, &mut x14);
      }};
    }

    double_round!();
    double_round!();
    double_round!();
    double_round!();
    double_round!();
    double_round!();
    double_round!();
    double_round!();
    double_round!();
    double_round!();

    x0 = vaddq_u32(x0, o0);
    x1 = vaddq_u32(x1, o1);
    x2 = vaddq_u32(x2, o2);
    x3 = vaddq_u32(x3, o3);
    x4 = vaddq_u32(x4, o4);
    x5 = vaddq_u32(x5, o5);
    x6 = vaddq_u32(x6, o6);
    x7 = vaddq_u32(x7, o7);
    x8 = vaddq_u32(x8, o8);
    x9 = vaddq_u32(x9, o9);
    x10 = vaddq_u32(x10, o10);
    x11 = vaddq_u32(x11, o11);
    x12 = vaddq_u32(x12, o12);
    x13 = vaddq_u32(x13, o13);
    x14 = vaddq_u32(x14, o14);
    x15 = vaddq_u32(x15, o15);

    // SAFETY: each 16-byte offset is within the initialized 256-byte chunk. The entry enables NEON.
    unsafe {
      let mut store = |offset, stream| xor_in_place(chunk.as_mut_ptr().add(offset), stream);
      store_word_group(0, x0, x1, x2, x3, &mut store);
      store_word_group(16, x4, x5, x6, x7, &mut store);
      store_word_group(32, x8, x9, x10, x11, &mut store);
      store_word_group(48, x12, x13, x14, x15, &mut store);
    }

    counter = counter.wrapping_add(COUNTERS_PER_BATCH);
  }

  if !remainder.is_empty() {
    xor_keystream_portable(key, counter, nonce, remainder);
  }
}

/// The eight key words occupy slots 4 through 11 of the replicated ChaCha state.
struct FixedWords([uint32x4_t; 15]);

impl Drop for FixedWords {
  fn drop(&mut self) {
    let key = &mut self.0[4..12];
    let len = core::mem::size_of_val(key);
    // SAFETY: the exclusive slice owns these initialized NEON words. Each word permits an all-zero bit pattern.
    let bytes = unsafe { core::slice::from_raw_parts_mut(key.as_mut_ptr().cast::<u8>(), len) };
    crate::traits::ct::zeroize(bytes);
  }
}

/// Replicate the key, nonce and constant words once for all batches of a record.
///
/// # Safety
///
/// The caller must establish NEON support.
#[target_feature(enable = "neon")]
#[inline]
fn fixed_words(key: &[u8; KEY_SIZE], nonce: &[u8; NONCE_SIZE]) -> FixedWords {
  FixedWords([
    vdupq_n_u32(0x6170_7865),
    vdupq_n_u32(0x3320_646e),
    vdupq_n_u32(0x7962_2d32),
    vdupq_n_u32(0x6b20_6574),
    vdupq_n_u32(load_u32_le(&key[0..4])),
    vdupq_n_u32(load_u32_le(&key[4..8])),
    vdupq_n_u32(load_u32_le(&key[8..12])),
    vdupq_n_u32(load_u32_le(&key[12..16])),
    vdupq_n_u32(load_u32_le(&key[16..20])),
    vdupq_n_u32(load_u32_le(&key[20..24])),
    vdupq_n_u32(load_u32_le(&key[24..28])),
    vdupq_n_u32(load_u32_le(&key[28..32])),
    vdupq_n_u32(load_u32_le(&nonce[0..4])),
    vdupq_n_u32(load_u32_le(&nonce[4..8])),
    vdupq_n_u32(load_u32_le(&nonce[8..12])),
  ])
}

/// Emit the 32 groups of 16 keystream bytes at their offsets in one eight-block batch.
///
/// # Safety
///
/// The caller must establish NEON support and the availability of counters `counter..=counter+7`.
#[target_feature(enable = "neon")]
#[inline]
unsafe fn eight_blocks(words: &FixedWords, counter: u32, mut store: impl FnMut(usize, uint32x4_t)) {
  let [c0, c1, c2, c3, k4, k5, k6, k7, k8, k9, k10, k11, n13, n14, n15] = words.0;
  debug_assert!(counter.checked_add(COUNTERS_PER_DOUBLE_BATCH.strict_sub(1)).is_some());

  let mut x0 = c0;
  let mut x1 = c1;
  let mut x2 = c2;
  let mut x3 = c3;
  let mut x4 = k4;
  let mut x5 = k5;
  let mut x6 = k6;
  let mut x7 = k7;
  let mut x8 = k8;
  let mut x9 = k9;
  let mut x10 = k10;
  let mut x11 = k11;
  let counter_words = [
    counter,
    counter.wrapping_add(1),
    counter.wrapping_add(2),
    counter.wrapping_add(3),
  ];
  // SAFETY: `counter_words` is a properly aligned local array with four initialized `u32` lanes.
  let mut x12 = unsafe { vld1q_u32(counter_words.as_ptr()) };
  let mut x13 = n13;
  let mut x14 = n14;
  let mut x15 = n15;

  let mut y0 = c0;
  let mut y1 = c1;
  let mut y2 = c2;
  let mut y3 = c3;
  let mut y4 = k4;
  let mut y5 = k5;
  let mut y6 = k6;
  let mut y7 = k7;
  let mut y8 = k8;
  let mut y9 = k9;
  let mut y10 = k10;
  let mut y11 = k11;
  let counter_words_hi = [
    counter.wrapping_add(4),
    counter.wrapping_add(5),
    counter.wrapping_add(6),
    counter.wrapping_add(7),
  ];
  // SAFETY: `counter_words_hi` is a properly aligned local array with four initialized `u32` lanes.
  let mut y12 = unsafe { vld1q_u32(counter_words_hi.as_ptr()) };
  let mut y13 = n13;
  let mut y14 = n14;
  let mut y15 = n15;

  let ox12 = x12;
  let oy12 = y12;

  macro_rules! double_round_pair {
    () => {{
      quarter_round(&mut x0, &mut x4, &mut x8, &mut x12);
      quarter_round(&mut y0, &mut y4, &mut y8, &mut y12);
      quarter_round(&mut x1, &mut x5, &mut x9, &mut x13);
      quarter_round(&mut y1, &mut y5, &mut y9, &mut y13);
      quarter_round(&mut x2, &mut x6, &mut x10, &mut x14);
      quarter_round(&mut y2, &mut y6, &mut y10, &mut y14);
      quarter_round(&mut x3, &mut x7, &mut x11, &mut x15);
      quarter_round(&mut y3, &mut y7, &mut y11, &mut y15);

      quarter_round(&mut x0, &mut x5, &mut x10, &mut x15);
      quarter_round(&mut y0, &mut y5, &mut y10, &mut y15);
      quarter_round(&mut x1, &mut x6, &mut x11, &mut x12);
      quarter_round(&mut y1, &mut y6, &mut y11, &mut y12);
      quarter_round(&mut x2, &mut x7, &mut x8, &mut x13);
      quarter_round(&mut y2, &mut y7, &mut y8, &mut y13);
      quarter_round(&mut x3, &mut x4, &mut x9, &mut x14);
      quarter_round(&mut y3, &mut y4, &mut y9, &mut y14);
    }};
  }

  double_round_pair!();
  double_round_pair!();
  double_round_pair!();
  double_round_pair!();
  double_round_pair!();
  double_round_pair!();
  double_round_pair!();
  double_round_pair!();
  double_round_pair!();
  double_round_pair!();

  x0 = vaddq_u32(x0, c0);
  x1 = vaddq_u32(x1, c1);
  x2 = vaddq_u32(x2, c2);
  x3 = vaddq_u32(x3, c3);
  x4 = vaddq_u32(x4, k4);
  x5 = vaddq_u32(x5, k5);
  x6 = vaddq_u32(x6, k6);
  x7 = vaddq_u32(x7, k7);
  x8 = vaddq_u32(x8, k8);
  x9 = vaddq_u32(x9, k9);
  x10 = vaddq_u32(x10, k10);
  x11 = vaddq_u32(x11, k11);
  x12 = vaddq_u32(x12, ox12);
  x13 = vaddq_u32(x13, n13);
  x14 = vaddq_u32(x14, n14);
  x15 = vaddq_u32(x15, n15);

  y0 = vaddq_u32(y0, c0);
  y1 = vaddq_u32(y1, c1);
  y2 = vaddq_u32(y2, c2);
  y3 = vaddq_u32(y3, c3);
  y4 = vaddq_u32(y4, k4);
  y5 = vaddq_u32(y5, k5);
  y6 = vaddq_u32(y6, k6);
  y7 = vaddq_u32(y7, k7);
  y8 = vaddq_u32(y8, k8);
  y9 = vaddq_u32(y9, k9);
  y10 = vaddq_u32(y10, k10);
  y11 = vaddq_u32(y11, k11);
  y12 = vaddq_u32(y12, oy12);
  y13 = vaddq_u32(y13, n13);
  y14 = vaddq_u32(y14, n14);
  y15 = vaddq_u32(y15, n15);

  // SAFETY: the entry enables NEON. Each four-block group covers 256 bytes.
  unsafe {
    store_word_group(0, x0, x1, x2, x3, &mut store);
    store_word_group(16, x4, x5, x6, x7, &mut store);
    store_word_group(32, x8, x9, x10, x11, &mut store);
    store_word_group(48, x12, x13, x14, x15, &mut store);
    store_word_group(256, y0, y1, y2, y3, &mut store);
    store_word_group(272, y4, y5, y6, y7, &mut store);
    store_word_group(288, y8, y9, y10, y11, &mut store);
    store_word_group(304, y12, y13, y14, y15, &mut store);
  }
}

/// Transpose four word-major ChaCha vectors into four block-major 16-byte word groups.
///
/// # Safety
///
/// The caller must establish NEON support. The byte offset must permit three further 64-byte strides.
#[inline(always)]
unsafe fn store_word_group(
  offset: usize,
  w0: uint32x4_t,
  w1: uint32x4_t,
  w2: uint32x4_t,
  w3: uint32x4_t,
  store: &mut impl FnMut(usize, uint32x4_t),
) {
  // SAFETY: the caller establishes NEON support for the transpose.
  unsafe {
    let lo01 = vzip1q_u32(w0, w1);
    let hi01 = vzip2q_u32(w0, w1);
    let lo23 = vzip1q_u32(w2, w3);
    let hi23 = vzip2q_u32(w2, w3);

    let block0 = vcombine_u32(vget_low_u32(lo01), vget_low_u32(lo23));
    let block1 = vcombine_u32(vget_high_u32(lo01), vget_high_u32(lo23));
    let block2 = vcombine_u32(vget_low_u32(hi01), vget_low_u32(hi23));
    let block3 = vcombine_u32(vget_high_u32(hi01), vget_high_u32(hi23));

    store(offset, block0);
    store(offset.strict_add(64), block1);
    store(offset.strict_add(128), block2);
    store(offset.strict_add(192), block3);
  }
}

/// XOR one 16-byte portion of the stream into initialized storage.
///
/// # Safety
///
/// The caller must establish NEON support and exclusive access to 16 readable and writable bytes at `ptr`.
#[inline(always)]
unsafe fn xor_in_place(ptr: *mut u8, keystream: uint32x4_t) {
  // SAFETY: the caller provides 16 initialized bytes. These NEON operations permit unaligned addresses.
  unsafe {
    let plaintext = vreinterpretq_u32_u8(vld1q_u8(ptr));
    let ciphertext = veorq_u32(plaintext, keystream);
    vst1q_u8(ptr, vreinterpretq_u8_u32(ciphertext));
  }
}

#[inline(always)]
fn quarter_round(a: &mut uint32x4_t, b: &mut uint32x4_t, c: &mut uint32x4_t, d: &mut uint32x4_t) {
  // SAFETY: this helper is only reached from the NEON-enabled backend.
  unsafe {
    *a = vaddq_u32(*a, *b);
    *d = rotl16(veorq_u32(*d, *a));
    *c = vaddq_u32(*c, *d);
    *b = rotl12(veorq_u32(*b, *c));
    *a = vaddq_u32(*a, *b);
    *d = rotl8(veorq_u32(*d, *a));
    *c = vaddq_u32(*c, *d);
    *b = rotl7(veorq_u32(*b, *c));
  }
}

#[inline(always)]
fn rotl16(value: uint32x4_t) -> uint32x4_t {
  // SAFETY: fixed-lane NEON rotate because:
  // 1. This helper is only reached from the NEON-enabled backend.
  // 2. Reversing 16-bit halves inside each 32-bit lane is exactly a 16-bit rotate.
  // 3. The reinterpret operations preserve bits and accept every `uint32x4_t` value.
  unsafe { vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(value))) }
}

#[inline(always)]
fn rotl12(value: uint32x4_t) -> uint32x4_t {
  // SAFETY: fixed-lane NEON rotate because:
  // 1. This helper is only reached from the NEON-enabled backend.
  // 2. `vsli` forms `(value >> 20) | (value << 12)` without an extra OR.
  // 3. The immediate shifts are compile-time constants in the valid 1..31 range.
  unsafe { vsliq_n_u32(vshrq_n_u32(value, 20), value, 12) }
}

#[inline(always)]
fn rotl8(value: uint32x4_t) -> uint32x4_t {
  // SAFETY: fixed-lane NEON rotate because:
  // 1. This helper is only reached from the NEON-enabled backend.
  // 2. `vsli` forms `(value >> 24) | (value << 8)` without an extra OR.
  // 3. The immediate shifts are compile-time constants in the valid 1..31 range.
  unsafe { vsliq_n_u32(vshrq_n_u32(value, 24), value, 8) }
}

#[inline(always)]
fn rotl7(value: uint32x4_t) -> uint32x4_t {
  // SAFETY: fixed-lane NEON rotate because:
  // 1. This helper is only reached from the NEON-enabled backend.
  // 2. `vsli` forms `(value >> 25) | (value << 7)` without an extra OR.
  // 3. The immediate shifts are compile-time constants in the valid 1..31 range.
  unsafe { vsliq_n_u32(vshrq_n_u32(value, 25), value, 7) }
}
