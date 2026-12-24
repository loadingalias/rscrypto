use core::arch::aarch64::*;

#[cfg(all(feature = "aes-gcm", any(target_os = "macos", target_os = "linux")))]
#[path = "aarch64/asm.rs"]
mod asm;

/// Call the assembly kernel for the direction `OPEN` and the round-key count `N`.
/// Each call is direct, because an indirect call is a constant-time finding.
#[cfg(all(feature = "aes-gcm", any(target_os = "macos", target_os = "linux")))]
macro_rules! gcm_kernel {
  ([$seal_128:ident, $seal_256:ident, $open_128:ident, $open_256:ident $(,)?], $($arg:expr),+ $(,)?) => {{
    const { assert!(N == 11 || N == 15, "an AES-128 or AES-256 schedule") };
    match (OPEN, N) {
      (false, 11) => asm::$seal_128($($arg),+),
      (false, _) => asm::$seal_256($($arg),+),
      (true, 11) => asm::$open_128($($arg),+),
      (true, _) => asm::$open_256($($arg),+),
    }
  }};
}

/// AES round keys stored as `N` × 128-bit NEON vectors for AES-CE: 11 for AES-128 and 15 for AES-256.
#[repr(C, align(16))]
pub(in crate::aead) struct CeRoundKeys<const N: usize> {
  rk: [uint8x16_t; N],
}

/// The AES-128 schedule: 11 round keys, 10 rounds.
#[cfg(any(feature = "aes-gcm", feature = "aes-siv"))]
pub(in crate::aead) type Ce128RoundKeys = CeRoundKeys<11>;

impl<const N: usize> CeRoundKeys<N> {
  /// The blocks of a key of this size. A key of `4k` words starts its schedule with its `k` blocks
  /// and has `4k + 6` rounds.
  const KEY_BLOCKS: usize = N.strict_sub(7).strict_div(4);

  /// Clear all round keys with `ct::zeroize`.
  pub(super) fn zeroize(&mut self) {
    // SAFETY: `self.rk` is a valid, aligned, fully-initialized [uint8x16_t; N].
    // Reinterpreting as a byte slice for zeroization is sound.
    let bytes = unsafe { core::slice::from_raw_parts_mut(self.rk.as_mut_ptr().cast::<u8>(), N.strict_mul(16)) };
    crate::traits::ct::zeroize(bytes);
  }
}

impl<const N: usize> Drop for CeRoundKeys<N> {
  fn drop(&mut self) {
    self.zeroize();
  }
}

/// The blocks of an AES-128 (`N` = 11) or AES-256 (`N` = 15) key, for [`expand_key`]. The second
/// block of an AES-128 key is zero.
#[inline(always)]
pub(super) fn load_key<const N: usize>(key: &[u8]) -> [uint8x16_t; 2] {
  assert_eq!(key.len(), CeRoundKeys::<N>::KEY_BLOCKS.strict_mul(16));
  // SAFETY: NEON is the AArch64 baseline, and each load covers 16 bytes.
  unsafe {
    let mut blocks = [vdupq_n_u8(0); 2];
    for (block, bytes) in blocks.iter_mut().zip(key.as_chunks::<16>().0) {
      *block = vld1q_u8(bytes.as_ptr());
    }
    blocks
  }
}

/// Expand an AES-128 (`N` = 11) or AES-256 (`N` = 15) key into its round keys (FIPS 197 section 5.2).
/// `key` holds its blocks, and AES-128 ignores the second one.
///
/// Each round key is `P(k) ^ s`. `P` adds to each word the words before it, and `k` is the key
/// `KEY_BLOCKS` rounds earlier. `s` is the substituted last word of the key before, in each column.
/// Two facts keep both parts separate, which makes the chain of dependent instructions shorter:
///
/// - `aese` adds its operands before it substitutes, so it takes the key before as its two parts.
/// - `P(P(k))` is `k ^ (k << 64)`, and `P` of a word `w` in each column is `[w, 0, w, 0]`. So `P` of
///   a round key needs only the key `KEY_BLOCKS` rounds before it and its own `s`.
///
/// # Safety
/// The caller must establish AES-CE, and enable it for itself: this function inlines, so that the
/// schedule goes from registers to its final place.
#[inline(always)]
pub(in crate::aead) unsafe fn expand_key<const N: usize>(key: [uint8x16_t; 2]) -> CeRoundKeys<N> {
  // The constant of each group of `KEY_BLOCKS` round keys. Group 0 is the key.
  const RCON: [u64; 11] = [0, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];
  let blocks = CeRoundKeys::<N>::KEY_BLOCKS;

  // SAFETY: the caller establishes the features.
  unsafe {
    let zero = vdupq_n_u8(0);
    let rot_word = vreinterpretq_u8_u32(vdupq_n_u32(0x0c0f_0e0d));
    // `rk[i]` is `prefixes[i] ^ words[i]`.
    let mut prefixes = [zero; N];
    let mut words = [zero; N];
    let mut rk = [zero; N];
    prefixes[..blocks].copy_from_slice(&key[..blocks]);
    rk[..blocks].copy_from_slice(&key[..blocks]);

    // The compiler does not unroll a loop of this length, and then keeps the arrays on the stack.
    macro_rules! rounds {
      ($($round:literal)+) => {$(
        let round: usize = $round;
        let (group, back) = (round.strict_div(blocks), round.strict_sub(blocks));
        let k = if group == 1 {
          // No key comes before the first one. This is the inverse of `P`.
          veorq_u8(key[back], vextq_u8::<12>(zero, key[back]))
        } else {
          rk[back.strict_sub(blocks)]
        };
        let word = vtrn1q_u32(vreinterpretq_u32_u8(words[back]), vreinterpretq_u32_u8(zero));
        prefixes[round] = veorq_u8(veorq_u8(k, vextq_u8::<8>(zero, k)), vreinterpretq_u8_u32(word));
        let (prefix, word) = (prefixes[round.strict_sub(1)], words[round.strict_sub(1)]);
        words[round] = if round.strict_rem(blocks) == 0 {
          // `prefixes[back]` holds the constant of the group before in each word, and `P` applies to it.
          let rcon = RCON[group].strict_mul(0x1_0000_0001) ^ RCON[group.strict_sub(1)];
          prefixes[round] = veorq_u8(prefixes[round], vreinterpretq_u8_u64(vdupq_n_u64(rcon)));
          vaeseq_u8(vqtbl1q_u8(prefix, rot_word), vqtbl1q_u8(word, rot_word))
        } else {
          vaeseq_u8(vreinterpretq_u8_u32(vdupq_laneq_u32::<3>(vreinterpretq_u32_u8(prefix))), word)
        };
        rk[round] = veorq_u8(prefixes[round], words[round]);
      )+};
    }
    if N == 11 {
      rounds!(1 2 3 4 5 6 7 8 9 10);
    } else {
      rounds!(2 3 4 5 6 7 8 9 10 11 12 13 14);
    }
    CeRoundKeys { rk }
  }
}

/// Encrypts one AES state with the expanded AES-CE schedule.
///
/// # Safety
///
/// The caller must ensure the CPU supports the AArch64 `aes` and `neon`
/// features.
#[target_feature(enable = "aes,neon")]
#[inline]
pub(super) unsafe fn encrypt_state_core<const N: usize>(keys: &CeRoundKeys<N>, mut state: uint8x16_t) -> uint8x16_t {
  let k = &keys.rk;
  state = vaesmcq_u8(vaeseq_u8(state, k[0]));
  state = vaesmcq_u8(vaeseq_u8(state, k[1]));
  state = vaesmcq_u8(vaeseq_u8(state, k[2]));
  state = vaesmcq_u8(vaeseq_u8(state, k[3]));
  state = vaesmcq_u8(vaeseq_u8(state, k[4]));
  state = vaesmcq_u8(vaeseq_u8(state, k[5]));
  state = vaesmcq_u8(vaeseq_u8(state, k[6]));
  state = vaesmcq_u8(vaeseq_u8(state, k[7]));
  state = vaesmcq_u8(vaeseq_u8(state, k[8]));
  if N == 15 {
    state = vaesmcq_u8(vaeseq_u8(state, k[9]));
    state = vaesmcq_u8(vaeseq_u8(state, k[10]));
    state = vaesmcq_u8(vaeseq_u8(state, k[11]));
    state = vaesmcq_u8(vaeseq_u8(state, k[12]));
  }
  state = vaeseq_u8(state, k[N.strict_sub(2)]);
  veorq_u8(state, k[N.strict_sub(1)])
}

/// Core block-encrypt logic — target-gated and inlined to avoid register spills.
#[target_feature(enable = "aes,neon")]
#[inline]
/// # Safety
///
/// Caller must ensure the CPU supports `aes` and `neon`, and `block` points
/// to a valid writable AES block.
pub(in crate::aead) unsafe fn encrypt_block_core<const N: usize>(keys: &CeRoundKeys<N>, block: &mut [u8; 16]) {
  // SAFETY: AES-CE AES single-block encryption because:
  // 1. This function has `#[target_feature(enable = "aes,neon")]`.
  // 2. The caller guarantees the current CPU supports AES-CE + NEON.
  // 3. `block` is exactly one writable initialized AES block.
  unsafe {
    let state = encrypt_state_core(keys, vld1q_u8(block.as_ptr()));
    vst1q_u8(block.as_mut_ptr(), state);
  }
}

#[target_feature(enable = "aes,neon")]
#[inline]
/// # Safety
///
/// Caller must ensure the CPU supports `aes` and `neon`.
pub(super) unsafe fn encrypt_4blocks_core<const N: usize>(keys: &CeRoundKeys<N>, blocks: &mut [[u8; 16]; 4]) {
  // SAFETY: four-block AES ECB processing because:
  // 1. This function's caller guarantees AES-CE + NEON availability.
  // 2. `blocks` is a valid mutable reference to exactly four initialized AES blocks.
  // 3. All vector loads and stores use fixed in-bounds block references.
  unsafe {
    let k = &keys.rk;
    let mut s0 = vld1q_u8(blocks[0].as_ptr());
    let mut s1 = vld1q_u8(blocks[1].as_ptr());
    let mut s2 = vld1q_u8(blocks[2].as_ptr());
    let mut s3 = vld1q_u8(blocks[3].as_ptr());

    macro_rules! round4 {
      ($round:expr) => {{
        s0 = vaesmcq_u8(vaeseq_u8(s0, k[$round]));
        s1 = vaesmcq_u8(vaeseq_u8(s1, k[$round]));
        s2 = vaesmcq_u8(vaeseq_u8(s2, k[$round]));
        s3 = vaesmcq_u8(vaeseq_u8(s3, k[$round]));
      }};
    }

    round4!(0);
    round4!(1);
    round4!(2);
    round4!(3);
    round4!(4);
    round4!(5);
    round4!(6);
    round4!(7);
    round4!(8);
    if N == 15 {
      round4!(9);
      round4!(10);
      round4!(11);
      round4!(12);
    }

    s0 = veorq_u8(vaeseq_u8(s0, k[N.strict_sub(2)]), k[N.strict_sub(1)]);
    s1 = veorq_u8(vaeseq_u8(s1, k[N.strict_sub(2)]), k[N.strict_sub(1)]);
    s2 = veorq_u8(vaeseq_u8(s2, k[N.strict_sub(2)]), k[N.strict_sub(1)]);
    s3 = veorq_u8(vaeseq_u8(s3, k[N.strict_sub(2)]), k[N.strict_sub(1)]);

    vst1q_u8(blocks[0].as_mut_ptr(), s0);
    vst1q_u8(blocks[1].as_mut_ptr(), s1);
    vst1q_u8(blocks[2].as_mut_ptr(), s2);
    vst1q_u8(blocks[3].as_mut_ptr(), s3);
  }
}

#[cfg(feature = "aes-gcm-siv")]
#[inline(always)]
/// Build the fixed 96-bit suffix of an AES-GCM-SIV little-endian counter block.
///
/// # Safety
///
/// The caller must execute this function only when AArch64 NEON is available.
unsafe fn gcmsiv_ctr32_base(iv_suffix: &[u8; 12]) -> uint8x16_t {
  let mut block = [0u8; 16];
  block[4..16].copy_from_slice(iv_suffix);
  // SAFETY: GCM-SIV counter template load because:
  // 1. The caller is already inside an AArch64 NEON target scope.
  // 2. `block` is a fully initialized 16-byte counter template.
  // 3. `vld1q_u8` accepts arbitrary alignment for the stack array.
  unsafe { vld1q_u8(block.as_ptr()) }
}

#[cfg(feature = "aes-gcm-siv")]
#[inline(always)]
/// Insert one AES-GCM-SIV counter into the little-endian first lane.
///
/// # Safety
///
/// The caller must execute this function only when AArch64 NEON is available and pass an initialized counter base.
unsafe fn gcmsiv_ctr32_block(base: uint8x16_t, ctr: u32) -> uint8x16_t {
  // SAFETY: GCM-SIV counter lane update because:
  // 1. The caller is inside a NEON target scope.
  // 2. AArch64 is little-endian for supported Rust targets here.
  // 3. Lane 0 maps to bytes 0..4, exactly GCM-SIV's little-endian counter field.
  unsafe { vreinterpretq_u8_u32(vsetq_lane_u32(ctr, vreinterpretq_u32_u8(base), 0)) }
}

/// Derive the keys of one nonce (RFC 8452 section 4) in registers: the message authentication key,
/// and the blocks of the message encryption key for [`expand_key`].
///
/// # Safety
/// Caller must ensure the CPU supports `aes` and `neon`.
#[cfg(feature = "aes-gcm-siv")]
#[target_feature(enable = "aes,neon")]
#[inline]
pub(in crate::aead) unsafe fn gcmsiv_derive_keys<const N: usize>(
  master: &CeRoundKeys<N>,
  nonce: &[u8; 12],
) -> (u128, [uint8x16_t; 2]) {
  // SAFETY: this function enables AES-CE and NEON.
  unsafe {
    let base = gcmsiv_ctr32_base(nonce);
    let mut blocks = [0, 1, 2, 3, 4, 5].map(|counter| gcmsiv_ctr32_block(base, counter));
    // Only AES-256 takes key words from blocks 4 and 5.
    let used = CeRoundKeys::<N>::KEY_BLOCKS.strict_mul(2).strict_add(2);
    let (middle, [penultimate, last]) = master.rk.split_last_chunk().expect("a schedule has more than two keys");
    for round_key in middle {
      for block in &mut blocks[..used] {
        *block = vaesmcq_u8(vaeseq_u8(*block, *round_key));
      }
    }
    for block in &mut blocks[..used] {
      *block = veorq_u8(vaeseq_u8(*block, *penultimate), *last);
    }
    // The low half of each block, in order.
    let [authentication, low, high] = [0, 2, 4].map(|i: usize| {
      let [first, second] = [blocks[i], blocks[i.strict_add(1)]].map(|block| vreinterpretq_u64_u8(block));
      vtrn1q_u64(first, second)
    });
    (
      vreinterpretq_p128_u64(authentication),
      [vreinterpretq_u8_u64(low), vreinterpretq_u8_u64(high)],
    )
  }
}

/// 16 indices for `tbl` from `start`, at most 16. The index of a byte outside the table gives zero.
#[cfg(feature = "aes-gcm")]
#[inline(always)]
fn window(start: usize) -> uint8x16_t {
  const INDICES: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    31,
  ];
  let window = INDICES[start..].first_chunk::<16>().expect("a start of at most 16");
  // SAFETY: NEON is the AArch64 baseline, and the load covers the 16 bytes of `window`.
  unsafe { vld1q_u8(window.as_ptr()) }
}

/// The bytes after the whole blocks of `bytes`, with zero padding.
///
/// A call of this function would make its caller store secret registers, so it always inlines.
#[cfg(feature = "aes-gcm")]
#[inline(always)]
fn padded_rest(bytes: &[u8]) -> uint8x16_t {
  // SAFETY: NEON is the AArch64 baseline, and the load covers the 16 bytes of `last`.
  unsafe {
    match bytes.last_chunk::<16>() {
      Some(last) => vqtbl1q_u8(vld1q_u8(last.as_ptr()), window(16usize.strict_sub(bytes.len() % 16))),
      None => vreinterpretq_u8_p128(super::super::ghash::padded_block(bytes).to_be()),
    }
  }
}

/// Seal or open `data` in place after its first `done` bytes, which are whole blocks, in one pass.
///
/// This folds the padded `aad` and then the padded ciphertext into the GHASH value `acc`, a big-endian
/// number. The length block, if given, ends the message, and `acc` then becomes the tag.
/// `counter_block` is the block of the first counter after `done`.
///
/// The AES states do not depend on each other, so an out-of-order CPU overlaps them, and the GHASH
/// products share their reductions.
///
/// Out of line, so that no caller has to save the round keys and GHASH powers, which this function
/// holds in registers. Review its emitted code for spills on each target.
///
/// # Safety
/// The CPU must support AES and PMULL.
#[cfg(feature = "aes-gcm")]
#[expect(
  clippy::too_many_arguments,
  reason = "a kernel boundary: keys, counter, GHASH state, and the parts of the message"
)]
#[target_feature(enable = "aes,neon")]
#[inline(never)]
pub(in crate::aead) fn gcm_pass<const N: usize, const OPEN: bool>(
  keys: &CeRoundKeys<N>,
  h_powers_rev: &[u128; 8],
  counter_block: &[u8; 16],
  acc: &mut u128,
  aad: &[u8],
  data: &mut [u8],
  done: usize,
  lengths: Option<&[u8; 16]>,
) {
  let blocks = aad
    .len()
    .div_ceil(16)
    .strict_add(data.len().strict_sub(done).div_ceil(16));
  let blocks = blocks.strict_add(usize::from(lengths.is_some()));
  let mut ghash = super::super::polyval::Aarch64Ghash::new(h_powers_rev, *acc, blocks);
  // SAFETY: this function enables AES and NEON, and each load and store covers one complete block.
  unsafe {
    // The counter is a word in native byte order, so that an addition counts a block.
    let mut counter = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(counter_block.as_ptr())));
    let encrypt = |counter| encrypt_state_core(keys, vrev32q_u8(vreinterpretq_u8_u32(counter)));
    // The mask of the tag comes first. After the GHASH, it would delay the end of the message.
    let mask = match lengths {
      Some(_) => encrypt(vsetq_lane_u32::<3>(1, counter)),
      None => vdupq_n_u8(0),
    };

    let (blocks, rest) = aad.as_chunks::<16>();
    for block in blocks {
      ghash.absorb(vld1q_u8(block.as_ptr()));
    }
    if !rest.is_empty() {
      ghash.absorb(padded_rest(aad));
    }

    let rest = data.len() % 16;
    // This load comes before the stores of the loop. A load of recent stores in parts would wait for them.
    let last_input = if rest == 0 { vdupq_n_u8(0) } else { padded_rest(data) };
    for block in data[done..].as_chunks_mut::<16>().0 {
      let input = vld1q_u8(block.as_ptr());
      let output = veorq_u8(input, encrypt(counter));
      vst1q_u8(block.as_mut_ptr(), output);
      ghash.absorb(if OPEN { input } else { output });
      counter = vaddq_u32(counter, vsetq_lane_u32::<3>(1, vdupq_n_u32(0)));
    }
    if rest != 0 {
      // The unused keystream stays in its register.
      let used = vcltq_u8(window(16usize.strict_sub(rest)), vdupq_n_u8(16));
      let output = veorq_u8(last_input, vandq_u8(encrypt(counter), used));
      ghash.absorb(if OPEN { last_input } else { output });
      if data.len() < 16 {
        let mut output = vreinterpretq_p128_u8(output);
        for byte in data {
          *byte = output.to_le_bytes()[0];
          output >>= 8;
        }
      } else {
        // One store covers the end of the block before and the last bytes. `data` has at least 16
        // bytes and thus a whole block before its rest.
        let end = data.as_mut_ptr().add(data.len());
        let before = vld1q_u8(end.sub(rest).sub(16));
        vst1q_u8(end.sub(16), vqtbl2q_u8(uint8x16x2_t(before, output), window(rest)));
      }
    }

    if let Some(lengths) = lengths {
      ghash.absorb(vld1q_u8(lengths.as_ptr()));
    }
    *acc = ghash.finish(mask);
  }
}

/// Seal or open every whole 128-byte batch of `len` bytes from `input` into `output` with the widest
/// assembly kernel, and fold the ciphertext into `acc`. Returns the length of the batches.
///
/// # Safety
///
/// The caller must ensure AES, PMULL, and NEON are available; `input` is valid for `len` reads and `output` for `len`
/// writes; the two are equal or disjoint; and the round keys, counter block, accumulator, and GHASH tables belong to
/// the same GCM key and message.
#[cfg(all(feature = "aes-gcm", any(target_os = "macos", target_os = "linux")))]
#[target_feature(enable = "aes,neon")]
#[inline]
pub(in crate::aead) unsafe fn gcm_batches<const N: usize, const OPEN: bool>(
  keys: &CeRoundKeys<N>,
  tables: &super::Aarch64GcmTables<'_>,
  counter_block: &[u8; 16],
  acc: &mut u128,
  input: *const u8,
  output: *mut u8,
  len: usize,
) -> usize {
  let counter = u32::from_be_bytes(*counter_block.last_chunk().expect("a 4-byte counter"));
  let mut state = asm::AesGcmAarch64State::new(*acc, counter, input);
  // SAFETY: the caller establishes AES/PMULL/NEON, both ranges, and the key's tables. EOR3 has its own runtime check.
  // Each kernel reads one batch before it writes that batch, and reports its exact processed byte count.
  unsafe {
    // While another thread computes the key's 16-power window, the 8-block kernel runs.
    if crate::platform::caps().has(crate::platform::caps::aarch64::PMULL_EOR3_READY)
      && let Some((powers, pair)) = tables.powers.batch_tables()
    {
      gcm_kernel!(
        [
          rscrypto_aes128_gcm_seal_16x_eor3_aarch64,
          rscrypto_aes256_gcm_seal_16x_eor3_aarch64,
          rscrypto_aes128_gcm_open_16x_eor3_aarch64,
          rscrypto_aes256_gcm_open_16x_eor3_aarch64,
        ],
        keys.rk.as_ptr().cast::<u8>(),
        counter_block.as_ptr(),
        output,
        len,
        powers.as_ptr(),
        super::aarch64_mid_powers(pair),
        pair.as_ptr(),
        &raw mut state,
      );
    } else {
      gcm_kernel!(
        [
          rscrypto_aes128_gcm_seal_8x_aarch64,
          rscrypto_aes256_gcm_seal_8x_aarch64,
          rscrypto_aes128_gcm_open_8x_aarch64,
          rscrypto_aes256_gcm_open_8x_aarch64,
        ],
        keys.rk.as_ptr().cast::<u8>(),
        counter_block.as_ptr(),
        output,
        len,
        tables.h_powers_rev_8.as_ptr(),
        &raw mut state,
      );
    }
  }
  *acc = state.acc();
  state.processed
}

/// Encrypt four AES GCM-SIV counter blocks and XOR them into `data`.
///
/// # Safety
///
/// Caller must ensure the CPU supports `aes` and `neon`, `data` has at least
/// 64 writable bytes, and `iv_suffix` is bytes 4..16 of the SIV counter block.
#[cfg(feature = "aes-gcm-siv")]
#[target_feature(enable = "aes,neon")]
#[inline]
pub(in crate::aead) unsafe fn encrypt_ctr32_le_xor_4blocks_core<const N: usize>(
  keys: &CeRoundKeys<N>,
  iv_suffix: &[u8; 12],
  ctr: u32,
  data: &mut [u8],
) {
  debug_assert!(data.len() >= 64);

  // SAFETY: four-block AES-GCM-SIV CTR processing because:
  // 1. This function's caller guarantees AES-CE + NEON availability.
  // 2. `data` has at least 64 writable bytes; all loads/stores use fixed 16-byte offsets within that
  //    range.
  // 3. Counter blocks are initialized before loading into vector registers.
  unsafe {
    let k = &keys.rk;
    let base = gcmsiv_ctr32_base(iv_suffix);
    let mut s0 = gcmsiv_ctr32_block(base, ctr);
    let mut s1 = gcmsiv_ctr32_block(base, ctr.wrapping_add(1));
    let mut s2 = gcmsiv_ctr32_block(base, ctr.wrapping_add(2));
    let mut s3 = gcmsiv_ctr32_block(base, ctr.wrapping_add(3));

    macro_rules! round4 {
      ($round:expr) => {{
        s0 = vaesmcq_u8(vaeseq_u8(s0, k[$round]));
        s1 = vaesmcq_u8(vaeseq_u8(s1, k[$round]));
        s2 = vaesmcq_u8(vaeseq_u8(s2, k[$round]));
        s3 = vaesmcq_u8(vaeseq_u8(s3, k[$round]));
      }};
    }

    round4!(0);
    round4!(1);
    round4!(2);
    round4!(3);
    round4!(4);
    round4!(5);
    round4!(6);
    round4!(7);
    round4!(8);
    if N == 15 {
      round4!(9);
      round4!(10);
      round4!(11);
      round4!(12);
    }

    s0 = veorq_u8(vaeseq_u8(s0, k[N.strict_sub(2)]), k[N.strict_sub(1)]);
    s1 = veorq_u8(vaeseq_u8(s1, k[N.strict_sub(2)]), k[N.strict_sub(1)]);
    s2 = veorq_u8(vaeseq_u8(s2, k[N.strict_sub(2)]), k[N.strict_sub(1)]);
    s3 = veorq_u8(vaeseq_u8(s3, k[N.strict_sub(2)]), k[N.strict_sub(1)]);

    let p0 = vld1q_u8(data.as_ptr());
    let p1 = vld1q_u8(data.as_ptr().add(16));
    let p2 = vld1q_u8(data.as_ptr().add(32));
    let p3 = vld1q_u8(data.as_ptr().add(48));
    vst1q_u8(data.as_mut_ptr(), veorq_u8(p0, s0));
    vst1q_u8(data.as_mut_ptr().add(16), veorq_u8(p1, s1));
    vst1q_u8(data.as_mut_ptr().add(32), veorq_u8(p2, s2));
    vst1q_u8(data.as_mut_ptr().add(48), veorq_u8(p3, s3));
  }
}

/// Encrypt eight AES GCM-SIV counter blocks and XOR them into `data`.
///
/// # Safety
///
/// Caller must ensure the CPU supports `aes` and `neon`, `data` has at least
/// 128 writable bytes, and `iv_suffix` is bytes 4..16 of the SIV counter block.
#[cfg(feature = "aes-gcm-siv")]
#[target_feature(enable = "aes,neon")]
#[inline]
pub(in crate::aead) unsafe fn encrypt_ctr32_le_xor_8blocks_core<const N: usize>(
  keys: &CeRoundKeys<N>,
  iv_suffix: &[u8; 12],
  ctr: u32,
  data: &mut [u8],
) {
  debug_assert!(data.len() >= 128);

  // SAFETY: eight-block AES-GCM-SIV CTR processing because:
  // 1. This function's caller guarantees AES-CE + NEON availability.
  // 2. `data` has at least 128 writable bytes; all loads/stores use fixed 16-byte offsets within that
  //    range.
  // 3. Counter blocks are initialized before loading into vector registers.
  unsafe {
    let k = &keys.rk;
    let base = gcmsiv_ctr32_base(iv_suffix);
    let mut s0 = gcmsiv_ctr32_block(base, ctr);
    let mut s1 = gcmsiv_ctr32_block(base, ctr.wrapping_add(1));
    let mut s2 = gcmsiv_ctr32_block(base, ctr.wrapping_add(2));
    let mut s3 = gcmsiv_ctr32_block(base, ctr.wrapping_add(3));
    let mut s4 = gcmsiv_ctr32_block(base, ctr.wrapping_add(4));
    let mut s5 = gcmsiv_ctr32_block(base, ctr.wrapping_add(5));
    let mut s6 = gcmsiv_ctr32_block(base, ctr.wrapping_add(6));
    let mut s7 = gcmsiv_ctr32_block(base, ctr.wrapping_add(7));

    macro_rules! round8 {
      ($round:expr) => {{
        s0 = vaesmcq_u8(vaeseq_u8(s0, k[$round]));
        s1 = vaesmcq_u8(vaeseq_u8(s1, k[$round]));
        s2 = vaesmcq_u8(vaeseq_u8(s2, k[$round]));
        s3 = vaesmcq_u8(vaeseq_u8(s3, k[$round]));
        s4 = vaesmcq_u8(vaeseq_u8(s4, k[$round]));
        s5 = vaesmcq_u8(vaeseq_u8(s5, k[$round]));
        s6 = vaesmcq_u8(vaeseq_u8(s6, k[$round]));
        s7 = vaesmcq_u8(vaeseq_u8(s7, k[$round]));
      }};
    }

    round8!(0);
    round8!(1);
    round8!(2);
    round8!(3);
    round8!(4);
    round8!(5);
    round8!(6);
    round8!(7);
    round8!(8);
    if N == 15 {
      round8!(9);
      round8!(10);
      round8!(11);
      round8!(12);
    }

    s0 = veorq_u8(vaeseq_u8(s0, k[N.strict_sub(2)]), k[N.strict_sub(1)]);
    s1 = veorq_u8(vaeseq_u8(s1, k[N.strict_sub(2)]), k[N.strict_sub(1)]);
    s2 = veorq_u8(vaeseq_u8(s2, k[N.strict_sub(2)]), k[N.strict_sub(1)]);
    s3 = veorq_u8(vaeseq_u8(s3, k[N.strict_sub(2)]), k[N.strict_sub(1)]);
    s4 = veorq_u8(vaeseq_u8(s4, k[N.strict_sub(2)]), k[N.strict_sub(1)]);
    s5 = veorq_u8(vaeseq_u8(s5, k[N.strict_sub(2)]), k[N.strict_sub(1)]);
    s6 = veorq_u8(vaeseq_u8(s6, k[N.strict_sub(2)]), k[N.strict_sub(1)]);
    s7 = veorq_u8(vaeseq_u8(s7, k[N.strict_sub(2)]), k[N.strict_sub(1)]);

    let p0 = vld1q_u8(data.as_ptr());
    let p1 = vld1q_u8(data.as_ptr().add(16));
    let p2 = vld1q_u8(data.as_ptr().add(32));
    let p3 = vld1q_u8(data.as_ptr().add(48));
    let p4 = vld1q_u8(data.as_ptr().add(64));
    let p5 = vld1q_u8(data.as_ptr().add(80));
    let p6 = vld1q_u8(data.as_ptr().add(96));
    let p7 = vld1q_u8(data.as_ptr().add(112));
    vst1q_u8(data.as_mut_ptr(), veorq_u8(p0, s0));
    vst1q_u8(data.as_mut_ptr().add(16), veorq_u8(p1, s1));
    vst1q_u8(data.as_mut_ptr().add(32), veorq_u8(p2, s2));
    vst1q_u8(data.as_mut_ptr().add(48), veorq_u8(p3, s3));
    vst1q_u8(data.as_mut_ptr().add(64), veorq_u8(p4, s4));
    vst1q_u8(data.as_mut_ptr().add(80), veorq_u8(p5, s5));
    vst1q_u8(data.as_mut_ptr().add(96), veorq_u8(p6, s6));
    vst1q_u8(data.as_mut_ptr().add(112), veorq_u8(p7, s7));
  }
}

/// Encrypt a single 16-byte block using AES with AES-CE.
///
/// ARM's `AESE` instruction performs XOR(state, key) → SubBytes → ShiftRows.
/// Combined with `AESMC` (MixColumns), each middle round is a single
/// `AESMC(AESE(state, K[i]))` pair. The final round omits MixColumns.
///
/// # Safety
/// Caller must ensure the CPU supports AES-CE (`target_feature = "aes"`).
#[target_feature(enable = "aes,neon")]
pub(super) unsafe fn encrypt_block<const N: usize>(keys: &CeRoundKeys<N>, block: &mut [u8; 16]) {
  // SAFETY: target_feature gate guarantees AES-CE + NEON.
  unsafe { encrypt_block_core(keys, block) }
}

#[cfg(feature = "aes-gcm")]
/// Encrypt one block and return only its first five bytes.
///
/// The unused eleven output bytes remain in the vector state and are never
/// materialized in addressable memory.
///
/// # Safety
/// Caller must ensure the CPU supports AES-CE (`target_feature = "aes"`).
#[target_feature(enable = "aes,neon")]
pub(super) unsafe fn encrypt_block_prefix_5<const N: usize>(keys: &CeRoundKeys<N>, block: &[u8; 16]) -> [u8; 5] {
  // SAFETY: target_feature gate guarantees AES-CE + NEON. The fixed-size input
  // supplies one complete block load; lane extraction reads only the low eight
  // bytes of the initialized encrypted state.
  unsafe {
    let state = encrypt_state_core(keys, vld1q_u8(block.as_ptr()));
    let prefix = vgetq_lane_u64(vreinterpretq_u64_u8(state), 0).to_le_bytes();
    [prefix[0], prefix[1], prefix[2], prefix[3], prefix[4]]
  }
}

/// XOR a serial block stream into `state` and AES-128-encrypt after every block.
///
/// # Safety
/// Caller must ensure the CPU supports AES-CE and NEON.
#[cfg(feature = "aes-siv")]
#[target_feature(enable = "aes,neon")]
pub(super) unsafe fn xor_encrypt_blocks_128(keys: &Ce128RoundKeys, state: &mut [u8; 16], blocks: &[[u8; 16]]) {
  // SAFETY: AES-CE + NEON are enabled. Every load covers one complete initialized block, the
  // final store covers the complete state, and the loop count depends only on public length.
  unsafe {
    let mut chain = vld1q_u8(state.as_ptr());
    for block in blocks {
      chain = veorq_u8(chain, vld1q_u8(block.as_ptr()));
      chain = encrypt_state_core(keys, chain);
    }
    vst1q_u8(state.as_mut_ptr(), chain);
  }
}

/// Run a sequence of dependent AES-128 blocks inside the AES-CE target-feature scope.
///
/// # Safety
/// Caller must ensure the CPU supports AES-CE (`target_feature = "aes"`).
#[cfg(feature = "aes-gcm")]
#[target_feature(enable = "aes,neon")]
pub(super) unsafe fn serial_128<W: super::Aes128Serial>(keys: &Ce128RoundKeys, work: W) -> W::Output {
  // SAFETY: the closure inherits this function's AES-CE + NEON scope. Each load and store covers
  // one complete 16-byte block value.
  work.run(|block| unsafe {
    let mut output = [0u8; 16];
    vst1q_u8(output.as_mut_ptr(), encrypt_state_core(keys, vld1q_u8(block.as_ptr())));
    output
  })
}

/// Expand an AES-128 key into the schedule of the equivalent inverse cipher (FIPS 197 section 5.3.5).
///
/// The schedule is the encryption schedule reversed, with InvMixColumns applied to the nine middle
/// round keys. `aesd` adds its key before InvShiftRows and InvSubBytes, and `aesimc` follows it, so
/// each middle round needs InvMixColumns of its key.
///
/// # Safety
/// The CPU must support AES and PMULL.
#[cfg(feature = "aes-gcm")]
#[target_feature(enable = "aes,neon")]
pub(super) fn expand_decrypt_key_128(key: &[u8; 16]) -> Ce128RoundKeys {
  // SAFETY: this function enables AES-CE and NEON.
  let mut keys: Ce128RoundKeys = unsafe { expand_key(load_key::<11>(key)) };
  keys.rk.reverse();
  for round_key in &mut keys.rk[1..10] {
    *round_key = vaesimcq_u8(*round_key);
  }
  keys
}

/// Decrypt a single 16-byte block using AES-128 with AES-CE.
///
/// # Safety
/// Caller must ensure the CPU supports AES-CE (`target_feature = "aes"`), and `keys` must come
/// from [`expand_decrypt_key_128`].
#[cfg(feature = "aes-gcm")]
#[target_feature(enable = "aes,neon")]
pub(super) unsafe fn decrypt_block_128(keys: &Ce128RoundKeys, block: &mut [u8; 16]) {
  // SAFETY: target_feature gate guarantees AES-CE + NEON. The fixed-size block
  // supplies one complete load and store.
  unsafe {
    let k = &keys.rk;
    let mut state = vld1q_u8(block.as_ptr());
    state = vaesimcq_u8(vaesdq_u8(state, k[0]));
    state = vaesimcq_u8(vaesdq_u8(state, k[1]));
    state = vaesimcq_u8(vaesdq_u8(state, k[2]));
    state = vaesimcq_u8(vaesdq_u8(state, k[3]));
    state = vaesimcq_u8(vaesdq_u8(state, k[4]));
    state = vaesimcq_u8(vaesdq_u8(state, k[5]));
    state = vaesimcq_u8(vaesdq_u8(state, k[6]));
    state = vaesimcq_u8(vaesdq_u8(state, k[7]));
    state = vaesimcq_u8(vaesdq_u8(state, k[8]));
    state = vaesdq_u8(state, k[9]);
    vst1q_u8(block.as_mut_ptr(), veorq_u8(state, k[10]));
  }
}
