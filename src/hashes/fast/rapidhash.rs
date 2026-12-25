//! RapidHash V3 (**NOT CRYPTO**).
//!
//! The portable, safe Rust implementation is the sole semantic authority.

use crate::traits::FastHash;

mod stream;

pub use stream::{RapidHasher, RapidRandomState, RapidSeededState, RapidStreamHasher};

const DEFAULT_SECRETS: [u64; 7] = [
  0x2d35_8dcc_aa6c_78a5,
  0x8bb8_4b93_962e_acc9,
  0x4b33_a62e_d433_d4a3,
  0x4d5a_2da5_1de1_aa47,
  0xa076_1d64_78bd_642f,
  0xe703_7ed1_a0b4_28db,
  0x90ed_1765_281c_388c,
];

struct RapidSecrets {
  seed: u64,
  words: [u64; 7],
}

impl RapidSecrets {
  #[inline(always)]
  const fn cpp(seed: u64) -> Self {
    Self {
      seed: rapidhash_seed_cpp(seed),
      words: DEFAULT_SECRETS,
    }
  }

  #[inline]
  const fn derived(seed: u64, word0: u64) -> Self {
    let mut words = [0; 7];
    words[0] = word0;
    words[1] = premix_seed(words[0], 1);
    words[2] = premix_seed(words[1], 2);
    words[3] = premix_seed(words[2], 3);
    words[4] = premix_seed(words[3], 4);
    words[5] = premix_seed(words[4], 5);
    words[6] = premix_seed(words[5], 6);
    Self { seed, words }
  }
}

const DEFAULT_RAPID_SECRETS: RapidSecrets = RapidSecrets::cpp(0);

/// Standard, portable RapidHash V3 with a 64-bit output.
#[derive(Clone, Debug, Default)]
pub struct RapidHash64;

impl RapidHash64 {
  /// Hash `data` with the C++-compatible default seed.
  #[inline]
  #[must_use]
  pub const fn hash(data: &[u8]) -> u64 {
    rapidhash_core(data, DEFAULT_RAPID_SECRETS.seed, &DEFAULT_RAPID_SECRETS.words)
  }

  /// Hash `data` with the C++-compatible V3 seed schedule.
  ///
  /// The seed is not a key. Every seed keeps RapidHash's public secrets, so
  /// families of inputs share one hash under every seed, and a secret seed does
  /// not resist hash flooding. Hash keys that an attacker can choose with
  /// [`RapidRandomState`].
  #[inline]
  #[must_use]
  pub const fn hash_with_seed(seed: u64, data: &[u8]) -> u64 {
    let state = RapidSecrets::cpp(seed);
    rapidhash_core(data, state.seed, &state.words)
  }
}

impl FastHash for RapidHash64 {
  const OUTPUT_SIZE: usize = 8;
  type Output = u64;
  type Seed = u64;

  #[inline]
  fn hash(data: &[u8]) -> Self::Output {
    Self::hash(data)
  }

  #[inline]
  fn hash_with_seed(seed: Self::Seed, data: &[u8]) -> Self::Output {
    Self::hash_with_seed(seed, data)
  }
}

#[inline(always)]
const fn read_u32_le(input: &[u8], offset: usize) -> u32 {
  let Some((_, tail)) = input.split_at_checked(offset) else {
    return 0;
  };
  let Some(bytes) = tail.first_chunk::<4>() else {
    return 0;
  };
  u32::from_le_bytes(*bytes)
}

#[inline(always)]
const fn read_u64_le(input: &[u8], offset: usize) -> u64 {
  let Some((_, tail)) = input.split_at_checked(offset) else {
    return 0;
  };
  let Some(bytes) = tail.first_chunk::<8>() else {
    return 0;
  };
  u64::from_le_bytes(*bytes)
}

#[inline(always)]
const fn u128_words(value: u128) -> (u64, u64) {
  let bytes = value.to_le_bytes();
  let low = u64::from_le_bytes([
    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
  ]);
  let high = u64::from_le_bytes([
    bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
  ]);
  (low, high)
}

#[inline(always)]
const fn rapid_mum(a: u64, b: u64) -> (u64, u64) {
  let product = (a as u128).wrapping_mul(b as u128);
  u128_words(product)
}

#[inline(always)]
const fn rapid_mix(a: u64, b: u64) -> u64 {
  let product = (a as u128).wrapping_mul(b as u128);
  let (low, high) = u128_words(product);
  low ^ high
}

#[inline(always)]
const fn rapidhash_seed_cpp(seed: u64) -> u64 {
  seed ^ rapid_mix(seed ^ DEFAULT_SECRETS[2], DEFAULT_SECRETS[1])
}

#[inline]
const fn premix_seed(mut seed: u64, index: usize) -> u64 {
  seed ^= rapid_mix(seed ^ DEFAULT_SECRETS[2], DEFAULT_SECRETS[index]);

  if seed & (0xffff << 48) == 0 {
    seed |= 1 << 63;
  }
  if seed & (0xffff << 24) == 0 {
    seed |= 1 << 31;
  }
  if seed & 0xffff == 0 {
    seed |= 1;
  }
  seed
}

#[inline(always)]
const fn rapidhash_finish(a: u64, b: u64, remainder: u64, secrets: &[u64; 7]) -> u64 {
  rapid_mix(a ^ 0xaaaa_aaaa_aaaa_aaaa, b ^ secrets[1] ^ remainder)
}

#[inline(always)]
const fn rapidhash_core(data: &[u8], seed: u64, secrets: &[u64; 7]) -> u64 {
  if data.len() <= 16 {
    rapidhash_short(data, seed, secrets)
  } else if data.len() <= 112 {
    rapidhash_tail(data, 0, seed, secrets)
  } else {
    rapidhash_core_large(data, seed, secrets)
  }
}

/// Hash at most 16 bytes.
#[inline(always)]
const fn rapidhash_short(data: &[u8], mut seed: u64, secrets: &[u64; 7]) -> u64 {
  let mut a = 0u64;
  let mut b = 0u64;

  if data.len() >= 4 {
    seed ^= data.len() as u64;
    if data.len() >= 8 {
      a = read_u64_le(data, 0);
      b = read_u64_le(data, data.len().strict_sub(8));
    } else {
      a = read_u32_le(data, 0) as u64;
      b = read_u32_le(data, data.len().strict_sub(4)) as u64;
    }
  } else if !data.is_empty() {
    a = ((data[0] as u64) << 45) | data[data.len().strict_sub(1)] as u64;
    b = data[data.len() >> 1] as u64;
  }

  a ^= secrets[1];
  b ^= seed;
  (a, b) = rapid_mum(a, b);
  rapidhash_finish(a, b, data.len() as u64, secrets)
}

// Keep the large-input schedule out of short-input callers.
#[inline(never)]
const fn rapidhash_core_large(data: &[u8], seed: u64, secrets: &[u64; 7]) -> u64 {
  let (lanes, tail) = mix_chunks([seed; 7], data, secrets);
  rapidhash_tail(data, data.len().strict_sub(tail.len()), merge_lanes(lanes), secrets)
}

/// Mix `data` into the lanes until 1 to 112 bytes remain. Return the lanes and the rest.
#[inline(always)]
const fn mix_chunks<'a>(mut lanes: [u64; 7], mut data: &'a [u8], secrets: &[u64; 7]) -> ([u64; 7], &'a [u8]) {
  while data.len() > 224 {
    let (chunks, rest) = data.split_at(224);
    // Two chunks of one lane at a time need fewer registers, which x86-64 lacks. On Graviton4,
    // this order takes 7% more time.
    lanes = if cfg!(target_arch = "x86_64") {
      mix_lanes::<2>(lanes, chunks, secrets)
    } else {
      let (first, second) = chunks.split_at(112);
      mix_lanes::<1>(mix_lanes::<1>(lanes, first, secrets), second, secrets)
    };
    data = rest;
  }
  if data.len() > 112 {
    let (chunk, rest) = data.split_at(112);
    lanes = mix_lanes::<1>(lanes, chunk, secrets);
    data = rest;
  }
  (lanes, data)
}

/// Mix `CHUNKS` chunks of 112 bytes. The lanes pass by value: lanes that stay in memory make the
/// compiler pack them into vectors around each scalar multiplication.
#[inline(always)]
const fn mix_lanes<const CHUNKS: usize>(lanes: [u64; 7], data: &[u8], secrets: &[u64; 7]) -> [u64; 7] {
  let [lane0, lane1, lane2, lane3, lane4, lane5, lane6] = lanes;
  [
    mix_lane::<CHUNKS>(lane0, data, 0, secrets[0]),
    mix_lane::<CHUNKS>(lane1, data, 16, secrets[1]),
    mix_lane::<CHUNKS>(lane2, data, 32, secrets[2]),
    mix_lane::<CHUNKS>(lane3, data, 48, secrets[3]),
    mix_lane::<CHUNKS>(lane4, data, 64, secrets[4]),
    mix_lane::<CHUNKS>(lane5, data, 80, secrets[5]),
    mix_lane::<CHUNKS>(lane6, data, 96, secrets[6]),
  ]
}

/// Mix one lane through all chunks.
#[inline(always)]
const fn mix_lane<const CHUNKS: usize>(mut lane: u64, data: &[u8], offset: usize, secret: u64) -> u64 {
  let mut chunk = 0;
  while chunk < CHUNKS {
    lane = mix_block(lane, data, chunk.strict_mul(112).strict_add(offset), secret);
    chunk = chunk.strict_add(1);
  }
  lane
}

/// Mix the 16 bytes at `offset` into `lane`. The second word loads first: the compiler orders the
/// factors by their loads, and this order saves a register copy for each multiplication on x86-64.
#[inline(always)]
const fn mix_block(lane: u64, data: &[u8], offset: usize, secret: u64) -> u64 {
  let lane = lane ^ read_u64_le(data, offset.strict_add(8));
  rapid_mix(read_u64_le(data, offset) ^ secret, lane)
}

#[inline(always)]
const fn merge_lanes(lanes: [u64; 7]) -> u64 {
  let [lane0, lane1, lane2, lane3, lane4, lane5, lane6] = lanes;
  (lane0 ^ lane1) ^ (lane2 ^ lane3) ^ (lane4 ^ lane5) ^ lane6
}

/// Hash the last 1 to 112 bytes, from `offset`. `data` holds at least 16 bytes.
#[inline(always)]
const fn rapidhash_tail(data: &[u8], offset: usize, mut seed: u64, secrets: &[u64; 7]) -> u64 {
  let remainder = data.len().strict_sub(offset);
  if remainder > 16 {
    seed = mix_block(seed, data, offset, secrets[2]);
    if remainder > 32 {
      seed = mix_block(seed, data, offset.strict_add(16), secrets[2]);
      if remainder > 48 {
        seed = mix_block(seed, data, offset.strict_add(32), secrets[1]);
        if remainder > 64 {
          seed = mix_block(seed, data, offset.strict_add(48), secrets[1]);
          if remainder > 80 {
            seed = mix_block(seed, data, offset.strict_add(64), secrets[2]);
            if remainder > 96 {
              seed = mix_block(seed, data, offset.strict_add(80), secrets[1]);
            }
          }
        }
      }
    }
  }

  let mut a = read_u64_le(data, data.len().strict_sub(16)) ^ remainder as u64;
  let mut b = read_u64_le(data, data.len().strict_sub(8));
  a ^= secrets[1];
  b ^= seed;
  (a, b) = rapid_mum(a, b);
  rapidhash_finish(a, b, remainder as u64, secrets)
}

#[cfg(test)]
mod tests {
  use alloc::vec::Vec;

  #[cfg(not(miri))]
  use proptest::prelude::*;

  use super::{DEFAULT_SECRETS, RapidHash64};

  const CONST_EMPTY: u64 = RapidHash64::hash(b"");
  const CONST_SEEDED: u64 = RapidHash64::hash_with_seed(42, b"const RapidHash");

  fn data(len: usize) -> Vec<u8> {
    (0..len)
      .map(|i| i.wrapping_mul(131).wrapping_add(17).to_le_bytes()[0])
      .collect()
  }

  fn reference(seed: u64, data: &[u8]) -> u64 {
    let secrets = rapidhash::v3::RapidSecrets::seed_cpp(seed);
    rapidhash::v3::rapidhash_v3_seeded(data, &secrets)
  }

  #[test]
  fn const_hashes_match_runtime_and_reference() {
    assert_eq!(CONST_EMPTY, reference(0, b""));
    assert_eq!(CONST_SEEDED, reference(42, b"const RapidHash"));
  }

  #[test]
  fn boundary_lengths_match_reference() {
    cfg_select! {
      miri => {
        let lengths = [0, 1, 3, 4, 7, 8, 16, 17, 32, 48, 64, 80, 96, 112, 113, 224, 225, 512];
      }
      _ => {
        let lengths: Vec<usize> = (0..=512).collect();
      }
    }

    for seed in [0, 1, u64::MAX, 0x243f_6a88_85a3_08d3] {
      for len in lengths.iter().copied() {
        let input = data(len);
        assert_eq!(
          RapidHash64::hash_with_seed(seed, &input),
          reference(seed, &input),
          "seed={seed:#x}, len={len}"
        );
      }
    }
  }

  /// A seed never changes RapidHash's public secrets. A key whose final multiply word cancels
  /// `secrets[1]` zeroes that product, so each length has one hash for every seed and every
  /// other byte. The seeded APIs document this; a change that claims more must change this test.
  #[test]
  fn seed_does_not_separate_public_secret_families() {
    for len in [16usize, 24, 64, 112] {
      let word = DEFAULT_SECRETS[1] ^ if len > 16 { len as u64 } else { 0 };
      let at = len.strict_sub(16);
      let key = |fill: u8| {
        let mut key = alloc::vec![fill; len];
        key[at..at.strict_add(8)].copy_from_slice(&word.to_le_bytes());
        key
      };
      let expected = RapidHash64::hash_with_seed(0, &key(0));
      for seed in [1, u64::MAX, 0x243f_6a88_85a3_08d3] {
        for fill in [0x00, 0x5a, 0xff] {
          assert_eq!(
            RapidHash64::hash_with_seed(seed, &key(fill)),
            expected,
            "len={len}, seed={seed:#x}, fill={fill:#x}"
          );
        }
      }
    }
  }

  #[cfg(not(miri))]
  proptest! {
    #[test]
    fn matches_reference(seed in any::<u64>(), data in proptest::collection::vec(any::<u8>(), 0..8192)) {
      prop_assert_eq!(RapidHash64::hash_with_seed(seed, &data), reference(seed, &data));
    }
  }
}
