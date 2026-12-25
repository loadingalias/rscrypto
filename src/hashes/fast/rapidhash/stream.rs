use core::hash::{BuildHasher, Hash, Hasher};

use super::{
  DEFAULT_SECRETS, RapidSecrets, merge_lanes, mix_chunks, mix_lanes, premix_seed, rapid_mix, rapidhash_core,
  rapidhash_seed_cpp, rapidhash_short, rapidhash_tail, u128_words,
};

const CHUNK_SIZE: usize = 112;
const PREVIOUS_TAIL_SIZE: usize = 16;
const BUFFER_SIZE: usize = PREVIOUS_TAIL_SIZE + CHUNK_SIZE;
/// Allocation-free streaming rapidhash V3 state.
///
/// Incremental writes produce the same result as hashing their concatenation
/// with [`super::RapidHash64`]. Storage is fixed and independent of input size.
#[derive(Clone)]
pub struct RapidStreamHasher {
  initial_seed: u64,
  /// The lanes after the first chunk, and their merged value. The digest reads that one word: a
  /// vector load of lanes that were just stored one by one stalls on x86-64.
  lanes: Option<([u64; 7], u64)>,
  buffer: [u8; BUFFER_SIZE],
  buffered: usize,
}

impl RapidStreamHasher {
  /// Create an unseeded hasher.
  #[inline(always)]
  #[must_use]
  pub const fn new() -> Self {
    Self::with_seed(0)
  }

  /// Create a hasher with `seed`.
  ///
  /// As with [`RapidHash64::hash_with_seed`](super::RapidHash64::hash_with_seed),
  /// the seed is not a key and does not resist chosen-input collisions.
  #[inline(always)]
  #[must_use]
  pub const fn with_seed(seed: u64) -> Self {
    let initial_seed = rapidhash_seed_cpp(seed);
    Self {
      initial_seed,
      lanes: None,
      buffer: [0; BUFFER_SIZE],
      buffered: 0,
    }
  }

  /// Reset the state without changing its seed.
  #[inline(always)]
  pub fn reset(&mut self) {
    self.lanes = None;
    self.buffered = 0;
  }

  #[inline(always)]
  fn lanes(&self) -> [u64; 7] {
    self.lanes.map_or([self.initial_seed; 7], |(lanes, _)| lanes)
  }

  /// Absorb a write that completes at least one chunk. The buffer keeps the last 1 to 112 bytes.
  #[inline(never)]
  fn write_chunks(&mut self, data: &[u8]) {
    let mut tail = data;
    let buffered = self.buffered;
    if buffered != 0 {
      let (head, rest) = data.split_at(CHUNK_SIZE.strict_sub(buffered));
      // The next write waits for this length, so the store comes before the work on the chunk.
      self.buffered = rest.len();
      self.buffer[PREVIOUS_TAIL_SIZE.strict_add(buffered)..].copy_from_slice(head);
      let lanes = mix_lanes::<1>(self.lanes(), &self.buffer[PREVIOUS_TAIL_SIZE..], &DEFAULT_SECRETS);
      self.lanes = Some((lanes, merge_lanes(lanes)));
      tail = rest;
    }

    // The digest of a short tail reads back into the chunk before it.
    if tail.len() > CHUNK_SIZE {
      tail = self.mix_long(tail);
      self.buffered = tail.len();
    } else {
      self.buffer.copy_within(CHUNK_SIZE.., 0);
    }
    self.buffer[PREVIOUS_TAIL_SIZE..PREVIOUS_TAIL_SIZE.strict_add(tail.len())].copy_from_slice(tail);
  }

  /// Mix `data` until 1 to 112 bytes remain, and return them. A separate function leaves the
  /// registers to the short writes.
  #[inline(never)]
  fn mix_long<'a>(&mut self, data: &'a [u8]) -> &'a [u8] {
    let (lanes, tail) = mix_chunks(self.lanes(), data, &DEFAULT_SECRETS);
    self.lanes = Some((lanes, merge_lanes(lanes)));
    let end = data.len().strict_sub(tail.len());
    self.buffer[..PREVIOUS_TAIL_SIZE].copy_from_slice(&data[end.strict_sub(PREVIOUS_TAIL_SIZE)..end]);
    tail
  }

  #[inline(always)]
  fn digest(&self) -> u64 {
    let data = &self.buffer[..PREVIOUS_TAIL_SIZE.strict_add(self.buffered)];
    let seed = match self.lanes {
      Some((_, merged)) => merged,
      None if self.buffered <= 16 => {
        return rapidhash_short(&data[PREVIOUS_TAIL_SIZE..], self.initial_seed, &DEFAULT_SECRETS);
      }
      None => self.initial_seed,
    };
    rapidhash_tail(data, PREVIOUS_TAIL_SIZE, seed, &DEFAULT_SECRETS)
  }
}

impl Default for RapidStreamHasher {
  #[inline(always)]
  fn default() -> Self {
    Self::new()
  }
}

impl core::fmt::Debug for RapidStreamHasher {
  fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    f.debug_struct("RapidStreamHasher")
      .field("buffered", &self.buffered)
      .field("processed", &self.lanes.is_some())
      .finish_non_exhaustive()
  }
}

impl Hasher for RapidStreamHasher {
  #[inline(always)]
  fn write(&mut self, bytes: &[u8]) {
    if bytes.len() <= CHUNK_SIZE.strict_sub(self.buffered) {
      let start = PREVIOUS_TAIL_SIZE.strict_add(self.buffered);
      let end = start.strict_add(bytes.len());
      self.buffer[start..end].copy_from_slice(bytes);
      self.buffered = self.buffered.strict_add(bytes.len());
    } else {
      self.write_chunks(bytes);
    }
  }

  #[inline(always)]
  fn finish(&self) -> u64 {
    self.digest()
  }
}

/// Allocation-free hasher for `HashMap` and `HashSet` keys.
///
/// Unlike [`RapidStreamHasher`], separate writes need not equal hashing their
/// concatenation. Its collection-oriented output is not a stable
/// C++-compatible fingerprint.
///
/// Construct it through [`RapidSeededState`] for reproducible, trusted-key
/// collections. [`RapidRandomState`] adds per-state randomization when
/// RapidHash's limited HashDoS hardening is sufficient. It intentionally has no
/// public constructor or deterministic default.
#[derive(Clone, Copy)]
pub struct RapidHasher {
  sponge: Sponge,
  secrets: [u64; 7],
}

impl core::fmt::Debug for RapidHasher {
  fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    f.debug_struct("RapidHasher").finish_non_exhaustive()
  }
}

/// [`RapidHasher`] over a borrowed schedule, so `hash_one` copies no secrets.
struct BorrowingHasher<'a> {
  sponge: Sponge,
  secrets: &'a [u64; 7],
}

/// `BuildHasher::hash_one` for a state with this seed and schedule.
#[inline]
fn hash_one<T: Hash>(value: T, seed: u64, secrets: &[u64; 7]) -> u64 {
  let mut hasher = BorrowingHasher {
    sponge: Sponge::new(seed),
    secrets,
  };
  value.hash(&mut hasher);
  hasher.finish()
}

/// The state of a collection hash: the seed, and up to 128 bits of buffered integers.
#[derive(Clone, Copy)]
struct Sponge {
  seed: u64,
  buffer: u128,
  bits: u32,
}

impl Sponge {
  #[inline(always)]
  const fn new(seed: u64) -> Self {
    Self {
      seed,
      buffer: 0,
      bits: 0,
    }
  }

  #[inline(always)]
  fn digest(&self, secrets: &[u64; 7]) -> u64 {
    if self.bits == 0 {
      self.seed
    } else {
      let (low, high) = u128_words(self.buffer);
      rapid_mix(low ^ self.seed, high ^ secrets[0])
    }
  }

  /// Buffer an integer of `bits` bits, after the buffered ones are mixed in when it does not fit.
  #[inline(always)]
  fn write_integer(&mut self, value: u128, bits: u32, secrets: &[u64; 7]) {
    if self.bits > 128u32.strict_sub(bits) {
      *self = Self::new(self.digest(secrets));
    }
    self.buffer |= value << self.bits;
    self.bits = self.bits.strict_add(bits);
  }

  #[inline(always)]
  fn write(&mut self, bytes: &[u8], secrets: &[u64; 7]) {
    if !bytes.is_empty() {
      *self = Self::new(rapidhash_core(bytes, self.digest(secrets), secrets));
    }
  }
}

macro_rules! impl_hasher {
  ($hasher:ty; $($method:ident, $ty:ty),+ $(,)?) => {
    impl Hasher for $hasher {
      #[inline(always)]
      fn write(&mut self, bytes: &[u8]) {
        self.sponge.write(bytes, &self.secrets);
      }

      #[inline(always)]
      fn finish(&self) -> u64 {
        self.sponge.digest(&self.secrets)
      }

      // The default signed methods forward to these.
      $(
        #[inline(always)]
        fn $method(&mut self, value: $ty) {
          self.sponge.write_integer(value as u128, <$ty>::BITS, &self.secrets);
        }
      )+
    }
  };
  ($($hasher:ty),+) => {
    $(impl_hasher!(
      $hasher;
      write_u8, u8,
      write_u16, u16,
      write_u32, u32,
      write_u64, u64,
      write_u128, u128,
      write_usize, usize,
    );)+
  };
}

impl_hasher!(RapidHasher, BorrowingHasher<'_>);

/// Deterministic [`BuildHasher`] for reproducible, trusted collection keys.
///
/// The seed does not protect a map from chosen keys. Every seed keeps
/// RapidHash's public secrets, so families of keys share one hash under every
/// seed, even a secret one. Use [`RapidRandomState`] when an attacker can
/// choose keys.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RapidSeededState {
  seed: u64,
}

impl RapidSeededState {
  /// Create a deterministic builder with `seed`.
  #[inline(always)]
  #[must_use]
  pub const fn new(seed: u64) -> Self {
    Self {
      seed: rapidhash_seed_cpp(seed),
    }
  }
}

impl BuildHasher for RapidSeededState {
  type Hasher = RapidHasher;

  #[inline]
  fn build_hasher(&self) -> Self::Hasher {
    RapidHasher {
      sponge: Sponge::new(self.seed),
      secrets: DEFAULT_SECRETS,
    }
  }

  #[inline]
  fn hash_one<T: Hash>(&self, value: T) -> u64 {
    hash_one(value, self.seed, &DEFAULT_SECRETS)
  }
}

/// Fallible randomized [`BuildHasher`] with a per-state seed and secret schedule.
///
/// This changes collision behavior between states, but RapidHash remains
/// non-cryptographic. The state derives its schedule once; a hash reads it.
#[derive(Clone)]
pub struct RapidRandomState {
  seed: u64,
  secrets: [u64; 7],
}

impl RapidRandomState {
  /// Create a randomized state with caller-provided entropy.
  ///
  /// The callback must fill the entire supplied buffer before returning `Ok`.
  pub fn try_new_with<E>(fill: impl FnOnce(&mut [u8]) -> Result<(), E>) -> Result<Self, E> {
    let mut seed = [0u8; 8];
    fill(&mut seed)?;
    let seed = premix_seed(u64::from_le_bytes(seed), 0);
    let schedule = RapidSecrets::derived(seed, premix_seed(seed, 0));
    Ok(Self {
      seed: schedule.seed,
      secrets: schedule.words,
    })
  }

  /// Create a randomized state from the platform entropy source.
  #[cfg(feature = "os-entropy")]
  pub fn try_new() -> Result<Self, crate::EntropyError> {
    Self::try_new_with(crate::entropy::fill)
  }
}

impl BuildHasher for RapidRandomState {
  type Hasher = RapidHasher;

  #[inline]
  fn build_hasher(&self) -> Self::Hasher {
    RapidHasher {
      sponge: Sponge::new(self.seed),
      secrets: self.secrets,
    }
  }

  #[inline]
  fn hash_one<T: Hash>(&self, value: T) -> u64 {
    hash_one(value, self.seed, &self.secrets)
  }
}

impl core::fmt::Debug for RapidRandomState {
  fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    f.debug_struct("RapidRandomState").finish_non_exhaustive()
  }
}

#[cfg(test)]
mod tests {
  use alloc::vec::Vec;

  #[cfg(not(miri))]
  use proptest::prelude::*;

  use super::*;

  fn data(len: usize) -> Vec<u8> {
    (0..len)
      .map(|i| i.wrapping_mul(131).wrapping_add(17).to_le_bytes()[0])
      .collect()
  }

  fn seeded_hasher(seed: u64) -> RapidHasher {
    RapidSeededState::new(seed).build_hasher()
  }

  fn random_state(entropy: u64) -> RapidRandomState {
    RapidRandomState::try_new_with(|seed| {
      seed.copy_from_slice(&entropy.to_le_bytes());
      Ok::<_, ()>(())
    })
    .expect("caller-provided entropy should initialize the state")
  }

  /// rapidhash's `RapidSecrets::seed` derives the seed and all seven secrets from the same
  /// entropy word, so one byte write must equal upstream V3 with those secrets at every length.
  #[test]
  fn random_state_byte_writes_match_upstream_random_secrets() {
    cfg_select! {
      miri => {
        let lengths = [1, 8, 16, 17, 112, 113, 224, 225, 337];
      }
      _ => {
        let lengths: Vec<usize> = (1..=260).chain([335, 336, 337, 447, 448, 449, 1024]).collect();
      }
    }

    for entropy in [0, 1, u64::MAX, 0x243f_6a88_85a3_08d3] {
      let state = random_state(entropy);
      let upstream = rapidhash::v3::RapidSecrets::seed(entropy);
      for len in lengths.iter().copied() {
        let input = data(len);
        let mut hasher = state.build_hasher();
        hasher.write(&input);
        assert_eq!(
          hasher.finish(),
          rapidhash::v3::rapidhash_v3_seeded(&input, &upstream),
          "entropy={entropy:#x}, len={len}"
        );
      }
    }
  }

  /// `RapidSeededState` keeps the public secrets, so each key family below has one hash under
  /// every seed: a 16-byte key whose first word cancels `secrets[1]`, and a field pair whose second
  /// word cancels `secrets[0]` in the integer mix. `RapidRandomState` separates both families.
  #[test]
  fn seed_does_not_separate_public_secret_families_but_random_state_does() {
    let tails = [0, 1, 0x0123_4567_89ab_cdef, u64::MAX];
    let slice_key = |tail: u64| {
      let mut key = [0u8; 16];
      key[..8].copy_from_slice(&DEFAULT_SECRETS[1].to_le_bytes());
      key[8..].copy_from_slice(&tail.to_le_bytes());
      key
    };
    let pair_key = |first: u64| (first, DEFAULT_SECRETS[0]);

    let slice_hash = RapidSeededState::new(0).hash_one(slice_key(0).as_slice());
    for seed in [0, 1, u64::MAX, 0x243f_6a88_85a3_08d3] {
      let state = RapidSeededState::new(seed);
      for tail in tails {
        assert_eq!(
          state.hash_one(slice_key(tail).as_slice()),
          slice_hash,
          "seed={seed:#x}, tail={tail:#x}"
        );
        assert_eq!(state.hash_one(pair_key(tail)), 0, "seed={seed:#x}, first={tail:#x}");
      }
    }

    let state = random_state(1);
    for hashes in [
      tails.map(|tail| state.hash_one(slice_key(tail).as_slice())),
      tails.map(|tail| state.hash_one(pair_key(tail))),
    ] {
      let mut distinct = hashes.to_vec();
      distinct.sort_unstable();
      distinct.dedup();
      assert_eq!(distinct.len(), tails.len(), "random secrets must separate {hashes:x?}");
    }
  }

  #[test]
  fn incremental_writes_match_one_shot_across_chunk_boundaries() {
    cfg_select! {
      miri => {
        let lengths = [0, 1, 16, 17, 111, 112, 113, 127, 128, 129, 224, 225, 256, 337, 513];
      }
      _ => {
        let mut lengths: Vec<usize> = (0..=260).collect();
        lengths.extend([335, 336, 337, 447, 448, 449, 1024, 4096]);
      }
    }
    let chunk_sizes = cfg_select! {
      miri => [1, 7, 16, 17, 111, 112, 113, 257],
      _ => [
        1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 63, 64, 111, 112, 113, 127, 128, 129, 257,
      ],
    };
    let seeds = cfg_select! {
      miri => [0, 42],
      _ => [0, 1, u64::MAX, 0x243f_6a88_85a3_08d3],
    };

    for seed in seeds {
      for &len in &lengths {
        let input = data(len);
        let expected = super::super::RapidHash64::hash_with_seed(seed, &input);
        for &chunk_size in &chunk_sizes {
          let mut hasher = RapidStreamHasher::with_seed(seed);
          for chunk in input.chunks(chunk_size) {
            hasher.write(chunk);
          }
          assert_eq!(
            hasher.finish(),
            expected,
            "seed={seed:#x}, len={len}, chunk={chunk_size}"
          );
          assert_eq!(hasher.finish(), expected, "finish must not mutate state");
        }
      }
    }
  }

  #[test]
  fn reset_preserves_seed_and_clears_stream_state() {
    let input = data(513);
    let mut hasher = RapidStreamHasher::with_seed(42);
    hasher.write(&input);
    hasher.reset();
    hasher.write(&input[..117]);
    assert_eq!(
      hasher.finish(),
      super::super::RapidHash64::hash_with_seed(42, &input[..117])
    );
  }

  #[test]
  fn rapid_stream_hasher_clone_preserves_partial_stream() {
    let mut original = RapidStreamHasher::with_seed(42);
    original.write(&data(173));
    let mut cloned = original.clone();
    original.write(b"tail");
    cloned.write(b"tail");

    assert_eq!(cloned.finish(), original.finish());
  }

  #[test]
  fn rapid_hasher_preserves_mixed_field_order() {
    let mut integer_then_bytes = seeded_hasher(0);
    integer_then_bytes.write_u64(7);
    integer_then_bytes.write(b"field");

    let mut bytes_then_integer = seeded_hasher(0);
    bytes_then_integer.write(b"field");
    bytes_then_integer.write_u64(7);

    assert_ne!(integer_then_bytes.finish(), bytes_then_integer.finish());
  }

  #[test]
  fn seeded_states_are_reproducible_and_seed_separated() {
    for seed in [0, 1, u64::MAX, 0x243f_6a88_85a3_08d3] {
      let state = RapidSeededState::new(seed);
      assert_eq!(state.hash_one(b"collection key"), state.hash_one(b"collection key"));
    }
    assert_ne!(
      RapidSeededState::new(1).hash_one(b"collection key"),
      RapidSeededState::new(2).hash_one(b"collection key")
    );
  }

  /// Maps call `hash_one`. Code that finds a map entry from its own hash can drive `build_hasher`.
  #[test]
  fn hash_one_matches_the_built_hasher() {
    #[expect(
      clippy::manual_hash_one,
      reason = "the test compares `hash_one` with the built hasher"
    )]
    fn assert_key<T: Hash + ?Sized>(state: &impl BuildHasher, key: &T) {
      let mut hasher = state.build_hasher();
      key.hash(&mut hasher);
      assert_eq!(state.hash_one(key), hasher.finish());
    }
    fn assert_state(state: &impl BuildHasher) {
      let input = data(300);
      for len in [0, 1, 3, 4, 8, 16, 17, 112, 113, 300] {
        assert_key(state, &input[..len]);
      }
      assert_key(state, &(7u8, u64::MAX, -1i128, [0xa5u8; 32], "field"));
    }

    assert_state(&RapidSeededState::new(42));
    assert_state(&random_state(42));
  }

  #[test]
  fn rapid_states_produce_rapid_hasher() {
    fn assert_builder<B: BuildHasher<Hasher = RapidHasher>>() {}
    assert_builder::<RapidSeededState>();
    assert_builder::<RapidRandomState>();
  }

  #[test]
  fn random_state_uses_fallible_caller_entropy() {
    let first = RapidRandomState::try_new_with(|seed| {
      seed.copy_from_slice(&1u64.to_le_bytes());
      Ok::<_, ()>(())
    })
    .expect("caller-provided entropy should initialize the first state");
    let same = RapidRandomState::try_new_with(|seed| {
      seed.copy_from_slice(&1u64.to_le_bytes());
      Ok::<_, ()>(())
    })
    .expect("caller-provided entropy should initialize the matching state");
    let second = RapidRandomState::try_new_with(|seed| {
      seed.copy_from_slice(&2u64.to_le_bytes());
      Ok::<_, ()>(())
    })
    .expect("caller-provided entropy should initialize the second state");

    assert_eq!(first.hash_one(b"collection key"), same.hash_one(b"collection key"));
    assert_ne!(first.hash_one(b"collection key"), second.hash_one(b"collection key"));
    RapidRandomState::try_new_with(|_| Err::<(), _>("entropy unavailable"))
      .expect_err("entropy-source failures should be returned");
  }

  #[test]
  fn rapid_hasher_specialized_integer_methods_match_hash_trait() {
    macro_rules! assert_integer {
      ($method:ident, $value:expr) => {{
        let value = $value;
        let mut direct = seeded_hasher(42);
        direct.$method(value);
        let mut via_hash = seeded_hasher(42);
        value.hash(&mut via_hash);
        assert_eq!(direct.finish(), via_hash.finish(), stringify!($method));
      }};
    }

    assert_integer!(write_u8, 0xa5u8);
    assert_integer!(write_u16, 0xa5c3u16);
    assert_integer!(write_u32, 0xa5c3_17e9u32);
    assert_integer!(write_u64, 0xa5c3_17e9_6b4d_2f01u64);
    assert_integer!(write_u128, 0xa5c3_17e9_6b4d_2f01_0123_4567_89ab_cdefu128);
    assert_integer!(write_usize, usize::MAX.strict_sub(17));
    assert_integer!(write_i8, -37i8);
    assert_integer!(write_i16, -12_345i16);
    assert_integer!(write_i32, -1_234_567i32);
    assert_integer!(write_i64, -1_234_567_890_123i64);
    assert_integer!(write_i128, -1_234_567_890_123_456_789i128);
    assert_integer!(write_isize, -17isize);
  }

  #[cfg(not(miri))]
  proptest! {
    #[test]
    fn rapid_hasher_integer_methods_match_primitive_hash(value in any::<u128>(), seed in any::<u64>()) {
      let mut direct = seeded_hasher(seed);
      direct.write_u128(value);
      let mut via_hash = seeded_hasher(seed);
      value.hash(&mut via_hash);
      prop_assert_eq!(direct.finish(), via_hash.finish());
    }

    #[test]
    fn rapid_hasher_mixed_fields_are_deterministic(value in any::<u64>(), bytes in proptest::collection::vec(any::<u8>(), 0..256), seed in any::<u64>()) {
      let mut first = seeded_hasher(seed);
      first.write_u64(value);
      first.write(&bytes);
      let mut second = seeded_hasher(seed);
      value.hash(&mut second);
      second.write(&bytes);
      prop_assert_eq!(first.finish(), second.finish());
    }
  }
}
