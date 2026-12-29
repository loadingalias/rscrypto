//! Stateless session tickets with AES-256-GCM and time-based key rotation.
//!
//! Enable `aes-gcm` for this module. The default features include `os-entropy` for `ticketer()`.
//! Use [`ticketer_with`] for a custom entropy source and clock.
//! For deterministic replay, also enable `chacha20-rng` and use `ticketer_with_rng`.

use alloc::{sync::Arc, vec::Vec};
use core::fmt;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use core::time::Duration;
use std::sync::RwLock;
#[cfg(feature = "os-entropy")]
use std::time::Instant;

use rscrypto::aead::{Nonce96, expert::AeadWithNonce};
use rscrypto::platform::ProcessOrigin;
use rscrypto::{Aes256Gcm, Aes256GcmKey, Aes256GcmTag, SecretBytes, SecretVec};
use rustls::crypto::{GetRandomFailed, SecureRandom, TicketProducer};
use rustls::time_provider::TimeProvider;

const ROTATION: Duration = Duration::from_secs(6 * 60 * 60);
const MAX_PLAINTEXT: usize = 16_384;
// Below RFC 8446 section 5.5's AES-GCM bound for 2^14-byte records.
const MAX_TICKETS: u32 = 1 << 24;
const NONCE_LEN: usize = 12;
const TAG_LEN: usize = 16;
const OVERHEAD: usize = NONCE_LEN + TAG_LEN;
const AAD: &[u8] = b"rscrypto-rustls ticket v1";

/// Create a stateless ticketer over OS entropy and the monotonic clock.
///
/// Behaves as [`ticketer_with`], with keys from OS entropy and rotation timed by
/// [`std::time::Instant`], which cannot move backward.
///
/// # Errors
///
/// Returns an error if OS entropy fails to produce the first key.
#[cfg(feature = "os-entropy")]
pub fn ticketer() -> Result<Arc<dyn TicketProducer>, rustls::Error> {
  Rotator::shared(
    Source::Caller(crate::random::SECURE_RANDOM),
    Clock::Monotonic(Instant::now()),
  )
}

/// Create a stateless ticketer with keys from `random` and rotation timed by `time`.
///
/// Assign the returned shared owner to `ServerConfig::ticketer` as `Some(owner)`. Keep it across
/// connections that should share resumption state. Pass the same clock as `ServerConfig`'s time
/// provider. The ticketer draws a 32-byte key from `random` now, and one more each time it rotates.
///
/// The advertised ticket lifetime is six hours. Each key seals at most 2^24 tickets with unique
/// counter nonces. Exhaustion stops issuance until rotation. The plaintext limit is 16 KiB.
///
/// The first seal or open at a key age of six hours or more triggers rotation.
/// The previous key can only open tickets. At twelve hours, the next use discards the key
/// before processing the ticket. Idle keys stay resident until use or drop.
///
/// The ticketer uses the latest reading from `time` to determine key age.
/// A lagging clock cannot revive an expired key.
/// Without a reading, the ticketer issues and opens no tickets for that call.
/// If a rotation draw fails, the next call with a clock reading retries it.
/// Until a draw succeeds, the ticketer issues no tickets but can open tickets with an unexpired previous key.
/// If a client cannot resume, rustls can proceed with a full handshake.
///
/// Keys are not serialized, and the ticket wire format is private to this implementation. A
/// process fork copies the keys and their nonce counters, so a key seals tickets only in the
/// process that created it. In a fork child, the first use replaces the copied current key with a
/// new key from `random` and keeps the copy only to open the parent's tickets.
///
/// A ticketer shares keys across connections. The connection source `replay::ScopedRandom`
/// refuses these draws. Use `ticketer_with_rng` with a separate generator for replay.
///
/// # Errors
///
/// Returns `rustls::Error::FailedToGetCurrentTime` if `time` has no reading.
/// Returns `rustls::Error::FailedToGetRandomBytes` if the first key draw fails.
pub fn ticketer_with(
  random: &'static dyn SecureRandom,
  time: Arc<dyn TimeProvider>,
) -> Result<Arc<dyn TicketProducer>, rustls::Error> {
  Rotator::shared(Source::Caller(random), Clock::Caller(time))
}

/// Create a stateless ticketer that owns `rng`, with rotation timed by `time`.
///
/// Behaves as [`ticketer_with`], but the ticketer draws its first key and each rotated key from
/// `rng`, never from the stream of a connection. Give it a child of the endpoint's generator,
/// such as `endpoint.child(b"tickets\0", 0)`, so a replay rebuilds the same keys; see
/// [Shared owners](crate::replay#shared-owners). In a process other than the one that seeded the
/// root of `rng`, the ticketer draws no key. So in a fork child it issues no tickets, and the
/// copied keys only open the parent's tickets.
///
/// # Errors
///
/// Returns an error if `time` has no reading, or if a process fork copied the root of `rng`.
#[cfg(feature = "chacha20-rng")]
pub fn ticketer_with_rng(
  mut rng: rscrypto::ChaCha20Rng,
  time: Arc<dyn TimeProvider>,
) -> Result<Arc<dyn TicketProducer>, rustls::Error> {
  Rotator::shared(
    Source::Generator(crate::replay::Stream::take(&mut rng)),
    Clock::Caller(time),
  )
}

/// Where the ticketer draws its keys.
enum Source {
  /// A caller source. Each draw is a shared-owner draw, which `ScopedRandom` refuses.
  Caller(&'static dyn SecureRandom),
  /// The ticketer's own generator.
  #[cfg(feature = "chacha20-rng")]
  Generator(crate::replay::Stream),
}

impl Source {
  fn fill(&self, output: &mut [u8]) -> Result<(), GetRandomFailed> {
    match self {
      Self::Caller(random) => crate::owner_fill(*random, output),
      #[cfg(feature = "chacha20-rng")]
      Self::Generator(stream) => stream.fill(output),
    }
  }
}

/// The rotation clock, as a duration since a fixed origin.
enum Clock {
  #[cfg(feature = "os-entropy")]
  Monotonic(Instant),
  Caller(Arc<dyn TimeProvider>),
}

impl Clock {
  fn now(&self) -> Option<Duration> {
    match self {
      #[cfg(feature = "os-entropy")]
      Self::Monotonic(origin) => Some(origin.elapsed()),
      Self::Caller(time) => time.current_time().map(|now| Duration::from_secs(now.as_secs())),
    }
  }
}

/// A ticket key, the clock reading at its creation, and the process that created it.
struct Generation {
  key: TicketKey,
  created: Duration,
  origin: ProcessOrigin,
}

impl Generation {
  // Publish only into the final slot. The caller clears this worker's frame after it returns.
  #[inline(never)]
  fn install(
    slot: &mut Option<Self>,
    created: Duration,
    fill: impl FnOnce(&mut [u8; 32]) -> Result<(), GetRandomFailed>,
  ) -> Result<(), GetRandomFailed> {
    let secret = SecretBytes::try_fill_with(fill)?;
    let key = Aes256GcmKey::from_bytes(*secret.as_bytes());
    slot.get_or_insert_with(|| Self {
      key: TicketKey::from_key(&key),
      created,
      origin: ProcessOrigin::current(),
    });
    Ok(())
  }

  fn age(&self, now: Duration) -> Duration {
    // `now` never precedes a reading the rotator has already used.
    now.saturating_sub(self.created)
  }

  /// Whether this key seals new tickets: it is younger than the rotation period, and this
  /// process created it. A copy that a process fork made would repeat its parent's nonces under
  /// the same key, so in a fork child the next use rotates instead.
  fn seals(&self, now: Duration) -> bool {
    self.age(now) < ROTATION && self.origin.is_current()
  }

  fn expired(&self, now: Duration) -> bool {
    self.age(now) >= ROTATION.saturating_mul(2)
  }
}

struct Keys {
  slots: [Option<Generation>; 2],
  second_is_current: bool,
}

impl Keys {
  fn current(&self) -> Option<&Generation> {
    self.slots[usize::from(self.second_is_current)].as_ref()
  }

  fn previous(&self) -> Option<&Generation> {
    self.slots[usize::from(!self.second_is_current)].as_ref()
  }

  fn is_current(&self, now: Duration) -> bool {
    self.current().is_some_and(|key| key.seals(now)) && self.previous().is_none_or(|key| !key.expired(now))
  }

  fn rotate(&mut self, now: Duration, source: &Source) -> Result<(), GetRandomFailed> {
    // Change roles without moving the expanded key. Retry a failed draw in the same empty slot.
    if self.current().is_some_and(|key| !key.seals(now)) {
      self.second_is_current = !self.second_is_current;
      self.slots[usize::from(self.second_is_current)] = None;
    }
    if self.previous().is_some_and(|key| key.expired(now)) {
      self.slots[usize::from(!self.second_is_current)] = None;
    }
    let slot = &mut self.slots[usize::from(self.second_is_current)];
    if slot.is_none() {
      let _scrub = crate::aead::ConstructionStackScrub;
      Generation::install(slot, now, |out| source.fill(out))?;
    }
    Ok(())
  }
}

struct Rotator {
  source: Source,
  clock: Clock,
  /// The latest clock reading in whole seconds, so a lagging clock cannot rewind key age.
  latest: AtomicU64,
  keys: RwLock<Keys>,
}

impl Rotator {
  fn shared(source: Source, clock: Clock) -> Result<Arc<dyn TicketProducer>, rustls::Error> {
    let now = Duration::from_secs(clock.now().ok_or(rustls::Error::FailedToGetCurrentTime)?.as_secs());
    let mut owner = Arc::new(Self {
      source,
      clock,
      latest: AtomicU64::new(now.as_secs()),
      keys: RwLock::new(Keys {
        slots: [None, None],
        second_is_current: false,
      }),
    });
    let this = Arc::get_mut(&mut owner).expect("the new rotator has one owner");
    this
      .keys
      .get_mut()
      .expect("the new lock is unpoisoned")
      .rotate(now, &this.source)?;
    Ok(owner)
  }

  fn now(&self) -> Option<Duration> {
    let reading = self.clock.now()?.as_secs();
    let latest = self.latest.fetch_max(reading, Ordering::Relaxed).max(reading);
    Some(Duration::from_secs(latest))
  }

  /// Run `use_keys` on keys that are current at the clock's present reading.
  fn with_keys<R>(&self, use_keys: impl FnOnce(&Keys) -> Option<R>) -> Option<R> {
    let now = self.now()?;
    {
      let keys = self.keys.read().ok()?;
      if keys.is_current(now) {
        return use_keys(&keys);
      }
    }
    let mut keys = self.keys.write().ok()?;
    // A failed draw leaves the previous key available to open tickets.
    let _draw = keys.rotate(now, &self.source);
    use_keys(&keys)
  }
}

impl fmt::Debug for Rotator {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("Ticketer").finish_non_exhaustive()
  }
}

impl TicketProducer for Rotator {
  fn encrypt(&self, plain: &[u8]) -> Option<Vec<u8>> {
    self.with_keys(|keys| keys.current()?.key.encrypt(plain))
  }

  fn decrypt(&self, cipher: &[u8]) -> Option<Vec<u8>> {
    self.with_keys(|keys| {
      [keys.current(), keys.previous()]
        .into_iter()
        .flatten()
        .find_map(|generation| generation.key.decrypt(cipher))
    })
  }

  fn lifetime(&self) -> Duration {
    ROTATION
  }
}

struct TicketKey {
  cipher: Aes256Gcm,
  next_nonce: AtomicU32,
}

impl TicketKey {
  fn from_key(key: &Aes256GcmKey) -> Self {
    Self {
      cipher: Aes256Gcm::new(key),
      next_nonce: AtomicU32::new(0),
    }
  }

  fn encrypt(&self, plain: &[u8]) -> Option<Vec<u8>> {
    if plain.len() > MAX_PLAINTEXT {
      return None;
    }
    // Relaxed ordering provides uniqueness; no other state is published here.
    // A nonce is consumed even if a later allocation or encryption fails.
    let counter = self
      .next_nonce
      .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
        (next < MAX_TICKETS).then(|| next.strict_add(1))
      })
      .ok()?;
    let mut nonce = [0; NONCE_LEN];
    nonce[8..].copy_from_slice(&counter.to_be_bytes());
    let ticket = SecretVec::try_fill_with(plain.len().strict_add(OVERHEAD), |out| {
      let (prefix, payload) = out.split_at_mut(NONCE_LEN);
      prefix.copy_from_slice(&nonce);
      let (body, tag) = payload.split_at_mut(plain.len());
      body.copy_from_slice(plain);
      let sealed = self.cipher.encrypt_in_place(&Nonce96::from_bytes(nonce), AAD, body)?;
      tag.copy_from_slice(sealed.as_bytes());
      Ok::<(), rscrypto::aead::SealError>(())
    })
    .ok()?;
    // Successful output contains only authenticated ciphertext and a public nonce.
    Some(ticket.into_unprotected_vec())
  }

  fn decrypt(&self, cipher: &[u8]) -> Option<Vec<u8>> {
    if !(OVERHEAD..=MAX_PLAINTEXT + OVERHEAD).contains(&cipher.len()) {
      return None;
    }
    let (nonce, payload) = cipher.split_at(NONCE_LEN);
    let nonce = Nonce96::from_bytes(nonce.try_into().ok()?);
    let (body, tag) = payload.split_at(payload.len().strict_sub(TAG_LEN));
    let tag = Aes256GcmTag::from_bytes(tag.try_into().ok()?);
    let plain = SecretVec::try_fill_with(body.len(), |out| {
      out.copy_from_slice(body);
      self.cipher.decrypt_in_place(&nonce, AAD, out, &tag)
    })
    .ok()?;
    // TicketProducer transfers plaintext ownership to rustls; it cannot borrow.
    Some(plain.into_unprotected_vec())
  }
}

#[cfg(test)]
#[path = "tests/ticket.rs"]
mod tests;
