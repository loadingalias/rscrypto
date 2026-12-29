extern crate alloc;

use alloc::sync::Arc;
use core::sync::atomic::{AtomicU64, Ordering::Relaxed};
use core::time::Duration;

use aes_gcm::{
  Aes256Gcm, KeyInit as _,
  aead::{Aead as _, Payload},
};
use rscrypto_fuzz::{FuzzInput, some_or_return};
use rscrypto_rustls::ticket::ticketer_with;
use rustls::{pki_types::UnixTime, time_provider::TimeProvider};

const HOUR: u64 = 60 * 60;
const MAX_PLAINTEXT: usize = 1 << 14;
const AAD: &[u8] = b"rscrypto-rustls ticket v1";

/// The oracle opens each ticket. A key seals tickets for six hours and opens them for twelve hours.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let mutation = some_or_return!(input.bit_mutation());
  let zeros = u16::from_le_bytes(some_or_return!(input.bytes())) % 17_000;
  let first_key: [u8; 32] = some_or_return!(input.bytes());
  let start = u64::from(u32::from_le_bytes(some_or_return!(input.bytes())));
  let steps: [u8; 48] = some_or_return!(input.bytes());
  let (text, noise) = some_or_return!(input.split_rest());
  let mut long_text = vec![0; text.len().strict_add(usize::from(zeros))];
  long_text[..text.len()].copy_from_slice(text);

  let clock = Arc::new(Clock(AtomicU64::new(start)));
  DRAWS.set(first_key.to_vec());
  let ours = ticketer_with(&Draws, clock.clone()).expect("the source has a key");
  assert!(DRAWS.with_borrow(Vec::is_empty));
  // Each key with the time of its creation. The last draw can fail, and then no key seals a ticket.
  let mut keys = vec![(Aes256Gcm::new(&first_key.into()), start)];
  let mut can_seal = true;
  let mut latest = start;
  let mut tickets: Vec<(usize, Vec<u8>)> = Vec::new();
  for (index, [action, selector, time @ ..]) in (1..).zip(steps.as_chunks::<6>().0) {
    let has_time = action & 0x40 == 0;
    let has_random = action & 0x80 == 0;
    let time = u64::from(u32::from_le_bytes(*time));
    clock.0.store(if has_time { time } else { u64::MAX }, Relaxed);
    let mut key = first_key;
    key[0] ^= index;
    DRAWS.set(if has_random { key.to_vec() } else { Vec::new() });

    // The first use after six hours draws a new key. The clock does not go back.
    let previous_keys = keys.len();
    if has_time {
      latest = latest.max(time);
      let (_, created) = keys.last().expect("the first key stays");
      if !can_seal || latest.strict_sub(*created) >= 6 * HOUR {
        can_seal = has_random;
        keys.extend(can_seal.then(|| (Aes256Gcm::new(&key.into()), latest)));
      }
    }

    let open = |key: &Aes256Gcm, ticket: &[u8]| {
      let (nonce, msg) = ticket.split_first_chunk::<12>()?;
      // AES-GCM checks the tag. The ticket format also limits the plaintext to 16 KiB.
      if msg.len() > MAX_PLAINTEXT + 16 {
        return None;
      }
      key.decrypt(&(*nonce).into(), Payload { msg, aad: AAD }).ok()
    };
    if action % 2 == 0 {
      let text = if selector % 4 == 3 { &long_text } else { text };
      let ticket = ours.encrypt(text);
      assert_eq!(ticket.is_some(), has_time && can_seal && text.len() <= MAX_PLAINTEXT);
      if let Some(ticket) = ticket {
        let newest = keys.len().strict_sub(1);
        assert_eq!(open(&keys[newest].0, &ticket).as_deref(), Some(text));
        let has_new_nonce = |(key, other): &(usize, Vec<u8>)| *key != newest || other[..12] != ticket[..12];
        assert!(tickets.iter().all(has_new_nonce), "a key uses each nonce one time");
        tickets.push((newest, ticket));
      }
    } else {
      // The eight steps cannot save a ninth ticket. Seal it independently, even above the provider limit.
      let mut ticket = match usize::from(selector / 8) {
        8 => {
          let nonce = [0xff; 12];
          let sealed = keys[0]
            .0
            .encrypt(
              &nonce.into(),
              Payload {
                msg: &long_text,
                aad: AAD,
              },
            )
            .expect("bounded input");
          [nonce.as_slice(), &sealed].concat()
        }
        index => tickets.get(index).map_or(noise, |(_, ticket)| ticket).to_vec(),
      };
      mutation.change_any(*selector, noise, &mut ticket);
      let mut valid_keys = keys
        .iter()
        .filter(|(_, created)| has_time && latest.strict_sub(*created) < 12 * HOUR);
      assert_eq!(
        ours.decrypt(&ticket),
        valid_keys.find_map(|(key, _)| open(key, &ticket))
      );
    }
    assert_eq!(
      DRAWS.with_borrow(Vec::len),
      if has_random && keys.len() == previous_keys {
        32
      } else {
        0
      }
    );
  }
}

/// A clock that the input sets. The largest number means that it has no reading.
#[derive(Debug)]
struct Clock(AtomicU64);

impl TimeProvider for Clock {
  fn current_time(&self) -> Option<UnixTime> {
    let seconds = Some(self.0.load(Relaxed)).filter(|seconds| *seconds != u64::MAX);
    seconds.map(|seconds| UnixTime::since_unix_epoch(Duration::from_secs(seconds)))
  }
}

include!("common/random.rs");
