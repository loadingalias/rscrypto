use aes_gcm::{
  KeyInit,
  aead::{Aead, Payload},
};
use rscrypto::{
  Aes128Gcm, Aes128GcmKey, Aes256Gcm, Aes256GcmKey, ChaCha20Poly1305Key, ChaCha20Poly1305SealingKey,
  aead::{Nonce96, NonceCounter, NonceCounterSealError, SealError},
};
use rscrypto_fuzz::{Cuts, FuzzInput, some_or_return};

/// The oracle makes each message of a sequence. The sequence can start near its end.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [sender, is_near_end] = some_or_return!(input.bytes());
  let key: [u8; 32] = some_or_return!(input.bytes());
  let mut prefix = some_or_return!(input.bytes());
  let start = u64::from_le_bytes(some_or_return!(input.bytes()));
  let steps = some_or_return!(input.bytes());
  let cuts = some_or_return!(input.cuts());
  let (aad, plaintext) = some_or_return!(input.split_rest());

  let mut start = if is_near_end % 2 == 0 {
    start
  } else {
    MAX_MESSAGES.strict_sub(start % 9)
  };
  let message = Message { cuts, aad, plaintext };
  match sender % 3 {
    0 => {
      let key = key.first_chunk().expect("the key is long enough");
      let cipher = Aes128Gcm::new(&Aes128GcmKey::from_bytes(*key));
      let counter = NonceCounter::<Aes128Gcm>::with_counter(prefix, start).ok();
      let sender = counter.map(|counter| (cipher, counter));
      assert_sequence::<aes_gcm::Aes128Gcm>(sender, key, prefix, start, MAX_MESSAGES, steps, &message);
    }
    1 => {
      let cipher = Aes256Gcm::new(&Aes256GcmKey::from_bytes(key));
      let counter = NonceCounter::<Aes256Gcm>::with_counter(prefix, start).ok();
      let sender = counter.map(|counter| (cipher, counter));
      assert_sequence::<aes_gcm::Aes256Gcm>(sender, &key, prefix, start, MAX_MESSAGES, steps, &message);
    }
    _ => {
      (prefix, start) = ([0; 4], 0);
      let sender = Some(ChaCha20Poly1305SealingKey::new(ChaCha20Poly1305Key::from_bytes(key)));
      assert_sequence::<chacha20poly1305::ChaCha20Poly1305>(sender, &key, prefix, start, u64::MAX, steps, &message);
    }
  }
}

const MAX_MESSAGES: u64 = 1 << 48;

struct Message<'a> {
  cuts: Cuts,
  aad: &'a [u8],
  plaintext: &'a [u8],
}

/// A key or a cipher with its nonces.
trait Sender {
  /// Seal in one of four forms. The output has no text if the form gives only a nonce.
  fn seal(&mut self, form: u8, message: &Message<'_>, out: &mut Vec<u8>) -> Result<Nonce96, NonceCounterSealError>;

  fn assert_state(&self, _prefix: [u8; 4], _next: u64) {}
}

/// Add the tag of a seal to the ciphertext in `out`.
fn attached<T: AsRef<[u8]>>((nonce, tag): (Nonce96, T), out: &mut Vec<u8>) -> Nonce96 {
  out.extend(tag.as_ref());
  nonce
}

macro_rules! aes_sender {
  ($Cipher:ident) => {
    impl Sender for ($Cipher, NonceCounter<$Cipher>) {
      fn seal(&mut self, form: u8, message: &Message<'_>, out: &mut Vec<u8>) -> Result<Nonce96, NonceCounterSealError> {
        let (cipher, counter) = self;
        let Message { cuts, aad, plaintext } = message;
        match form {
          0 => counter.encrypt(cipher, aad, plaintext, out),
          1 => counter
            .encrypt_in_place(cipher, aad, out)
            .map(|sealed| attached(sealed, out)),
          2 => counter
            .encrypt_gather(cipher, aad, cuts.parts(plaintext), out)
            .map(|sealed| attached(sealed, out)),
          _ => {
            out.clear();
            Ok(counter.next_nonce()?)
          }
        }
      }

      fn assert_state(&self, prefix: [u8; 4], next: u64) {
        let (_, counter) = self;
        let state = (
          counter.fixed_prefix(),
          counter.next_counter(),
          counter.issued(),
          counter.remaining(),
        );
        assert_eq!(state, (prefix, next, next, MAX_MESSAGES.strict_sub(next)));
      }
    }
  };
}

aes_sender!(Aes128Gcm);
aes_sender!(Aes256Gcm);

impl Sender for ChaCha20Poly1305SealingKey {
  fn seal(&mut self, form: u8, message: &Message<'_>, out: &mut Vec<u8>) -> Result<Nonce96, NonceCounterSealError> {
    let Message { cuts, aad, plaintext } = message;
    match form {
      0 => self.seal(aad, plaintext, out),
      1 => self.seal_in_place(aad, out).map(|sealed| attached(sealed, out)),
      2 => self
        .seal_gather(aad, cuts.parts(plaintext), out)
        .map(|sealed| attached(sealed, out)),
      _ => self.seal_to_vec(aad, plaintext).map(|(nonce, sealed)| {
        *out = sealed;
        nonce
      }),
    }
  }
}

fn assert_sequence<O: Aead + KeyInit>(
  sender: Option<impl Sender>,
  key: &[u8],
  prefix: [u8; 4],
  mut next: u64,
  limit: u64,
  steps: [u8; 8],
  message: &Message<'_>,
) {
  assert_eq!(sender.is_some(), next < limit, "start of the sequence");
  let Some(mut sender) = sender else { return };
  let oracle = O::new_from_slice(key).expect("the key has the right length");
  let &Message { aad, plaintext, .. } = message;
  for step in steps {
    let form = step % 4;
    let mut out = plaintext.to_vec();
    if form == 0 {
      out.extend([0; 16]);
    }
    // Two forms can get a buffer with a wrong length.
    let has_wrong_length = step >= 128 && matches!(form, 0 | 2);
    if has_wrong_length {
      out.push(0);
    }

    let result = sender.seal(form, message, &mut out);
    if next == limit {
      assert_eq!(result, Err(NonceCounterSealError::exhausted()));
    } else {
      // A failed seal also takes its nonce.
      let [a, b, c, d] = prefix;
      let [e, f, g, h, i, j, k, l] = next.to_be_bytes();
      let nonce = [a, b, c, d, e, f, g, h, i, j, k, l];
      next = next.strict_add(1);
      if has_wrong_length {
        assert_eq!(result, Err(SealError::buffer().into()));
      } else {
        assert_eq!(result.map(|nonce| nonce.to_bytes()), Ok(nonce));
        let nonce = (&nonce[..]).try_into().expect("the nonce has 12 bytes");
        let sealed = oracle
          .encrypt(nonce, Payload { msg: plaintext, aad })
          .expect("the oracle seals each message");
        assert!(out == sealed || out.is_empty() && form == 3, "ciphertext");
      }
    }
    sender.assert_state(prefix, next);
  }
}
