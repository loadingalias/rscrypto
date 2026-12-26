use poly1305::universal_hash::KeyInit as _;
use rscrypto::{Poly1305, Poly1305OneTimeKey, Poly1305Tag, VerificationError};
use rscrypto_fuzz::{FuzzInput, some_or_return};

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let key: [u8; 32] = some_or_return!(input.bytes());
  let cuts = some_or_return!(input.cuts());
  let mutation = some_or_return!(input.bit_mutation());
  let message = input.rest();
  // A key authenticates one message, so each operation consumes a new value.
  let key_value = || Poly1305OneTimeKey::from_bytes(key);
  let mac = || {
    let mut mac = Poly1305::new(key_value());
    cuts.parts(message).iter().for_each(|part| mac.update(part));
    mac
  };

  let expected: [u8; 16] = poly1305::Poly1305::new(&key.into()).compute_unpadded(message).into();
  assert_eq!(*Poly1305::authenticate_once(key_value(), message).as_bytes(), expected);
  assert_eq!(*mac().finalize().as_bytes(), expected);

  let mut forged = expected;
  mutation.apply(&mut forged);
  for (tag, verdict) in [(expected, Ok(())), (forged, Err(VerificationError::new()))] {
    let tag = Poly1305Tag::from_bytes(tag);
    assert_eq!(mac().verify(&tag), verdict);
    assert_eq!(Poly1305::verify_once(key_value(), message, &tag), verdict);
  }
}
