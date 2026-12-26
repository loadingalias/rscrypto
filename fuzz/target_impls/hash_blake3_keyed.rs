use rscrypto::{Blake3KeyedHash, VerificationError, Xof as _};
use rscrypto_fuzz::some_or_return;

include!("common/blake3.rs");

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let key: [u8; 32] = some_or_return!(input.bytes());
  let mutation = some_or_return!(input.bit_mutation());
  let stream = some_or_return!(Stream::new(&mut input));
  let message = &stream.message;

  let expected = *blake3::keyed_hash(&key, message).as_bytes();
  let mut forged = expected;
  mutation.apply(&mut forged);
  assert_eq!(*Blake3::keyed_digest(&key, message).as_bytes(), expected);
  let verify = |tag| Blake3::verify_keyed(&key, message, &Blake3KeyedHash::from_bytes(tag));
  assert_eq!(verify(expected), Ok(()));
  assert_eq!(verify(forged), Err(VerificationError::new()));

  stream.check(
    Blake3::new_keyed(&key),
    Blake3::keyed_xof(&key, message),
    blake3::Hasher::new_keyed(&key),
  );
}
