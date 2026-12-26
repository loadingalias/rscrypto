use hmac::{Hmac, KeyInit as _, Mac as _};
use rscrypto::{HmacSha256, VerificationError};
use rscrypto_fuzz::{FuzzInput, assert_mac, some_or_return};

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let cuts = some_or_return!(input.cuts());
  let mutation = some_or_return!(input.bit_mutation());
  let (key, message) = some_or_return!(input.split_rest());
  let mut oracle = Hmac::<sha2::Sha256>::new_from_slice(key).expect("HMAC accepts each key length");
  oracle.update(message);
  let expected: [u8; 32] = oracle.finalize().into_bytes().into();
  assert_mac::<HmacSha256>(key, message, &cuts, &mutation, &expected);

  let mut truncated = *expected.first_chunk::<8>().expect("the tag has 32 bytes");
  assert_eq!(HmacSha256::verify_truncated_tag_64(key, message, &truncated), Ok(()));
  mutation.apply(&mut truncated);
  let refused = Err(VerificationError::new());
  assert_eq!(HmacSha256::verify_truncated_tag_64(key, message, &truncated), refused);
}
