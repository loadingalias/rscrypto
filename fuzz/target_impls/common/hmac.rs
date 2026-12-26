use hmac::{KeyInit as _, Mac as _};
use rscrypto_fuzz::{FuzzInput, assert_mac, some_or_return};

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let cuts = some_or_return!(input.cuts());
  let mutation = some_or_return!(input.bit_mutation());
  let (key, message) = some_or_return!(input.split_rest());
  let mut oracle = hmac::Hmac::<Hash>::new_from_slice(key).expect("HMAC accepts each key length");
  oracle.update(message);
  assert_mac::<Hmac>(key, message, &cuts, &mutation, &oracle.finalize().into_bytes());
}
