use hmac::{KeyInit as _, Mac as _, SimpleHmac};
use rscrypto::{HmacSha3_224, HmacSha3_256, HmacSha3_384, HmacSha3_512};
use rscrypto_fuzz::{FuzzInput, assert_mac, some_or_return};

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let cuts = some_or_return!(input.cuts());
  let mutation = some_or_return!(input.bit_mutation());
  let (key, message) = some_or_return!(input.split_rest());

  macro_rules! check {
    ($hmac:ident, $digest:ident) => {{
      let mut oracle = SimpleHmac::<sha3::$digest>::new_from_slice(key).expect("HMAC accepts each key length");
      oracle.update(message);
      assert_mac::<$hmac>(key, message, &cuts, &mutation, &oracle.finalize().into_bytes());
    }};
  }
  check!(HmacSha3_224, Sha3_224);
  check!(HmacSha3_256, Sha3_256);
  check!(HmacSha3_384, Sha3_384);
  check!(HmacSha3_512, Sha3_512);
}
