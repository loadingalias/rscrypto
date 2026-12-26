use rscrypto::{Sha224, Sha256, Sha384, Sha512, Sha512_256};
use rscrypto_fuzz::{FuzzInput, assert_digest, some_or_return};
use sha2::Digest as _;

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let cuts = some_or_return!(input.cuts());
  let message = input.rest();

  assert_digest::<Sha224>(message, &cuts, &sha2::Sha224::digest(message));
  assert_digest::<Sha256>(message, &cuts, &sha2::Sha256::digest(message));
  assert_digest::<Sha384>(message, &cuts, &sha2::Sha384::digest(message));
  assert_digest::<Sha512>(message, &cuts, &sha2::Sha512::digest(message));
  assert_digest::<Sha512_256>(message, &cuts, &sha2::Sha512_256::digest(message));
}
