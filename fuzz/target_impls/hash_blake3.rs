use rscrypto::Xof as _;
use rscrypto_fuzz::some_or_return;

mod hash_blake3_bao;
mod hash_blake3_batch;

include!("common/blake3.rs");

pub(super) fn run(data: &[u8]) {
  hash_blake3_bao::run(data);
  hash_blake3_batch::run(data);

  let stream = some_or_return!(Stream::new(&mut FuzzInput::new(data)));
  assert_eq!(
    Blake3::digest(&stream.message),
    *blake3::hash(&stream.message).as_bytes()
  );
  stream.check(Blake3::new(), Blake3::xof(&stream.message), blake3::Hasher::new());
}
