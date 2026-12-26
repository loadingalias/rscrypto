use rscrypto::Adler32;
use rscrypto_fuzz::{FuzzInput, assert_buffered, assert_checksum, some_or_return};

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let cuts = some_or_return!(input.cuts());
  let data = &some_or_return!(input.repeated_rest())[..];

  let mut oracle = simd_adler32::Adler32::new();
  oracle.write(data);
  let expected = oracle.finish();
  assert_checksum::<Adler32>(data, &cuts, expected);
  assert_buffered!(Adler32::buffered(), data, &cuts, expected);
}
