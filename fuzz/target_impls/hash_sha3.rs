use rscrypto::{Sha3_224, Sha3_256, Sha3_384, Sha3_512, Shake128, Shake256};
use rscrypto_fuzz::{FuzzInput, assert_digest, assert_squeeze, assert_xof_stream, some_or_return};
use sha3::Digest as _;
use tiny_keccak::Hasher as _;

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let cuts = some_or_return!(input.cuts());
  let squeezes = some_or_return!(input.cuts());
  let output_len = usize::from(u16::from_le_bytes(some_or_return!(input.bytes())) % 1025);
  let message = input.rest();

  macro_rules! check_digest {
    ($digest:ident) => {{
      let oracle = |message: &[u8]| sha3::$digest::digest(message);
      assert_digest::<$digest>(message, &cuts, &oracle(message));
      // Two messages of one length share a permutation.
      let (left, right) = message.split_at(message.len() / 2);
      let (a, b) = $digest::digest_pair(left, right);
      assert_eq!([&a[..], &b], [&oracle(left)[..], &oracle(right)]);
    }};
  }
  check_digest!(Sha3_224);
  check_digest!(Sha3_256);
  check_digest!(Sha3_384);
  check_digest!(Sha3_512);

  macro_rules! check_xof {
    ($xof:ident, $oracle:expr) => {{
      let mut oracle = $oracle;
      oracle.update(message);
      let mut expected = vec![0; output_len];
      oracle.finalize(&mut expected);
      let mut output = vec![0xa5; output_len];
      $xof::hash_into(message, &mut output);
      assert_eq!(output, expected);
      assert_squeeze($xof::xof(message), &squeezes, &expected);
      assert_xof_stream!($xof::new(), message, &cuts, &squeezes, &expected);
    }};
  }
  check_xof!(Shake128, tiny_keccak::Shake::v128());
  check_xof!(Shake256, tiny_keccak::Shake::v256());
}
