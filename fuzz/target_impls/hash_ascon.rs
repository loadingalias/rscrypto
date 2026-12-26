use ascon_hash::{
  AsconHash256 as OracleHash, AsconXof128 as OracleXof,
  digest::{Digest as _, ExtendableOutput as _},
};
use rscrypto::{AsconHash256, AsconXof};
use rscrypto_fuzz::{FuzzInput, assert_digest, assert_squeeze, assert_xof_stream, some_or_return};

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let cuts = some_or_return!(input.cuts());
  let squeezes = some_or_return!(input.cuts());
  let [output_len, chunk_len] = some_or_return!(input.bytes()).map(usize::from);
  let message = input.rest();
  let digest = |message: &[u8]| <[u8; 32]>::from(OracleHash::digest(message));
  let xof = |message: &[u8]| {
    let mut output = vec![0; output_len];
    OracleXof::digest_xof(message, &mut output);
    output
  };

  assert_digest::<AsconHash256>(message, &cuts, &digest(message));

  let expected = xof(message);
  let mut output = vec![0xa5; output_len];
  AsconXof::hash_into(message, &mut output);
  assert_eq!(output, expected);
  assert_squeeze(AsconXof::xof(message), &squeezes, &expected);
  assert_xof_stream!(AsconXof::new(), message, &cuts, &squeezes, &expected);

  // Messages of one length share a permutation.
  let messages: Vec<&[u8]> = message.chunks(chunk_len.strict_add(1)).take(17).collect();
  let mut digests = vec![[0xa5; 32]; messages.len()];
  AsconHash256::digest_many(&messages, &mut digests);
  let expected: Vec<_> = messages.iter().map(|message| digest(message)).collect();
  assert_eq!(digests, expected);
  let mut outputs = vec![0xa5; output_len.strict_mul(messages.len())];
  AsconXof::hash_many_into(&messages, output_len, &mut outputs);
  let expected: Vec<u8> = messages.iter().flat_map(|message| xof(message)).collect();
  assert_eq!(outputs, expected);
}
