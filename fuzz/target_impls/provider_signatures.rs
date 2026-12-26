use rscrypto_fuzz::{FuzzInput, some_or_return};
use rscrypto_rustls::verify::ALL_ALGORITHMS;

/// One oracle signs a message. After one change, each algorithm of the provider judges as its oracle does.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [signer, part, kind] = some_or_return!(input.bytes());
  let mutation = some_or_return!(input.bit_mutation());
  let seed = some_or_return!(input.bytes());
  let (message, noise) = some_or_return!(input.split_rest());

  let signer = &JUDGES[usize::from(signer).rem_euclid(JUDGES.len())];
  let (public, signature) = some_or_return!((signer.sign)(&seed, message));
  let mut parts = [public, message.to_vec(), signature];
  mutation.change_any(kind, noise, &mut parts[usize::from(part % 3)]);
  let [public, message, signature] = &parts;
  assert_eq!(ALL_ALGORITHMS.len(), JUDGES.len());
  for (ours, judge) in ALL_ALGORITHMS.iter().zip(&JUDGES) {
    assert_eq!(
      (ours.public_key_alg_id(), ours.signature_alg_id()),
      (judge.public_key, judge.signature)
    );
    let result = ours.verify_signature(public, message, signature);
    assert_eq!(result.is_ok(), (judge.verify)(public, message, signature), "{judge:?}");
  }
}

include!("common/signatures.rs");
