use rscrypto::{Scrypt, ScryptBlock, ScryptParams, VerificationError};
use rscrypto_fuzz::{FuzzInput, some_or_return};

/// The oracle judges the costs, the lengths, and each verifier.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [log_n, r, p, output_len, memory_blocks, change] = some_or_return!(input.bytes());
  let mutation = some_or_return!(input.bit_mutation());
  let (password, salt) = some_or_return!(input.split_rest());
  let (log_n, r, p) = (log_n % 7, u32::from(r % 5), u32::from(p % 5));
  let mut output = vec![0; usize::from(output_len % 101)];

  let params = ScryptParams::new(log_n, r, p);
  // The oracle also accepts `N = 1`, which RFC 7914 section 2 excludes.
  let oracle = scrypt::Params::new(log_n, r, p).ok().filter(|_| log_n != 0);
  assert_eq!(params.is_ok(), oracle.is_some());
  let (Ok(params), Some(oracle)) = (params, oracle) else {
    return;
  };
  let oracle = |len: usize| {
    let mut output = vec![0; len];
    scrypt::scrypt(password, salt, &oracle, &mut output).map(|()| output)
  };

  let expected = oracle(output.len()).ok();
  let mut in_memory = output.clone();
  let mut blocks = vec![ScryptBlock::ZERO; usize::from(memory_blocks).strict_mul(3)];
  let has_memory = blocks.len() >= params.memory_blocks().expect("the costs are small");
  let results = [
    Scrypt::derive(&params, password, salt, &mut output),
    Scrypt::derive_with_memory(&params, password, salt, &mut in_memory, &mut blocks),
  ];
  assert_eq!(results[0].ok().map(|()| output), expected);
  assert_eq!(
    results[1].ok().map(|()| in_memory),
    expected.clone().filter(|_| has_memory)
  );

  let mut verifier = expected.unwrap_or_default();
  mutation.change_any(change, salt, &mut verifier);
  let is_genuine = oracle(verifier.len()).is_ok_and(|expected| expected == verifier);
  let verdicts =
    [is_genuine, is_genuine && has_memory].map(|is_valid| is_valid.then_some(()).ok_or(VerificationError::new()));
  let results = [
    Scrypt::verify(&params, password, salt, &verifier),
    Scrypt::verify_with_memory(&params, password, salt, &verifier, &mut blocks),
  ];
  assert_eq!(results, verdicts);
}
