use rscrypto::{Argon2Block, Argon2Context, Argon2Params, VerificationError};
use rscrypto_fuzz::{FuzzInput, pad_salt_to, some_or_return};

/// The oracle judges the costs, the lengths, and each verifier.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [
    memory,
    time,
    lanes,
    output_len,
    salt_len,
    memory_blocks,
    change,
    has_context,
  ] = some_or_return!(input.bytes());
  let mutation = some_or_return!(input.bit_mutation());
  let (password, noise) = some_or_return!(input.split_rest());
  // With one lane, 512 and 516 KiB give 128 and 129 blocks per segment.
  // Only the latter needs a second block of independent addresses.
  let [memory, time, lanes] = if ALGORITHM != argon2::Algorithm::Argon2d && memory >= 254 {
    [if memory == 254 { 512 } else { 516 }, 1, 1]
  } else {
    [memory % 64, time % 4, lanes % 5].map(u32::from)
  };
  let salt = &pad_salt_to::<32>(noise, salt_len)[..usize::from(salt_len % 33)];
  let mut output = vec![0; usize::from(output_len % 101)];

  let params = Argon2Params::new(memory, time, lanes);
  assert_eq!(params.is_ok(), argon2::Params::new(memory, time, lanes, None).is_ok());
  let Ok(params) = params else { return };

  let context = if has_context % 2 == 0 { &[] } else { noise };
  let (associated, secret) = context.split_at(context.len().min(argon2::AssociatedData::MAX_LEN));
  let oracle = |len: usize| {
    let mut params = argon2::ParamsBuilder::new();
    params.m_cost(memory).t_cost(time).p_cost(lanes).output_len(len);
    params.data(argon2::AssociatedData::new(associated)?);
    let mut output = vec![0; len];
    argon2::Argon2::new_with_secret(secret, ALGORITHM, argon2::Version::V0x13, params.build()?)?.hash_password_into(
      password,
      salt,
      &mut output,
    )?;
    Ok::<_, argon2::Error>(output)
  };

  let expected = oracle(output.len()).ok();
  let mut in_memory = output.clone();
  let blocks_len = if memory_blocks == u8::MAX {
    memory
  } else {
    u32::from(memory_blocks)
  };
  let mut blocks = vec![Argon2Block::ZERO; usize::try_from(blocks_len).expect("at most 516 blocks")];
  let has_memory = blocks_len >= params.memory_blocks();
  let results = if context.is_empty() {
    [
      Hasher::derive(&params, password, salt, &mut output),
      Hasher::derive_with_memory(&params, password, salt, &mut in_memory, &mut blocks),
    ]
  } else {
    let context = Argon2Context::new(secret, associated);
    [
      Hasher::derive_with_context(&params, context, password, salt, &mut output),
      Hasher::derive_with_context_and_memory(&params, context, password, salt, &mut in_memory, &mut blocks),
    ]
  };
  assert_eq!(results[0].ok().map(|()| output), expected);
  assert_eq!(
    results[1].ok().map(|()| in_memory),
    expected.clone().filter(|_| has_memory)
  );

  // The verifiers have no context.
  let mut verifier = expected.unwrap_or_default();
  mutation.change_any(change, noise, &mut verifier);
  let is_genuine = context.is_empty() && oracle(verifier.len()).is_ok_and(|expected| expected == verifier);
  if context.is_empty() {
    let verdicts =
      [is_genuine, is_genuine && has_memory].map(|is_valid| is_valid.then_some(()).ok_or(VerificationError::new()));
    let results = [
      Hasher::verify(&params, password, salt, &verifier),
      Hasher::verify_with_memory(&params, password, salt, &verifier, &mut blocks),
    ];
    assert_eq!(results, verdicts);
  }
}
