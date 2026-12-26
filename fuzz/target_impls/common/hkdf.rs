use rscrypto::HkdfOutputLengthError;
use rscrypto_fuzz::{FuzzInput, assert_hkdf_against_oracle, some_or_return, split_at_ratio};

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let salt_split: u8 = some_or_return!(input.byte());
  let ikm_split: u8 = some_or_return!(input.byte());
  let out_len_bytes: [u8; 2] = some_or_return!(input.bytes());
  let rest = input.rest();

  // Split into (salt, remainder), then (ikm, info).
  let (salt, remainder) = split_at_ratio(rest, salt_split);
  let (ikm, info) = split_at_ratio(remainder, ikm_split);

  // Exercise both valid and over-length expand requests without allocating
  // unbounded buffers.
  let out_len = usize::from(u16::from_le_bytes(out_len_bytes)).rem_euclid(Hkdf::MAX_OUTPUT_SIZE.strict_add(33));

  let hk = Hkdf::new(salt, ikm);
  let mut okm = vec![0u8; out_len];
  let ours_expand = hk.expand(info, &mut okm);

  let mut okm2 = vec![0u8; out_len];
  let ours_derive = Hkdf::derive(salt, ikm, info, &mut okm2);
  assert_eq!(
    ours_expand.is_ok(),
    ours_derive.is_ok(),
    "expand vs derive result mismatch"
  );

  // Property: extract then expand matches one-shot derive.
  let hk2 = Hkdf::extract(salt, ikm);
  assert_eq!(hk.prk(), hk2.prk(), "extract vs new PRK mismatch");

  if ours_expand.is_ok() {
    assert_eq!(okm, okm2, "expand vs derive bytes mismatch");
  }

  // Differential: rscrypto ↔ hkdf crate.
  let oracle = hkdf::Hkdf::<Hash>::new(Some(salt), ikm);
  let mut oracle_okm = vec![0u8; out_len];
  let oracle_expand = oracle.expand(info, &mut oracle_okm);
  assert_hkdf_against_oracle(ours_expand.is_ok(), &okm, oracle_expand.is_ok(), &oracle_okm);

  // The array functions have the same limit.
  let mut short = [0; 33];
  oracle.expand(info, &mut short).expect("the output is short");
  assert_eq!(hk.expand_array(info), Ok(short));
  assert_eq!(Hkdf::derive_array(salt, ikm, info), Ok(short));
  const TOO_LONG: usize = Hkdf::MAX_OUTPUT_SIZE + 1;
  assert_eq!(hk.expand_array::<TOO_LONG>(info), Err(HkdfOutputLengthError::new()));
  assert_eq!(
    Hkdf::derive_array::<TOO_LONG>(salt, ikm, info),
    Err(HkdfOutputLengthError::new())
  );

  // Differential: PRK import and two-part info, rscrypto ↔ hkdf crate.
  let (info_head, info_tail) = split_at_ratio(info, salt_split ^ ikm_split);
  let info_parts = [info_head, info_tail];
  let mut vectored = vec![0u8; out_len];
  let ours_vectored = Hkdf::from_prk(hk.prk()).expand_vectored(&info_parts, &mut vectored);
  let prk_oracle = hkdf::Hkdf::<Hash>::from_prk(hk.prk()).expect("a HashLen PRK is valid for the hkdf crate");
  let mut oracle_vectored = vec![0u8; out_len];
  let oracle_vectored_result = prk_oracle.expand_multi_info(&info_parts, &mut oracle_vectored);
  assert_hkdf_against_oracle(
    ours_vectored.is_ok(),
    &vectored,
    oracle_vectored_result.is_ok(),
    &oracle_vectored,
  );
}
