use rscrypto::AsconCxof128;
use rscrypto_fuzz::{FuzzInput, assert_squeeze, assert_xof_stream, some_or_return};

/// The fuzz workspace has no other implementation of Ascon-CXOF128. The published vectors are in the test suite.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let cuts = some_or_return!(input.cuts());
  let squeezes = some_or_return!(input.cuts());
  let [output_len, repeats] = some_or_return!(input.bytes()).map(usize::from);
  let (customization, message) = some_or_return!(input.split_rest());
  let customization = customization.repeat(repeats.rem_euclid(8).strict_add(1));

  let mut expected = vec![0xa5; output_len];
  let result = AsconCxof128::hash_into(&customization, message, &mut expected);
  let is_valid = customization.len() <= AsconCxof128::MAX_CUSTOMIZATION_LEN;
  assert_eq!(result.is_ok(), is_valid);
  let (Ok(reader), Ok(hasher)) = (
    AsconCxof128::xof(&customization, message),
    AsconCxof128::new(&customization),
  ) else {
    assert!(!is_valid);
    return;
  };
  assert!(is_valid);
  assert_squeeze(reader, &squeezes, &expected);
  assert_xof_stream!(hasher, message, &cuts, &squeezes, &expected);
}
