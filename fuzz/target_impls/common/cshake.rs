use cshake::digest::{ExtendableOutput as _, Update as _};
use rscrypto_fuzz::{FuzzInput, assert_squeeze, assert_xof_stream, some_or_return};

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let cuts = some_or_return!(input.cuts());
  let squeezes = some_or_return!(input.cuts());
  let [output_len, name_len] = some_or_return!(input.bytes()).map(usize::from);
  let (customization, message) = some_or_return!(input.split_rest());
  let (name, customization) = customization.split_at(name_len.min(customization.len()));

  let mut oracle = Oracle::new_with_function_name(name, customization);
  oracle.update(message);
  let mut expected = vec![0; output_len];
  oracle.finalize_xof_into(&mut expected);

  let mut output = vec![0xa5; output_len];
  Cshake::hash_into(name, customization, message, &mut output);
  assert_eq!(output, expected);
  assert_squeeze(Cshake::xof(name, customization, message), &squeezes, &expected);
  assert_xof_stream!(Cshake::new(name, customization), message, &cuts, &squeezes, &expected);
}
