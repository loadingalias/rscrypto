use rscrypto::{Blake3DeriveContext, Xof as _};
use rscrypto_fuzz::{some_or_return, split_at_ratio};

include!("common/blake3.rs");

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let context_ratio = some_or_return!(input.byte());
  let stream = some_or_return!(Stream::new(&mut input));
  let material = &stream.message;

  let (context, _) = split_at_ratio(input.rest(), context_ratio);
  let context = String::from_utf8_lossy(context);
  let context = context.as_ref();
  let prepared = Blake3DeriveContext::new(context);
  let expected = blake3::derive_key(context, material);
  assert_eq!(Blake3::derive_key(context, material), expected);
  assert_eq!(Blake3::derive_key_with(&prepared, material), expected);
  // This constructor accepts one chunk.
  if context.len() <= 1024 {
    let prepared = Blake3DeriveContext::new_const(context);
    assert_eq!(Blake3::derive_key_with(&prepared, material), expected);
  }

  // This mode has no function that gives the output in one step.
  let mut finished = Blake3::new_derive_key_from(&prepared);
  finished.update(material);
  let hasher = Blake3::new_derive_key(context);
  stream.check(hasher, finished.finalize_xof(), blake3::Hasher::new_derive_key(context));
}
