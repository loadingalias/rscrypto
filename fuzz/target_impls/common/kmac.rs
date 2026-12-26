use cshake::digest::{ExtendableOutput as _, Update as _};
use rscrypto::VerificationError;
use rscrypto_fuzz::{FuzzInput, some_or_return};

/// KMAC is cSHAKE of the padded key, the message, and the output length (SP 800-185 section 4.3).
fn oracle(key: &[u8], customization: &[u8], message: &[u8], output: &mut [u8]) {
  let mut padded_key = [&left_encode(RATE)[..], &left_encode(key.len().strict_mul(8)), key].concat();
  padded_key.resize(padded_key.len().next_multiple_of(RATE), 0);
  let mut output_bits = left_encode(output.len().strict_mul(8));
  // The other encoding has the same bytes, with the count at the end.
  output_bits.rotate_left(1);

  let mut oracle = Oracle::new_with_function_name(b"KMAC", customization);
  for part in [&padded_key[..], message, &output_bits] {
    oracle.update(part);
  }
  oracle.finalize_xof_into(output);
}

/// The number of bytes of a number, and the number (SP 800-185 section 2.3.1).
fn left_encode(number: usize) -> Vec<u8> {
  let bytes = number.to_be_bytes();
  // The number zero has one byte.
  let zeros = (number.leading_zeros() / 8).min(usize::BITS / 8 - 1) as usize;
  let bytes = &bytes[zeros..];
  let count = u8::try_from(bytes.len()).expect("a number has at most eight bytes");
  [&[count], bytes].concat()
}

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let cuts = some_or_return!(input.cuts());
  let mutation = some_or_return!(input.bit_mutation());
  let [output_len, key_len] = some_or_return!(input.bytes()).map(usize::from);
  let (customization, message) = some_or_return!(input.split_rest());
  let (key, customization) = customization.split_at(key_len.min(customization.len()));

  let mut expected = vec![0; output_len];
  oracle(key, customization, message, &mut expected);
  let mut tag = vec![0xa5; output_len];
  Kmac::mac_into(key, customization, message, &mut tag);
  assert_eq!(tag, expected);
  let mut expected_array = [0; 33];
  oracle(key, customization, message, &mut expected_array);
  assert_eq!(Kmac::mac_array(key, customization, message), expected_array);

  // The authentication functions refuse a short tag. The primitive functions refuse only an empty tag.
  let verdict = |is_valid| {
    if is_valid {
      Ok(())
    } else {
      Err(VerificationError::new())
    }
  };
  let mut forged = expected.clone();
  if !forged.is_empty() {
    mutation.apply(&mut forged);
  }
  for (tag, is_genuine) in [(&expected, true), (&forged, false)] {
    let authenticates = verdict(is_genuine && output_len >= Kmac::MIN_AUTH_TAG_SIZE);
    let is_equal = verdict(is_genuine && output_len != 0);
    assert_eq!(Kmac::verify_tag(key, customization, message, tag), authenticates);
    assert_eq!(Kmac::verify_tag_primitive(key, customization, message, tag), is_equal);
    let mut kmac = Kmac::new(key, customization);
    for _ in 0..2 {
      cuts.parts(message).iter().for_each(|part| kmac.update(part));
      let mut output = vec![0xa5; output_len];
      kmac.finalize_into(&mut output);
      assert_eq!(output, expected);
      assert_eq!(kmac.verify(tag), authenticates);
      assert_eq!(kmac.verify_primitive(tag), is_equal);
      kmac.reset();
    }
  }
}
