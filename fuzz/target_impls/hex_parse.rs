use core::str::FromStr;

use rscrypto::{
  Aes256GcmKey, Aes256GcmTag, Ed25519PublicKey, Ed25519SecretKey, Ed25519Signature, InvalidHexError, X25519PublicKey,
  X25519SecretKey, X25519SharedSecret, aead::Nonce96,
};
use rscrypto_fuzz::{BitMutation, FuzzInput, some_or_return};

/// The digits of the standard library judge the text of each type after one change.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [case, kind] = some_or_return!(input.bytes());
  let mutation = some_or_return!(input.bit_mutation());
  let (value, noise) = some_or_return!(input.split_rest());
  let text = Text {
    case,
    kind,
    mutation,
    value,
    noise,
  };

  macro_rules! public {
    ($($Type:ident),*) => {$(
      assert_parse(&text, |value: &$Type| value.to_bytes(), |value, lower| {
        assert_eq!([value.to_string(), format!("{value:x}")], [lower; 2]);
        assert_eq!(format!("{value:X}"), lower.to_uppercase());
      });
    )*};
  }
  macro_rules! secret {
    ($($Type:ident),*) => {$(
      assert_parse(&text, |value: &$Type| *value.as_bytes(), |value, lower| {
        assert_eq!(value.display_secret().to_string(), lower);
      });
    )*};
  }
  public!(
    Nonce96,
    Aes256GcmTag,
    Ed25519PublicKey,
    Ed25519Signature,
    X25519PublicKey
  );
  secret!(Aes256GcmKey, Ed25519SecretKey, X25519SecretKey, X25519SharedSecret);
}

struct Text<'a> {
  /// Each set bit makes one digit of eight a capital letter.
  case: u8,
  kind: u8,
  mutation: BitMutation,
  value: &'a [u8],
  noise: &'a [u8],
}

fn assert_parse<T: FromStr<Err = InvalidHexError>, const N: usize>(
  text: &Text<'_>,
  bytes: impl Fn(&T) -> [u8; N],
  assert_format: impl Fn(&T, &str),
) {
  let value = text.value.iter().chain([&0]).cycle().take(N);
  let digits: String = value.map(|byte| format!("{byte:02x}")).collect();
  let has_capital = |index: usize| {
    text
      .case
      .rotate_right(u32::try_from(index % 8).expect("a small number"))
      & 1
      == 1
  };
  let digits = digits.bytes().enumerate();
  let mut digits = digits
    .map(|(index, digit)| {
      if has_capital(index) {
        digit.to_ascii_uppercase()
      } else {
        digit
      }
    })
    .collect();
  text.mutation.change_any(text.kind, text.noise, &mut digits);
  let digits = String::from_utf8_lossy(&digits);

  let parsed = digits.parse::<T>();
  let expected = decode(&digits);
  assert_eq!(
    parsed.as_ref().map(&bytes).map_err(|error| *error),
    expected,
    "{digits:?}"
  );
  if let Ok(parsed) = parsed {
    assert_format(&parsed, &digits.to_lowercase());
  }
}

fn decode<const N: usize>(text: &str) -> Result<[u8; N], InvalidHexError> {
  if text.len() != N.strict_mul(2) {
    return Err(InvalidHexError::InvalidLength);
  }
  let mut value = [0; N];
  for (index, byte) in text.bytes().enumerate() {
    let digit = char::from(byte)
      .to_digit(16)
      .ok_or(InvalidHexError::InvalidChar { byte, index })?;
    let out = &mut value[index / 2];
    *out = *out << 4 | u8::try_from(digit).expect("a hexadecimal digit");
  }
  Ok(value)
}
