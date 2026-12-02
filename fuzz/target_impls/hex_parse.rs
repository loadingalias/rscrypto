use core::{
  assert_matches,
  fmt::{Debug, UpperHex},
  str::FromStr,
};

use rscrypto::{
  Aes256GcmKey, Aes256GcmTag, Ed25519PublicKey, Ed25519SecretKey, Ed25519Signature, InvalidHexError, X25519PublicKey,
  X25519SecretKey, X25519SharedSecret, aead::Nonce96,
};
use rscrypto_fuzz::{FuzzInput, some_or_return};

fn ascii_candidate(bytes: &[u8], len: usize) -> String {
  if len == 0 {
    return String::new();
  }

  if bytes.is_empty() {
    return "~".repeat(len);
  }

  bytes
    .iter()
    .copied()
    .cycle()
    .take(len)
    .map(|byte| char::from(byte.rem_euclid(95).strict_add(32)))
    .collect()
}

fn exercise_public_parse<T>(value: T, candidate: &str)
where
  T: Copy + Eq + Debug + core::fmt::Display + UpperHex + FromStr<Err = InvalidHexError>,
{
  let lower = value.to_string();
  let upper = format!("{value:X}");
  let short = lower
    .get(..lower.len().strict_sub(1))
    .expect("hex rendering has an ASCII boundary before its final byte");

  assert_eq!(
    lower.parse::<T>().expect("lowercase rendering must parse"),
    value,
    "public lower parse mismatch"
  );
  assert_eq!(
    upper.parse::<T>().expect("uppercase rendering must parse"),
    value,
    "public upper parse mismatch"
  );
  assert_eq!(
    short.parse::<T>(),
    Err(InvalidHexError::InvalidLength),
    "public invalid length mismatch"
  );

  if let Ok(parsed) = candidate.parse::<T>() {
    assert_eq!(
      parsed
        .to_string()
        .parse::<T>()
        .expect("parsed value must round-trip through lowercase rendering"),
      parsed
    );
    assert_eq!(
      format!("{parsed:X}")
        .parse::<T>()
        .expect("parsed value must round-trip through uppercase rendering"),
      parsed
    );
  }
}

fn exercise_sensitive_parse<T>(
  value: T,
  lower: String,
  upper: String,
  candidate: &str,
  equivalent: impl Fn(&T, &T) -> bool,
) where
  T: Debug + FromStr<Err = InvalidHexError>,
{
  let short = lower
    .get(..lower.len().strict_sub(1))
    .expect("hex rendering has an ASCII boundary before its final byte");

  assert!(
    equivalent(
      &lower.parse::<T>().expect("lowercase secret rendering must parse"),
      &value
    ),
    "sensitive lower parse mismatch"
  );
  assert!(
    equivalent(
      &upper.parse::<T>().expect("uppercase secret rendering must parse"),
      &value
    ),
    "sensitive upper parse mismatch"
  );
  assert_matches!(
    short.parse::<T>(),
    Err(InvalidHexError::InvalidLength),
    "sensitive invalid length mismatch"
  );

  if let Ok(parsed) = candidate.parse::<T>() {
    let rendered = format!("{parsed:?}");
    assert!(!rendered.is_empty(), "sensitive debug output must exist");
  }
}

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let nonce_bytes: [u8; 12] = some_or_return!(input.bytes());
  let tag_bytes: [u8; 16] = some_or_return!(input.bytes());
  let key_bytes: [u8; 32] = some_or_return!(input.bytes());
  let public_bytes: [u8; 32] = some_or_return!(input.bytes());
  let secret_bytes: [u8; 32] = some_or_return!(input.bytes());
  let signature_bytes: [u8; 64] = some_or_return!(input.bytes());
  let candidate_bytes = input.rest();

  let nonce_candidate = ascii_candidate(candidate_bytes, Nonce96::LENGTH.strict_mul(2));
  let tag_candidate = ascii_candidate(candidate_bytes, Aes256GcmTag::LENGTH.strict_mul(2));
  let key_candidate = ascii_candidate(candidate_bytes, Aes256GcmKey::LENGTH.strict_mul(2));
  let public_candidate = ascii_candidate(candidate_bytes, Ed25519PublicKey::LENGTH.strict_mul(2));
  let secret_candidate = ascii_candidate(candidate_bytes, Ed25519SecretKey::LENGTH.strict_mul(2));
  let signature_candidate = ascii_candidate(candidate_bytes, Ed25519Signature::LENGTH.strict_mul(2));
  let x25519_public_candidate = ascii_candidate(candidate_bytes, X25519PublicKey::LENGTH.strict_mul(2));
  let x25519_secret_candidate = ascii_candidate(candidate_bytes, X25519SecretKey::LENGTH.strict_mul(2));
  let x25519_shared_candidate = ascii_candidate(candidate_bytes, X25519SharedSecret::LENGTH.strict_mul(2));

  let nonce = Nonce96::from_bytes(nonce_bytes);
  exercise_public_parse(nonce, &nonce_candidate);

  let tag = Aes256GcmTag::from_bytes(tag_bytes);
  exercise_sensitive_parse(
    tag,
    tag.to_string(),
    format!("{tag:X}"),
    &tag_candidate,
    |left, right| left.ct_eq(right).declassify(),
  );

  let key = Aes256GcmKey::from_bytes(key_bytes);
  exercise_sensitive_parse(
    key.duplicate_secret(),
    format!("{}", key.display_secret()),
    format!("{}", key.display_secret()).to_uppercase(),
    &key_candidate,
    |left, right| left.ct_eq(right).declassify(),
  );

  let public = Ed25519PublicKey::from_bytes(public_bytes);
  exercise_public_parse(public, &public_candidate);

  let secret = Ed25519SecretKey::from_bytes(secret_bytes);
  exercise_sensitive_parse(
    secret.duplicate_secret(),
    format!("{}", secret.display_secret()),
    format!("{}", secret.display_secret()).to_uppercase(),
    &secret_candidate,
    |left, right| left.ct_eq(right).declassify(),
  );

  let signature = Ed25519Signature::from_bytes(signature_bytes);
  exercise_public_parse(signature, &signature_candidate);

  let x25519_public = X25519PublicKey::from_bytes(public_bytes);
  exercise_public_parse(x25519_public, &x25519_public_candidate);

  let x25519_secret = X25519SecretKey::from_bytes(secret_bytes);
  exercise_sensitive_parse(
    x25519_secret.duplicate_secret(),
    format!("{}", x25519_secret.display_secret()),
    format!("{}", x25519_secret.display_secret()).to_uppercase(),
    &x25519_secret_candidate,
    |left, right| left.ct_eq(right).declassify(),
  );

  let x25519_shared = X25519SharedSecret::from_bytes(key_bytes);
  exercise_sensitive_parse(
    x25519_shared.duplicate_secret(),
    format!("{}", x25519_shared.display_secret()),
    format!("{}", x25519_shared.display_secret()).to_uppercase(),
    &x25519_shared_candidate,
    |left, right| left.ct_eq(right).declassify(),
  );
}
