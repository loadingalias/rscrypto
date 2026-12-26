use rscrypto::{
  Aes256GcmKey, Ed25519PublicKey, HmacSha256Tag, MlDsa65SecretKey, MlKem768DecapsulationKey, MlKem768EncapsulationKey,
  P256PublicKey, P384PublicKey,
};
use rscrypto_fuzz::{FuzzInput, some_or_return};
use serde::de::value::{BytesDeserializer, Error, SeqDeserializer};

/// Each serde visitor has one type here. The constructors have their own targets.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let selector = some_or_return!(input.byte());
  let data = input.rest();
  match selector % 8 {
    0 => check(
      data,
      |data| Some(Aes256GcmKey::from_bytes(data.try_into().ok()?)),
      |key| key.as_bytes().to_vec(),
    ),
    1 => check(
      data,
      |data| Some(Ed25519PublicKey::from_bytes(data.try_into().ok()?)),
      |key| key.as_bytes().to_vec(),
    ),
    2 => check(
      data,
      |data| Some(HmacSha256Tag::from_bytes(data.try_into().ok()?)),
      |tag| tag.as_bytes().to_vec(),
    ),
    3 => check(
      data,
      |data| MlKem768EncapsulationKey::try_from_slice(data).ok(),
      |key| key.as_bytes().to_vec(),
    ),
    4 => check(
      data,
      |data| MlKem768DecapsulationKey::try_from_slice(data).ok(),
      |key| key.as_bytes().to_vec(),
    ),
    5 => check(
      data,
      |data| MlDsa65SecretKey::try_from_slice(data).ok(),
      |key| key.expose_secret().as_bytes().to_vec(),
    ),
    6 => check(
      data,
      |data| P256PublicKey::from_sec1_bytes(data).ok(),
      |key| key.as_sec1_bytes().to_vec(),
    ),
    _ => check(
      data,
      |data| P384PublicKey::from_sec1_bytes(data).ok(),
      |key| key.as_sec1_bytes().to_vec(),
    ),
  }
}

/// Both paths of a visitor, bytes and a sequence of `u8`, agree with the constructor.
fn check<T: serde::de::DeserializeOwned>(data: &[u8], import: fn(&[u8]) -> Option<T>, bytes: fn(&T) -> Vec<u8>) {
  let expected = import(data).as_ref().map(bytes);
  let ours = T::deserialize(BytesDeserializer::<Error>::new(data)).ok();
  assert_eq!(ours.as_ref().map(bytes), expected, "bytes");
  let ours = T::deserialize(SeqDeserializer::<_, Error>::new(data.iter().copied())).ok();
  assert_eq!(ours.as_ref().map(bytes), expected, "sequence");
}
