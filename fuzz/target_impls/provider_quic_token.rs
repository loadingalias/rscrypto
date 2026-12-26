use aes_gcm::{
  Aes256Gcm, KeyInit as _,
  aead::{Aead as _, Payload},
};
use hkdf::Hkdf;
use hmac::{Hmac, Mac as _};
use rscrypto_fuzz::{FuzzInput, some_or_return};
use rscrypto_rustls::quic::{AddressTokenKey, StatelessResetKey};
use rustls::Error;
use sha2::Sha256;

/// The oracle seals each address token, and judges it after one change. It also computes each reset token.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [kind, aad_changes, random_fails] = some_or_return!(input.bytes());
  let zeros = u16::from_le_bytes(some_or_return!(input.bytes())) % 5000;
  let mutation = some_or_return!(input.bit_mutation());
  let key: [u8; 32] = some_or_return!(input.bytes());
  let nonce: [u8; 16] = some_or_return!(input.bytes());
  let (text, noise) = some_or_return!(input.split_rest());
  let (aad, other_aad) = noise.split_at(noise.len() / 2);

  DRAWS.set([key, key].concat());
  let ours = AddressTokenKey::generate(&Draws).expect("the source has two keys");
  let reset = StatelessResetKey::generate(&Draws).expect("the source has two keys");
  let mut mac = Hmac::<Sha256>::new_from_slice(&key).expect("HMAC takes each key");
  mac.update(text);
  assert_eq!(reset.token(text), mac.finalize().into_bytes()[..16]);

  // The nonce of a token gives it a key of its own.
  let cipher = |nonce: &[u8]| {
    let mut own = [0; 32];
    let secret = Hkdf::<Sha256>::from_prk(&key).expect("the key has the length of a hash");
    let info = [b"rscrypto-rustls QUIC token v1", nonce];
    secret.expand_multi_info(&info, &mut own).expect("the output is short");
    Aes256Gcm::new(&own.into())
  };

  let text = [text, &vec![0; usize::from(zeros)]].concat();
  let payload = Payload { msg: &text, aad };
  let mut sealed = cipher(&nonce)
    .encrypt(&Default::default(), payload)
    .expect("the text is short");
  sealed.extend(nonce);
  let random_fails = random_fails % 4 == 3;
  DRAWS.set(if random_fails { Vec::new() } else { nonce.to_vec() });
  let error = match text.len() {
    0..=4096 => random_fails.then_some(Error::FailedToGetRandomBytes),
    _ => Some(Error::EncryptError),
  };
  // The buffer has 32 spare bytes for the tag and the nonce.
  let unsealed = [&text[..], &[0x5a; 32]].concat();
  let mut token = unsealed.clone();
  assert_eq!(ours.seal(&Draws, &mut token, aad).err(), error);
  assert_eq!(token, *if error.is_none() { &sealed } else { &unsealed });
  let mut short = noise[..noise.len().min(31)].to_vec();
  assert_eq!(ours.seal(&Draws, &mut short, aad), Err(Error::EncryptError));
  assert!(noise.starts_with(&short));

  mutation.change_any(kind, noise, &mut sealed);
  let aad = if aad_changes % 4 == 3 { other_aad } else { aad };
  let mut opened = sealed.clone();
  let result = ours.open(&mut opened, aad).map(|text| text.to_vec());
  // A refused length leaves the token unchanged. A refused tag clears the text.
  let text_len = sealed.len().checked_sub(32).filter(|len| *len <= 4096);
  let expected = text_len.and_then(|len| {
    let (msg, nonce) = sealed.split_at(len.strict_add(16));
    let text = cipher(nonce).decrypt(&Default::default(), Payload { msg, aad }).ok();
    sealed[..len].fill(0);
    text
  });
  assert_eq!(result, expected.ok_or(Error::DecryptError));
  assert!(result.is_ok() || opened == sealed);
}

include!("common/random.rs");
