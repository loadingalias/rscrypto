//! The public operations that clear their dead stack and that no other module here calls.
//!
//! `scripts/stack/frames.py` compares the depth of each scrubbed worker with its scrub. This module
//! only has to link them, so it needs no boundary for each operation.

use alloc::{alloc::Global, boxed::Box, vec};
use core::hint::black_box;

use rscrypto::aead::{
  Nonce96, Nonce192,
  expert::{
    AeadWithNonce,
    header_protection::{ChaCha20HeaderProtection, ChaCha20HeaderProtectionKey},
  },
};
use rscrypto::auth::rsa::expert::RsaPkcs1v15Decrypt;
use rscrypto::*;

fn fill(out: &mut [u8]) -> Result<(), ()> {
  out.fill(black_box(23));
  Ok(())
}

macro_rules! aead {
  ($cipher:ident, $key:ident) => {{
    let cipher = $cipher::new(&$key::from_bytes(black_box([19; $key::LENGTH])));
    let nonce = <$cipher as Aead>::Nonce::from_bytes(black_box([20; _]));
    for len in black_box([0, 29, 1029]) {
      let mut data = vec![37u8; len];
      let tag = cipher
        .encrypt_in_place(&nonce, black_box(b"frame review"), &mut data)
        .expect("AEAD seal");
      black_box(cipher.decrypt_in_place(&nonce, black_box(b"frame review"), &mut data, &tag)).expect("AEAD open");
      black_box(data);
    }
  }};
}

/// A message in two pieces, whose lengths the compiler does not know.
macro_rules! segments {
  ($cipher:ident, $key:ident) => {{
    let cipher = $cipher::new(&$key::from_bytes(black_box([19; $key::LENGTH])));
    let nonce = Nonce96::from_bytes(black_box([20; 12]));
    let aad = black_box(b"frame review");
    let mut data = black_box([37u8; 1029]);
    let mut sealed = [0; 1029];
    let (head, tail) = data.split_at(black_box(1024));
    let tag = cipher
      .encrypt_gather(&nonce, aad, [head, tail], &mut sealed)
      .expect("AEAD seal");
    data = sealed;
    let (head, tail) = data.split_at_mut(black_box(1024));
    black_box(cipher.decrypt_in_place_segments(&nonce, aad, &mut [head, tail], &tag)).expect("AEAD open");
  }};
}

macro_rules! mac {
  ($mac:ident) => {{
    let key = black_box(&[21; 32]);
    let message = black_box(&[37u8; 1029][..]);
    let tag = $mac::mac(key, message);
    black_box($mac::verify_tag(key, message, &tag)).expect("a valid tag");
    let mut mac = $mac::new(key);
    mac.update(message);
    black_box(mac.finalize());
    black_box(mac.verify(&tag)).expect("a valid tag");
    mac.reset();
    black_box(mac);
  }};
}

macro_rules! kmac {
  ($mac:ident) => {{
    let key = black_box(&[21; 32]);
    let message = black_box(&[37u8; 1029][..]);
    let mut tag = [0; 100];
    $mac::mac_into(key, b"frame review", message, &mut tag);
    black_box($mac::verify_tag(key, b"frame review", message, &tag)).expect("a valid tag");
    let mut mac = $mac::new(key, b"frame review");
    mac.update(message);
    mac.finalize_into(&mut tag);
    black_box(mac.verify(&tag)).expect("a valid tag");
    mac.reset();
    black_box((mac, tag));
  }};
}

macro_rules! blake2 {
  ($hash:ident, $key:ident, $params:ident, $build:ident) => {{
    let key = $key::new(black_box(&[22; 32])).expect("a key length");
    let message = black_box(&[37u8; 1029][..]);
    black_box($hash::keyed_digest(key, message));
    let mut hash = $hash::new_keyed(key);
    hash.update(message);
    black_box(hash.clone().finalize());
    hash.reset();
    black_box(hash);
    black_box($params::new().key(key).$build());
  }};
}

macro_rules! password_record {
  ($service:ident, $params:expr, $block:ident) => {{
    let (service, password) = (
      $service::new($params).expect("an accepted profile"),
      black_box(b"password"),
    );
    let record = service
      .hash_password_with(password, |out| fill(out))
      .expect("a password record");
    black_box(service.verify_password(password, &record)).expect("the password of the record");
    let mut memory = vec![$block::ZERO; 64];
    black_box(service.verify_password_with_memory(password, &record, &mut memory)).expect("the password of the record");
  }};
}

macro_rules! ecdsa {
  ($secret:ident, $pair:ident) => {{
    let secret = $secret::try_generate_with(|out| fill(out)).expect("a secret key");
    let mut der = [0; $secret::PKCS8_DER_LENGTH];
    secret.to_pkcs8_der_into(&mut der);
    black_box($secret::from_pkcs8_der(&der)).expect("a PKCS #8 key");
    black_box($secret::from_sec1_der(&der)).expect_err("another format");
    black_box(secret.public_key());
    black_box(secret.try_public_key_blinded_with(|out| fill(out))).expect("a public key");
    black_box(secret.try_sign(black_box(b"frame review"))).expect("a signature");
    black_box(secret.try_sign_blinded_with(black_box(b"frame review"), |out| fill(out))).expect("a signature");
    let pair = $pair::from_secret_key(secret);
    black_box(pair.try_sign(black_box(b"frame review"))).expect("a signature");
  }};
}

macro_rules! ecdh {
  ($secret:ident) => {{
    let peer = $secret::try_generate_with(|out| fill(out))
      .expect("a secret key")
      .public_key();
    let secret = $secret::try_generate_with(|out| fill(out)).expect("a secret key");
    black_box(secret.diffie_hellman(&peer));
  }};
}

/// One profile for each hash suite and security parameter. The `s` and `f` profiles share their code.
macro_rules! slh_dsa {
  ($($profile:ident, $secret:ident;)+) => {$({
    let random = |out: &mut [u8]| fill(out).map_err(|()| SlhDsaError::RandomGenerationFailed);
    let (_, secret) = $profile::generate_keypair(random).expect("SLH-DSA key generation");
    let mut der = [0; $secret::PKCS8_DER_LENGTH];
    secret.to_pkcs8_der_into(&mut der);
    let secret = $secret::from_pkcs8_der(&der).expect("a PKCS #8 key");
    let mut signature = Box::new([0; $profile::SIGNATURE_LENGTH]);
    secret.sign_deterministic(black_box(b"frame review"), b"", &mut signature).expect("a signature");
    black_box(signature);
  })+};
}

macro_rules! ml_kem {
  ($($profile:ident, $seed:ident, $prepared:ident;)+) => {$({
    let mut der = [0; $seed::PKCS8_DER_LENGTH];
    $seed::from_bytes(black_box([30; _])).to_pkcs8_der_into(&mut der);
    let seed = black_box($seed::from_pkcs8_der(&der)).expect("a PKCS #8 seed");
    black_box(seed.keypair());
    let random = |out: &mut [u8]| fill(out).map_err(|()| MlKemError::RandomGenerationFailed);
    let (public, secret) = $profile::generate_prepared_keypair_in(random, Global).expect("a key pair");
    black_box($prepared::try_from_slice(secret.expose_secret().as_bytes())).expect("an expanded key");
    black_box(public.prepare().encapsulate(random)).expect("a ciphertext");
  })+};
}

macro_rules! ml_dsa {
  ($($profile:ident, $seed:ident, $secret:ident;)+) => {$({
    let mut der = [0; $seed::PKCS8_DER_LENGTH];
    $seed::from_bytes(black_box([31; _])).to_pkcs8_der_into(&mut der);
    black_box($seed::from_pkcs8_der(&der)).expect("a PKCS #8 seed");
    let (_, secret) = $profile::keypair_from_seed(black_box(&[31; 32])).expect("a key pair");
    black_box($secret::try_from_slice(secret.expose_secret().as_bytes())).expect("an expanded key");
  })+};
}

macro_rules! hpke {
  ($suite:ident, $private:ident => $public:expr) => {{
    let random = |out: &mut [u8]| fill(out).map_err(|()| HpkeError::RandomGenerationFailed);
    let $private = $suite::derive_keypair(black_box(&[32; 32]));
    let (encapsulation, sender) = HpkeSender::<$suite>::setup(&$public, b"frame review", random).expect("a sender");
    let receiver = HpkeReceiver::<$suite>::setup(&encapsulation, &$private, b"frame review").expect("a receiver");
    black_box((sender, receiver));
  }};
}

/// Out of line, because `run` holds the scrub of BLAKE2s. On IBM Z, HMAC-SHA-256 has a scrub of the same size,
/// and RSA encryption also hashes, without a scrub.
#[inline(never)]
fn rsa() {
  let policy = RsaPublicKeyPolicy::modulus_2048_to_8192();
  let key = RsaPrivateKey::try_generate_with(black_box(2048), &policy, fill).expect("an RSA key");
  black_box(RsaPrivateKey::from_pkcs1_der(&key.to_pkcs1_der())).expect("a PKCS #1 key");
  black_box(RsaPrivateKey::from_pkcs8_der(&key.to_pkcs8_der())).expect("a PKCS #8 key");
  let message = black_box(&b"frame review"[..]);
  let public = key.public_key();
  let mut out = vec![0; key.signature_len()];
  let mut opened = vec![0; key.signature_len()];
  let mut one = vec![0; key.signature_len()];
  *one.last_mut().expect("a modulus") = 1;
  let blinding = || RsaBlindingPair::new(black_box(&one), black_box(&one));
  let random = |out: &mut [u8]| fill(out).map_err(|()| RsaEncryptionError::EntropyUnavailable);
  let mut scratch = key.private_scratch();
  let mut workspace = key.signing_workspace();
  let profile = RsaSignatureProfile::Pss {
    profile: RsaPssProfile::Sha384,
    salt_len: 48,
  };

  black_box(RsaPrivateKey::from_components(RsaPrivateKeyParts {
    modulus: black_box(&out),
    public_exponent: 65_537,
    private_exponent: &out,
    prime_p: &out,
    prime_q: &out,
    exponent_p: &out,
    exponent_q: &out,
    coefficient: &out,
  }))
  .expect_err("no RSA key");
  key
    .sign_pss_with_random_fill(RsaPssProfile::Sha256, message, &mut out, fill)
    .expect("a PSS signature");
  key
    .sign_pss_with_salt_and_blinding_factor(RsaPssProfile::Sha256, message, &[33; 32], blinding(), &mut out)
    .expect("a PSS signature");
  key
    .sign_pss_with_salt_and_blinding_factor_and_scratch(
      RsaPssProfile::Sha256,
      message,
      &[33; 32],
      blinding(),
      &mut out,
      &mut scratch,
    )
    .expect("a PSS signature");
  key
    .sign_pkcs1v15_with_blinding_factor(RsaPkcs1v15Profile::Sha256, message, blinding(), &mut out)
    .expect("a PKCS #1 v1.5 signature");
  key
    .sign_pkcs1v15_with_blinding_factor_and_scratch(
      RsaPkcs1v15Profile::Sha256,
      message,
      blinding(),
      &mut out,
      &mut scratch,
    )
    .expect("a PKCS #1 v1.5 signature");
  public
    .encrypt_pkcs1v15_with_random_fill(message, &mut out, random)
    .expect("a PKCS #1 v1.5 ciphertext");
  black_box(key.decrypt_pkcs1v15_with_blinding_factor(&out, blinding(), &mut opened))
    .expect("a PKCS #1 v1.5 plaintext");
  black_box(key.decrypt_pkcs1v15_with_blinding_factor_and_scratch(&out, blinding(), &mut opened, &mut scratch))
    .expect("a PKCS #1 v1.5 plaintext");
  #[cfg(not(target_os = "none"))]
  black_box(key.decrypt_pkcs1v15(&out, &mut opened)).expect("a PKCS #1 v1.5 plaintext");
  public
    .encrypt_oaep_with_random_fill(RsaOaepProfile::Sha256, b"", message, &mut out, random)
    .expect("an OAEP ciphertext");
  black_box(key.decrypt_oaep_with_blinding_factor(RsaOaepProfile::Sha256, b"", &out, blinding(), &mut opened))
    .expect("an OAEP plaintext");
  black_box(key.decrypt_oaep_with_blinding_factor_and_scratch(
    RsaOaepProfile::Sha256,
    b"",
    &out,
    blinding(),
    &mut opened,
    &mut scratch,
  ))
  .expect("an OAEP plaintext");
  #[cfg(not(target_os = "none"))]
  black_box(key.decrypt_oaep(RsaOaepProfile::Sha256, b"", &out, &mut opened)).expect("an OAEP plaintext");

  // One form of each call, because the compiler joins two forms with a function pointer, which the review cannot
  // follow. The form with the randomness of the operating system is the usual one.
  #[cfg(not(target_os = "none"))]
  {
    key
      .sign_signature_with_scratch(profile, message, &mut out, &mut scratch)
      .expect("a signature");
    key
      .sign_signature_with_workspace(profile, message, &mut out, &mut workspace)
      .expect("a workspace signature");
  }
  #[cfg(target_os = "none")]
  {
    key
      .sign_signature_with_random_fill_and_scratch(profile, message, &mut out, &mut scratch, fill)
      .expect("a signature");
    key
      .sign_signature_with_random_fill_and_workspace(profile, message, &mut out, &mut workspace, fill, fill)
      .expect("a workspace signature");
  }
}

pub(crate) fn run() {
  aead!(ChaCha20Poly1305, ChaCha20Poly1305Key);
  aead!(XChaCha20Poly1305, XChaCha20Poly1305Key);
  aead!(Aegis256, Aegis256Key);
  aead!(AsconAead128, AsconAead128Key);
  segments!(ChaCha20Poly1305, ChaCha20Poly1305Key);
  segments!(Aes128Gcm, Aes128GcmKey);
  segments!(Aes256Gcm, Aes256GcmKey);
  {
    let cipher = XChaCha20Poly1305::new(&XChaCha20Poly1305Key::from_bytes(black_box([19; 32])));
    let nonce = Nonce192::from_bytes(black_box([20; 24]));
    let (mut sealed, mut opened) = ([0; 1029], [0; 1029]);
    let tag = cipher
      .encrypt_into(&nonce, b"", black_box(&[37; 1029]), &mut sealed)
      .expect("AEAD seal");
    black_box(cipher.decrypt_into(&nonce, b"", &sealed, &tag, &mut opened)).expect("AEAD open");
  }
  let header = ChaCha20HeaderProtection::new(&ChaCha20HeaderProtectionKey::from_bytes(black_box([24; 32])));
  black_box(header.mask(black_box(&[25; 16])));
  let mut rng = ChaCha20Rng::try_generate_with(fill).expect("a generator");
  rng.fill_bytes(&mut black_box([0; 1029]));
  black_box(rng.child(b"12345678", black_box(3)));
  black_box(ChaCha20Rng::from_seed(black_box([26; 32])));

  mac!(HmacSha3_224);
  mac!(HmacSha3_256);
  mac!(HmacSha3_384);
  mac!(HmacSha3_512);
  kmac!(Kmac128);
  kmac!(Kmac256);
  blake2!(Blake2b256, Blake2bKey, Blake2bParams, build_256);
  blake2!(Blake2b512, Blake2bKey, Blake2bParams, build_512);
  blake2!(Blake2s128, Blake2sKey, Blake2sParams, build_128);
  blake2!(Blake2s256, Blake2sKey, Blake2sParams, build_256);
  black_box(
    Blake2bParams::new()
      .key(Blake2bKey::new(black_box(&[22; 32])).expect("a key length"))
      .build(48),
  )
  .expect("a digest length");
  for len in black_box([29, 1029, 16_029]) {
    let message = vec![37u8; len];
    let key = || Poly1305OneTimeKey::from_bytes(black_box([27; 32]));
    let tag = Poly1305::authenticate_once(key(), &message);
    let mut mac = Poly1305::new(key());
    mac.update(&message);
    black_box(mac.verify(&tag)).expect("a valid tag");
  }

  let password = black_box(&b"password"[..]);
  let salt = black_box(&b"frame review salt"[..]);
  let mut out = [0; 100];
  Scrypt::derive(
    &ScryptParams::new(4, 8, 1).expect("scrypt parameters"),
    password,
    salt,
    &mut out,
  )
  .expect("scrypt");
  let params = Argon2Params::new(32, 1, 1).expect("Argon2 parameters");
  Argon2d::derive(&params, password, salt, &mut out).expect("Argon2d");
  Argon2i::derive(&params, password, salt, &mut out).expect("Argon2i");
  Argon2id::derive(&params, password, salt, &mut out).expect("Argon2id");
  black_box(out);
  password_record!(
    ScryptPassword,
    ScryptParams::new(4, 2, 1).expect("scrypt parameters"),
    ScryptBlock
  );
  password_record!(Argon2idPassword, params, Argon2Block);

  let secret = X25519SecretKey::from_bytes(black_box([28; 32]));
  black_box(secret.diffie_hellman(&secret.public_key())).expect("a shared secret");
  let secret = Ed25519SecretKey::from_bytes(black_box([29; 32]));
  let mut der = [0; Ed25519SecretKey::PKCS8_DER_LENGTH];
  secret.to_pkcs8_der_into(&mut der);
  black_box(Ed25519SecretKey::from_pkcs8_der(&der)).expect("a PKCS #8 key");
  black_box((secret.public_key(), secret.sign(password)));
  black_box(Ed25519Keypair::from_secret_key(secret).sign(password));
  ecdsa!(EcdsaP256SecretKey, EcdsaP256Keypair);
  black_box(EcdsaP256Keypair::from_pkcs8_der_in(black_box(&[0; 9]), Global)).expect_err("another format");
  ecdsa!(EcdsaP384SecretKey, EcdsaP384Keypair);
  ecdh!(P256EphemeralSecret);
  ecdh!(P384EphemeralSecret);
  rsa();
  ml_kem! {
    MlKem512, MlKem512Seed, MlKem512PreparedDecapsulationKey;
    MlKem768, MlKem768Seed, MlKem768PreparedDecapsulationKey;
    MlKem1024, MlKem1024Seed, MlKem1024PreparedDecapsulationKey;
  }
  ml_dsa! {
    MlDsa44, MlDsa44Seed, MlDsa44SecretKey;
    MlDsa65, MlDsa65Seed, MlDsa65SecretKey;
    MlDsa87, MlDsa87Seed, MlDsa87SecretKey;
  }
  hpke!(HpkeX25519HkdfSha256Aes128Gcm, key => key.public_key());
  hpke!(HpkeXWingHkdfSha256ChaCha20Poly1305, key => key.encapsulation_key().prepare());
  slh_dsa! {
    SlhDsaSha2_128f, SlhDsaSha2_128fSecretKey;
    SlhDsaSha2_192f, SlhDsaSha2_192fSecretKey;
    SlhDsaSha2_256f, SlhDsaSha2_256fSecretKey;
    SlhDsaShake128f, SlhDsaShake128fSecretKey;
    SlhDsaShake192f, SlhDsaShake192fSecretKey;
    SlhDsaShake256f, SlhDsaShake256fSecretKey;
  }
}
