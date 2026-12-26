extern crate alloc;

use alloc::alloc::Global;

use ed25519_dalek::{
  Signer as _, SigningKey,
  pkcs8::{ALGORITHM_OID, DecodePrivateKey as _, KeypairBytes},
};
use rscrypto::{Ed25519Keypair, Ed25519SecretKey};
use rscrypto_fuzz::{Der, FuzzInput, some_or_return};

/// The oracle computes the public key and the signature, and judges each encoding of a private key.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [form, part, kind, encoding] = some_or_return!(input.bytes());
  let mut der = Der::new(some_or_return!(input.bytes()));
  let mutation = some_or_return!(input.bit_mutation());
  let seed: [u8; 32] = some_or_return!(input.bytes());
  let (message, noise) = some_or_return!(input.split_rest());

  let oracle = SigningKey::from_bytes(&seed);
  let expected = (oracle.verifying_key().to_bytes(), oracle.sign(message).to_bytes());
  let secret = Ed25519SecretKey::from_bytes(seed);
  assert_eq!(
    (secret.public_key().to_bytes(), secret.sign(message).to_bytes()),
    expected
  );
  let entropy = if form & 1 == 0 { Ok(()) } else { Err(()) };
  let generated = Ed25519Keypair::try_generate_with(|out| {
    out.copy_from_slice(&seed);
    entropy
  });
  let results = generated.map(|pair| (pair.public_key().to_bytes(), pair.sign(message).to_bytes()));
  assert_eq!(results, entropy.map(|()| expected));
  let mut export = [0; Ed25519SecretKey::PKCS8_DER_LENGTH];
  secret.to_pkcs8_der_into(&mut export);
  assert_eq!(judge(&export), Some(seed), "the oracle imports each export");

  let mut parts = [seed.to_vec(), ALGORITHM_OID.as_bytes().to_vec(), expected.0.to_vec()];
  mutation.change_any(kind, noise, &mut parts[usize::from(part % 3)]);
  let [seed, algorithm, public] = &parts;
  let public = (form & 2 != 0).then_some(&public[..]);
  let mut encoded = pkcs8(&mut der, algorithm, seed, public);
  mutation.change_any(encoding, noise, &mut encoded);
  for der in [&encoded[..], noise] {
    let oracle = judge(der);
    let ours = Ed25519SecretKey::from_pkcs8_der(der).ok().map(|key| *key.as_bytes());
    assert_eq!(ours, oracle, "PKCS #8 {der:02x?}");
    let boxed = Ed25519Keypair::from_pkcs8_der_in(der, Global).ok();
    assert_eq!(
      boxed.map(|pair| *pair.secret_key().as_bytes()),
      oracle,
      "PKCS #8 in one allocation"
    );
  }
}

/// RFC 8410 PKCS #8. The private key is an OCTET STRING in an OCTET STRING.
fn pkcs8(der: &mut Der, algorithm: &[u8], seed: &[u8], public: Option<&[u8]>) -> Vec<u8> {
  let algorithm = der.algorithm(algorithm, &[]);
  let seed = der.element(0x04, &[seed]);
  der.pkcs8(&algorithm, &seed, public)
}

/// The seed that the oracle reads, if `der` is one of the encodings that rscrypto documents.
fn judge(der: &[u8]) -> Option<[u8; 32]> {
  let seed = KeypairBytes::from_pkcs8_der(der).ok()?.secret_key;
  let public = SigningKey::from_bytes(&seed).verifying_key().to_bytes();
  let forms = [None, Some(&public[..])];
  let is_documented = forms
    .map(|public| pkcs8(&mut Der::valid(), ALGORITHM_OID.as_bytes(), &seed, public))
    .contains(&der.to_vec());
  is_documented.then_some(seed)
}
