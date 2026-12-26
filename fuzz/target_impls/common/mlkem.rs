extern crate alloc;

use alloc::alloc::Global;
use core::ops::Range;

use ml_kem::kem::Decapsulate as _;
use rscrypto::{Kem as _, MlKemError};
use rscrypto_fuzz::{FuzzInput, some_or_return};
use sha3::{Digest as _, Sha3_256};

type OracleEncapsulationKey = ml_kem::EncapsulationKey<Params>;
type OracleDecapsulationKey = ml_kem::DecapsulationKey<Params>;

const OID: [u8; 9] = [0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x04, ARC];

/// A decapsulation key is `dk_pke || ek || H(ek) || z` (FIPS 203 algorithm 16).
const HASH: Range<usize> = DecapsulationKey::LENGTH - 64..DecapsulationKey::LENGTH - 32;
const EMBEDDED: Range<usize> = HASH.start - EncapsulationKey::LENGTH..HASH.start;

/// The oracle judges each key and each result: the genuine ones, a change of one bit, and bytes of the input.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let seed: [u8; Profile::KEY_GENERATION_RANDOM_SIZE] = some_or_return!(input.bytes());
  let message: [u8; Profile::ENCAPSULATION_RANDOM_SIZE] = some_or_return!(input.bytes());
  let mutation = some_or_return!(input.bit_mutation());
  let rest = input.rest();
  let changed = |bytes: &[u8]| {
    let mut bytes = bytes.to_vec();
    mutation.apply(&mut bytes);
    bytes
  };

  let oracle = OracleDecapsulationKey::from_seed(seed.into());
  let (ek, dk) = Profile::generate_keypair(fill(&seed)).expect("the randomness has the right length");
  assert_eq!(dk.as_bytes()[..], oracle_expanded(&oracle), "key generation");
  assert_eq!(
    ek.as_bytes()[..],
    dk.as_bytes()[EMBEDDED],
    "public part of the generated key"
  );

  let ciphertext = encapsulate(ek.as_bytes(), &message).expect("a generated key is valid");
  encapsulate(&changed(ek.as_bytes()), &message);
  encapsulate(rest, &message);

  let ciphertexts = [ciphertext.clone(), changed(&ciphertext), overwritten(&ciphertext, rest)];
  let (generated_ek, generated) =
    Profile::generate_prepared_keypair_in(fill(&seed), Global).expect("the randomness has the right length");
  assert_eq!(generated_ek, ek, "generation of a prepared key");
  assert_eq!(generated.as_bytes(), dk.as_bytes(), "generation of a prepared key");
  for ciphertext in &ciphertexts {
    let ciphertext = Ciphertext::try_from_slice(ciphertext).expect("the length did not change");
    assert_secret(
      &generated.decapsulate(&ciphertext),
      &oracle.decapsulate(&(*ciphertext.as_bytes()).into()),
    );
  }

  let (changed_dk, overwritten_dk) = (changed(dk.as_bytes()), overwritten(dk.as_bytes(), rest));
  for key in [
    with_hash(&changed_dk),
    with_hash(&overwritten_dk),
    changed_dk,
    dk.as_bytes().to_vec(),
    rest.to_vec(),
  ] {
    decapsulate(&key, &ciphertexts);
    import_private(&write_private_key(
      &mut Der::valid(),
      &OID,
      1,
      &[Vec::new(), key, Vec::new()],
    ));
  }

  let [form, part, element, fault, ..] = message;
  let write_public = |der: &mut Der| {
    let algorithm = der.algorithm(&OID, &[]);
    der.spki(&algorithm, ek.as_bytes())
  };
  let spki = write_public(&mut Der::valid());
  assert_eq!(ek.to_spki_der()[..], spki, "SPKI export");
  assert!(import_public(&spki), "a generated public key is valid");
  import_public(&write_public(&mut Der::new([element, fault])));
  import_public(&changed(&spki));
  import_public(rest);

  let mut parts = [seed.to_vec(), dk.as_bytes().to_vec(), ek.as_bytes().to_vec()];
  let mut exported = ([0; Seed::PKCS8_DER_LENGTH], [0; DecapsulationKey::PKCS8_DER_LENGTH]);
  Seed::from_bytes(seed).to_pkcs8_der_into(&mut exported.0);
  dk.to_pkcs8_der_into(&mut exported.1);
  for (form, exported) in (0..).zip([&exported.0[..], &exported.1]) {
    let der = write_private_key(&mut Der::valid(), &OID, form, &parts);
    assert_eq!(exported, der, "PKCS #8 export");
    assert!(import_private(&der), "a generated private key is valid");
    import_private(&changed(&der));
  }
  if let Some(part) = parts.get_mut(usize::from(part % 4)) {
    mutation.apply(part);
  }
  import_private(&write_private_key(&mut Der::new([element, fault]), &OID, form, &parts));
  import_private(rest);
  assert_eq!(
    Ciphertext::try_from_slice(rest).is_ok(),
    rest.len() == Ciphertext::LENGTH
  );
}

fn fill(random: &[u8]) -> impl FnMut(&mut [u8]) -> Result<(), MlKemError> {
  |out| {
    out.copy_from_slice(random);
    Ok(())
  }
}

/// `genuine` with its first bytes from the input.
fn overwritten(genuine: &[u8], input: &[u8]) -> Vec<u8> {
  let mut bytes = genuine.to_vec();
  bytes.iter_mut().zip(input).for_each(|(byte, input)| *byte = *input);
  bytes
}

/// The decapsulation key `dk` with the hash of its embedded encapsulation key.
fn with_hash(dk: &[u8]) -> Vec<u8> {
  let mut dk = dk.to_vec();
  let hash = Sha3_256::digest(&dk[EMBEDDED]);
  dk[HASH].copy_from_slice(&hash);
  dk
}

#[expect(deprecated, reason = "the oracle writes the expanded form only through this trait")]
fn oracle_expanded(key: &OracleDecapsulationKey) -> Vec<u8> {
  ml_kem::ExpandedKeyEncoding::to_expanded_bytes(key).to_vec()
}

#[expect(deprecated, reason = "the oracle reads the expanded form only through this trait")]
fn oracle_from_expanded(key: &[u8]) -> Option<OracleDecapsulationKey> {
  ml_kem::ExpandedKeyEncoding::from_expanded_bytes(key.try_into().ok()?).ok()
}

fn assert_secret(ours: &SharedSecret, oracle: &[u8]) {
  assert_eq!(ours.expose_secret().as_bytes()[..], *oracle, "shared secret");
}

/// Import a raw public key and encapsulate to it. Returns the ciphertext for a key that the oracle accepts.
fn encapsulate(key: &[u8], message: &[u8; Profile::ENCAPSULATION_RANDOM_SIZE]) -> Option<Vec<u8>> {
  let oracle = key
    .try_into()
    .ok()
    .and_then(|key| OracleEncapsulationKey::new(key).ok());
  let compact = EncapsulationKey::try_from_slice(key);
  let prepared = PreparedEncapsulationKey::try_from_slice(key);
  let Some(oracle) = oracle else {
    assert_eq!(compact.err(), Some(MlKemError::InvalidEncapsulationKey));
    assert_eq!(prepared.err(), Some(MlKemError::InvalidEncapsulationKey));
    return None;
  };
  let compact = compact.expect("the oracle accepts this public key");
  let prepared = prepared.expect("the oracle accepts this public key");

  let (ciphertext, secret) = oracle.encapsulate_deterministic(&(*message).into());
  for result in [
    Profile::encapsulate(&compact, fill(message)),
    prepared.encapsulate(fill(message)),
    compact.prepare().encapsulate(fill(message)),
  ] {
    let (ours, our_secret) = result.expect("the randomness has the right length");
    assert_eq!(ours.as_bytes()[..], ciphertext[..], "ciphertext");
    assert_secret(&our_secret, &secret);
  }
  Some(ciphertext.to_vec())
}

/// The length and the hash of a decapsulation key (FIPS 203 section 7.3).
fn has_valid_hash(key: &[u8]) -> bool {
  key.len() == DecapsulationKey::LENGTH && Sha3_256::digest(&key[EMBEDDED])[..] == key[HASH]
}

/// Import a raw private key, and decapsulate with it.
fn decapsulate(key: &[u8], ciphertexts: &[Vec<u8>]) {
  let compact = DecapsulationKey::try_from_slice(key);
  let boxed = DecapsulationKey::try_from_slice_in(key, Global);
  let prepared = PreparedDecapsulationKey::try_from_slice(key);
  if !has_valid_hash(key) {
    assert_eq!(compact.err(), Some(MlKemError::InvalidDecapsulationKey));
    assert_eq!(boxed.err(), Some(MlKemError::InvalidDecapsulationKey));
    assert_eq!(prepared.err(), Some(MlKemError::InvalidDecapsulationKey));
    return;
  }
  let compact = compact.expect("the length and the hash are right");
  let boxed = boxed.expect("the length and the hash are right");
  let prepared = prepared.expect("the length and the hash are right");

  // The oracle also checks the modulus of the embedded key.
  let oracle = oracle_from_expanded(key);
  for ciphertext in ciphertexts {
    let ciphertext = Ciphertext::try_from_slice(ciphertext).expect("the ciphertext has the right length");
    let secrets = [
      Profile::decapsulate(&compact, &ciphertext).expect("a decapsulation cannot fail"),
      Profile::decapsulate(&boxed, &ciphertext).expect("a decapsulation cannot fail"),
      prepared.decapsulate(&ciphertext),
      compact.prepare().decapsulate(&ciphertext),
      boxed.prepare_in(Global).decapsulate(&ciphertext),
    ];
    let expected = match &oracle {
      Some(oracle) => oracle.decapsulate(&(*ciphertext.as_bytes()).into()).to_vec(),
      // The oracle refused the embedded key, so the forms can only agree with each other.
      None => secrets[0].expose_secret().as_bytes().to_vec(),
    };
    for secret in &secrets {
      assert_secret(secret, &expected);
    }
  }
}

fn import_public(der: &[u8]) -> bool {
  let ours = EncapsulationKey::from_spki_der(der).ok();
  let oracle = read_public_key(&OID, der).filter(|key| {
    let key = (*key).try_into().ok();
    key.is_some_and(|key| OracleEncapsulationKey::new(key).is_ok())
  });
  assert_eq!(ours.as_ref().map(|key| &key.as_bytes()[..]), oracle, "SPKI import");
  ours.is_some()
}

/// The expanded key of a PKCS #8 private key. The oracle expands a seed. An expanded key also decapsulates what its
/// embedded key encapsulates.
fn judge(key: &[u8]) -> Option<Vec<u8>> {
  let (seed, expanded) = read_choice(key)?;
  if let Some(seed) = seed {
    let seed = <[u8; Profile::KEY_GENERATION_RANDOM_SIZE]>::try_from(seed).ok()?;
    let key = oracle_expanded(&OracleDecapsulationKey::from_seed(seed.into()));
    return expanded.is_none_or(|expanded| expanded == key).then_some(key);
  }
  let key = expanded.filter(|key| has_valid_hash(key))?;
  let oracle = oracle_from_expanded(key)?;
  let coins = <[u8; 32]>::try_from(&key[HASH]).expect("a hash has 32 bytes");
  let (ciphertext, secret) = oracle.encapsulation_key().encapsulate_deterministic(&coins.into());
  (oracle.decapsulate(&ciphertext) == secret).then(|| key.to_vec())
}

fn import_private(der: &[u8]) -> bool {
  let is_own = |key: &[u8], public: &[u8]| judge(key).is_some_and(|key| key[EMBEDDED] == *public);
  let choice = read_private_key(&OID, der, is_own).and_then(|key| Some((judge(key)?, read_choice(key)?.0)));
  let expected = choice.as_ref().map(|(key, _)| &key[..]);
  let key = DecapsulationKey::from_pkcs8_der(der).ok();
  assert_eq!(key.as_ref().map(|key| &key.as_bytes()[..]), expected, "PKCS #8 import");
  let boxed = DecapsulationKey::from_pkcs8_der_in(der, Global).ok();
  assert_eq!(
    boxed.as_ref().map(|key| &key.as_bytes()[..]),
    expected,
    "PKCS #8 import in one allocation"
  );
  let seed = Seed::from_pkcs8_der(der).ok().map(|seed| seed.expose_secret());
  let expected = choice.as_ref().and_then(|(_, seed)| *seed);
  assert_eq!(seed.as_ref().map(|seed| &seed.as_bytes()[..]), expected, "seed import");
  key.is_some()
}

include!("ml_private_key.rs");
