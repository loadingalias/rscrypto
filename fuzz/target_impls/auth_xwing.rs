use rscrypto::{
  Kem as _, XWing, XWingCiphertext, XWingDecapsulationKey, XWingEncapsulationKey, XWingError,
  XWingPreparedEncapsulationKey, XWingSharedSecret,
};
use rscrypto_fuzz::{FuzzInput, some_or_return};
use x_wing::{Decapsulator as _, KeyExport as _, TryDecapsulate as _};

/// RustCrypto `x-wing` judges the public key or the ciphertext after one change, and each shared secret.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [part, kind, random_fails] = some_or_return!(input.bytes());
  let mutation = some_or_return!(input.bit_mutation());
  let seed: [u8; 32] = some_or_return!(input.bytes());
  let random: [u8; 64] = some_or_return!(input.bytes());
  let noise = input.rest();
  assert_eq!(XWingDecapsulationKey::try_from_slice(noise).is_ok(), noise.len() == 32);

  let key = XWingDecapsulationKey::from_bytes(seed);
  let prepared = key.prepare();
  // This key of the oracle rejects a point of small order, as rscrypto does.
  let oracle_key = x_wing::DecapsulationKeyRejectNonContrib::from(seed);
  let mut public = oracle_key.encapsulation_key().to_bytes().to_vec();
  assert_eq!(key.encapsulation_key().as_bytes()[..], public);
  assert_eq!(prepared.encapsulation_key().as_bytes()[..], public);

  if part % 2 == 0 {
    mutation.change_any(kind, noise, &mut public);
  }
  let ours = XWingEncapsulationKey::try_from_slice(&public);
  let ours_prepared = XWingPreparedEncapsulationKey::try_from_slice(&public);
  let oracle = x_wing::EncapsulationKey::try_from(&public[..]);
  let error = oracle.is_err().then_some(XWingError::InvalidEncapsulationKey);
  assert_eq!(ours.as_ref().err(), error.as_ref(), "import of the public key");
  assert_eq!(
    ours_prepared.as_ref().err(),
    error.as_ref(),
    "import of a prepared public key"
  );
  let (Ok(ours), Ok(ours_prepared), Ok(oracle)) = (ours, ours_prepared, oracle) else {
    return;
  };
  assert_eq!(ours_prepared.encapsulation_key(), ours);
  let random_fails = random_fails % 4 == 3;
  let fill = |out: &mut [u8]| {
    out.copy_from_slice(&random);
    if random_fails {
      Err(XWingError::RandomGenerationFailed)
    } else {
      Ok(())
    }
  };
  let (ciphertext, secret) = oracle.encapsulate_deterministic(&random.into());
  let mut ciphertext = ciphertext.to_vec();
  let expected = match has_large_order(&public) {
    _ if random_fails => Err(XWingError::RandomGenerationFailed),
    true => Ok((ciphertext.clone(), secret.to_vec())),
    false => Err(XWingError::InvalidEncapsulationKey),
  };
  let bytes = |secret: XWingSharedSecret| secret.as_bytes().to_vec();
  let parts = |(ciphertext, secret): (XWingCiphertext, _)| (ciphertext.to_bytes().to_vec(), bytes(secret));
  assert_eq!(XWing::encapsulate(&ours, fill).map(parts), expected, "encapsulation");
  for prepared in [ours.prepare(), ours_prepared] {
    assert_eq!(
      prepared.encapsulate(fill).map(parts),
      expected,
      "encapsulation with a prepared key"
    );
  }

  if part % 2 == 1 {
    mutation.change_any(kind, noise, &mut ciphertext);
  }
  let ours = XWingCiphertext::try_from_slice(&ciphertext);
  assert_eq!(ours.is_ok(), ciphertext.len() == XWing::CIPHERTEXT_SIZE);
  let Ok(ours) = ours else { return };
  let ciphertext = (&ciphertext[..]).try_into().expect("the length is valid");
  let expected = oracle_key.try_decapsulate(&ciphertext).map(|secret| secret.to_vec());
  let expected = expected.map_err(|_| XWingError::InvalidCiphertext);
  assert_eq!(XWing::decapsulate(&key, &ours).map(bytes), expected, "decapsulation");
  assert_eq!(
    prepared.decapsulate(&ours).map(bytes),
    expected,
    "decapsulation with a prepared key"
  );
}

include!("common/x25519.rs");
