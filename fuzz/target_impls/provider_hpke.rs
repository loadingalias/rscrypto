use hpke::{Deserializable as _, Kem as _, OpModeR, OpModeS, Serializable as _, aead::AesGcm128, kdf::HkdfSha256};
use rscrypto_fuzz::{FuzzInput, some_or_return};
use rscrypto_rustls::hpke::X25519HkdfSha256Aes128Gcm;
use rustls::{
  Error,
  crypto::hpke::{EncapsulatedSecret, Hpke as _, HpkePrivateKey, HpkePublicKey},
};

type Kem = hpke::kem::X25519HkdfSha256;
type PublicKey = <Kem as hpke::Kem>::PublicKey;
type PrivateKey = <Kem as hpke::Kem>::PrivateKey;
type Encapsulation = <Kem as hpke::Kem>::EncappedKey;

/// The oracle judges each setup and each message, with a change of one key, of the encapsulation, or of the messages.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [part, kind, random_fails] = some_or_return!(input.bytes());
  let mutation = some_or_return!(input.bit_mutation());
  let scalar: [u8; 32] = some_or_return!(input.bytes());
  let random: [u8; 64] = some_or_return!(input.bytes());
  let steps: [u8; 4] = some_or_return!(input.bytes());
  let (info, noise) = some_or_return!(input.split_rest());
  let (aad, text) = noise.split_at(noise.len() / 2);

  static OURS: X25519HkdfSha256Aes128Gcm = X25519HkdfSha256Aes128Gcm::new(&Draws);
  DRAWS.set(scalar.to_vec());
  let (HpkePublicKey(mut public), private) = OURS.generate_key_pair().expect("the source has a key");
  let mut private = private.secret_bytes().to_vec();
  let oracle_key = PrivateKey::from_bytes(&scalar).expect("each scalar is valid");
  assert_eq!(
    (&public[..], &private[..]),
    (&Kem::sk_to_pk(&oracle_key).to_bytes()[..], &scalar[..])
  );

  if part % 4 == 0 {
    mutation.change_any(kind, noise, &mut public);
  }
  let oracle = PublicKey::from_bytes(&public).ok();
  let random_fails = random_fails % 4 == 3 && oracle.is_some();
  let oracle = oracle.filter(|_| has_large_order(&public) && !random_fails);
  let oracle = oracle.map(|key| {
    let mut random = Random(random);
    let setup = hpke::setup_sender_with_rng::<AesGcm128, HkdfSha256, Kem>(&OpModeS::Base, &key, info, &mut random);
    setup.expect("the public key is valid")
  });
  let error = if random_fails {
    Error::FailedToGetRandomBytes
  } else {
    Error::EncryptError
  };
  let error = oracle.is_none().then_some(error);
  let draws = if random_fails { &[] } else { &random[..32] };
  let public = HpkePublicKey(public);
  DRAWS.set(draws.to_vec());
  let once = OURS.seal(info, aad, text, &public);
  DRAWS.set(draws.to_vec());
  let sealer = OURS.setup_sealer(info, &public);
  assert_eq!([once.as_ref().err(), sealer.as_ref().err()], [error.as_ref(); 2]);
  let (Some((encapsulation, mut oracle)), Ok(once), Ok((own, mut sealer))) = (oracle, once, sealer) else {
    return;
  };
  let mut encapsulation = encapsulation.to_bytes().to_vec();
  assert_eq!([&once.0.0, &own.0], [&encapsulation; 2]);
  let messages = [(); 5].map(|()| {
    let sealed = oracle.seal(text, aad).expect("the oracle seals each message");
    assert_eq!(sealer.seal(aad, text).as_ref(), Ok(&sealed));
    sealed
  });
  assert_eq!(once.1, messages[0], "single-shot seal");

  match part % 4 {
    1 => mutation.change_any(kind, noise, &mut encapsulation),
    2 => mutation.change_any(kind, noise, &mut private),
    _ => {}
  }
  let keys = PrivateKey::from_bytes(&private)
    .ok()
    .zip(Encapsulation::from_bytes(&encapsulation).ok());
  let oracle = keys
    .filter(|_| has_large_order(&encapsulation))
    .map(|(key, encapsulation)| {
      let setup = hpke::setup_receiver::<AesGcm128, HkdfSha256, Kem>(&OpModeR::Base, &key, &encapsulation, info);
      setup.expect("the encapsulation is valid")
    });
  let (private, encapsulation) = (HpkePrivateKey::from(private), EncapsulatedSecret(encapsulation));
  let opener = OURS.setup_opener(&encapsulation, info, &private);
  let error = oracle.is_none().then_some(Error::DecryptError);
  assert_eq!(opener.as_ref().err(), error.as_ref());
  let (Some(mut oracle), Ok(mut opener)) = (oracle, opener) else {
    assert_eq!(
      OURS.open(&encapsulation, info, aad, &messages[0], &private).err(),
      error
    );
    return;
  };
  let mut sequence = 0_usize;
  for step in steps {
    // The message with the expected number or its successor, with a change.
    let mut message = messages[sequence.strict_add(usize::from(step % 4 == 3))].clone();
    mutation.change_any(step / 4, noise, &mut message);
    let expected = oracle.open(&message, aad).map_err(|_| Error::DecryptError);
    if sequence == 0 {
      assert_eq!(
        OURS.open(&encapsulation, info, aad, &message, &private),
        expected,
        "single-shot open"
      );
    }
    assert_eq!(opener.open(aad, &message), expected);
    sequence = sequence.strict_add(usize::from(expected.is_ok()));
  }
}

include!("common/hpke.rs");
include!("common/random.rs");
