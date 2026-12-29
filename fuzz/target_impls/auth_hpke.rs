extern crate alloc;

use alloc::alloc::Global;

use hpke::{Deserializable as _, Kem as _, OpModeR, OpModeS, Serializable as _};
use rscrypto::{
  Aead as _, HpkeError, HpkeReceiver, HpkeSender, HpkeSuite, HpkeX25519HkdfSha256Aes128Gcm,
  HpkeXWingHkdfSha256ChaCha20Poly1305, X25519PublicKey, XWingCiphertext, XWingEncapsulationKey,
};
use rscrypto_fuzz::{FuzzInput, some_or_return};

/// The oracle judges each setup, each message in the order of the input, and each export.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  match some_or_return!(input.byte()) % 2 {
    0 => exchange::<HpkeX25519HkdfSha256Aes128Gcm>(input),
    _ => exchange::<HpkeXWingHkdfSha256ChaCha20Poly1305>(input),
  }
}

/// A suite with its parts in the oracle. The X25519 part is the end of each public key and each encapsulation.
trait Suite: HpkeSuite {
  type Kem: hpke::Kem;
  type Cipher: hpke::aead::Aead;

  fn own_public_key(key: &Self::PrivateKey) -> Vec<u8>;
  fn public_key(bytes: &[u8]) -> Option<Self::PublicKey>;
  fn encapsulation(bytes: &[u8]) -> Option<Self::Encapsulation>;
  fn encapsulation_bytes(encapsulation: &Self::Encapsulation) -> Vec<u8>;
}

impl Suite for HpkeX25519HkdfSha256Aes128Gcm {
  type Kem = hpke::kem::X25519HkdfSha256;
  type Cipher = hpke::aead::AesGcm128;

  fn own_public_key(key: &Self::PrivateKey) -> Vec<u8> {
    key.public_key().to_bytes().to_vec()
  }

  fn public_key(bytes: &[u8]) -> Option<X25519PublicKey> {
    bytes.try_into().ok().map(X25519PublicKey::from_bytes)
  }

  fn encapsulation(bytes: &[u8]) -> Option<X25519PublicKey> {
    Self::public_key(bytes)
  }

  fn encapsulation_bytes(encapsulation: &X25519PublicKey) -> Vec<u8> {
    encapsulation.to_bytes().to_vec()
  }
}

impl Suite for HpkeXWingHkdfSha256ChaCha20Poly1305 {
  type Kem = hpke::kem::XWing;
  type Cipher = hpke::aead::ChaCha20Poly1305;

  fn own_public_key(key: &Self::PrivateKey) -> Vec<u8> {
    key.encapsulation_key().to_bytes().to_vec()
  }

  fn public_key(bytes: &[u8]) -> Option<Self::PublicKey> {
    XWingEncapsulationKey::try_from_slice(bytes)
      .ok()
      .map(|key| key.prepare())
  }

  fn encapsulation(bytes: &[u8]) -> Option<XWingCiphertext> {
    XWingCiphertext::try_from_slice(bytes).ok()
  }

  fn encapsulation_bytes(encapsulation: &XWingCiphertext) -> Vec<u8> {
    encapsulation.to_bytes().to_vec()
  }
}

type Kdf = hpke::kdf::HkdfSha256;

fn exchange<S: Suite>(mut input: FuzzInput<'_>) {
  let [part, kind, random_fails] = some_or_return!(input.bytes());
  let export_len = usize::from(u16::from_le_bytes(some_or_return!(input.bytes())) % 8200);
  let mutation = some_or_return!(input.bit_mutation());
  let ikm: [u8; 32] = some_or_return!(input.bytes());
  let random: [u8; 64] = some_or_return!(input.bytes());
  let steps: [u8; 8] = some_or_return!(input.bytes());
  let (info, noise) = some_or_return!(input.split_rest());
  let (aad, plaintext) = noise.split_at(noise.len() / 2);

  let private_key = S::derive_keypair(&ikm);
  let (oracle_key, oracle_public) = S::Kem::derive_keypair(&ikm);
  let mut public = S::own_public_key(&private_key);
  assert_eq!(public, oracle_public.to_bytes()[..]);
  if part % 2 == 0 {
    mutation.change_any(kind, noise, &mut public);
  }
  let ours = S::public_key(&public);
  let oracle = <S::Kem as hpke::Kem>::PublicKey::from_bytes(&public).ok();
  assert_eq!(ours.is_some(), oracle.is_some(), "import of the public key");
  let Some((ours, oracle)) = ours.zip(oracle) else {
    return;
  };

  // The sender, with the random bytes of the input.
  let random_fails = random_fails % 4 == 3;
  let fill = |out: &mut [u8]| {
    out.copy_from_slice(&random[..out.len()]);
    if random_fails {
      Err(HpkeError::RandomGenerationFailed)
    } else {
      Ok(())
    }
  };
  let oracle =
    hpke::setup_sender_with_rng::<S::Cipher, Kdf, S::Kem>(&OpModeS::Base, &oracle, info, &mut Random(random));
  let oracle = oracle.ok().filter(|_| has_large_order(&public));
  let error = match oracle {
    _ if random_fails => Some(HpkeError::RandomGenerationFailed),
    None => Some(HpkeError::EncapsulationFailed),
    Some(_) => None,
  };
  let mut sealed_once = vec![0xa5; plaintext.len().strict_add(16)];
  let once = S::seal(&ours, info, aad, plaintext, &mut sealed_once, fill);
  let boxed = HpkeSender::<S>::setup_in(&ours, info, fill, Global);
  let sender = HpkeSender::<S>::setup(&ours, info, fill);
  assert_eq!(
    [once.as_ref().err(), boxed.as_ref().err(), sender.as_ref().err()],
    [error.as_ref(); 3]
  );
  let (Some((encapsulation, mut oracle)), Ok(once), Ok((in_box, mut boxed)), Ok((own, mut sender))) =
    (oracle, once, boxed, sender)
  else {
    return;
  };
  let mut encapsulation = encapsulation.to_bytes().to_vec();
  assert_eq!(
    [&once, &in_box, &own].map(S::encapsulation_bytes),
    [(); 3].map(|()| encapsulation.clone())
  );

  let mut short = vec![0; plaintext.len()];
  assert_eq!(sender.seal(aad, plaintext, &mut short), Err(HpkeError::InvalidLength));
  let mut messages = Vec::new();
  for sequence in 0..=steps.len() {
    let expected = oracle.seal(plaintext, aad).expect("the oracle seals each message");
    assert_eq!(sender.seal_to_vec(aad, plaintext).as_ref(), Ok(&expected));
    let mut out = plaintext.to_vec();
    if sequence % 2 == 0 {
      let tag = boxed
        .seal_in_place_detached(aad, &mut out)
        .expect("the message is short");
      out.extend(tag.as_ref());
    } else {
      out.resize(expected.len(), 0);
      boxed.seal(aad, plaintext, &mut out).expect("the lengths are valid");
    }
    assert_eq!(out, expected);
    messages.push(expected);
  }
  assert_eq!(sealed_once, messages[0], "single-shot seal");

  let mut exported = vec![0; export_len];
  let expected = oracle
    .export(noise, &mut exported)
    .map_err(|_| HpkeError::ExportTooLong);
  let assert_export = |export: &dyn Fn(&mut [u8]) -> Result<(), HpkeError>, exported: &[u8]| {
    let mut out = vec![0; export_len];
    assert_eq!(export(&mut out), expected);
    assert_eq!(out, exported);
  };
  assert_export(&|out| sender.export(noise, out), &exported);

  // The receiver, with a genuine or a changed encapsulation.
  if part % 2 == 1 {
    mutation.change_any(kind, noise, &mut encapsulation);
  }
  let ours = S::encapsulation(&encapsulation);
  let oracle = <S::Kem as hpke::Kem>::EncappedKey::from_bytes(&encapsulation).ok();
  assert_eq!(ours.is_some(), oracle.is_some(), "import of the encapsulation");
  let Some((ours, oracle)) = ours.zip(oracle) else {
    return;
  };
  let oracle = hpke::setup_receiver::<S::Cipher, Kdf, S::Kem>(&OpModeR::Base, &oracle_key, &oracle, info);
  let oracle = oracle.ok().filter(|_| has_large_order(&encapsulation));
  let boxed = HpkeReceiver::<S>::setup_in(&ours, &private_key, info, Global);
  let receiver = HpkeReceiver::<S>::setup(&ours, &private_key, info);
  let error = oracle.is_none().then_some(HpkeError::DecapsulationFailed);
  assert_eq!([boxed.as_ref().err(), receiver.as_ref().err()], [error.as_ref(); 2]);
  let open_once = |aad: &[u8], message: &[u8]| {
    let mut out = vec![0; message.len().saturating_sub(16)];
    let result = S::open(&ours, &private_key, info, aad, message, &mut out);
    (result, out)
  };
  let (Some(mut oracle), Ok(mut boxed), Ok(mut receiver)) = (oracle, boxed, receiver) else {
    assert_eq!(open_once(aad, &messages[0]).0.err(), error);
    return;
  };

  let mut sequence = 0_usize;
  for (index, step) in steps.into_iter().enumerate() {
    // The message with the expected number or one of its neighbors, with a change.
    let message = match step % 4 {
      2 => sequence.strict_add(1),
      3 => sequence.saturating_sub(1),
      _ => sequence,
    };
    let mut message = messages[message].clone();
    mutation.change_any(step / 4, noise, &mut message);
    let aad = if step < 192 { aad } else { noise };

    let expected = match oracle.open(&message, aad) {
      Ok(opened) => Ok(opened),
      Err(_) if message.len() < 16 => Err(HpkeError::InvalidLength),
      Err(_) => Err(HpkeError::OpenFailed),
    };
    let mut buffer = message.clone();
    if let Ok(plain) = &expected {
      // Reject both wrong lengths before retrying this message at the same sequence number.
      let len = plain.len();
      for size in [len.checked_sub(1), Some(len.strict_add(1))].into_iter().flatten() {
        assert_eq!(
          receiver.open(aad, &message, &mut buffer[..size]),
          Err(HpkeError::InvalidLength)
        );
        assert_eq!(receiver.sequence(), boxed.sequence());
      }
    }
    assert_eq!(receiver.open_to_vec(aad, &message), expected);
    // The other forms write to the buffer of the caller, and clear it after a failure.
    let result = expected.as_ref().map(drop).map_err(|error| *error);
    let out = expected.unwrap_or_else(|_| vec![0; message.len().saturating_sub(16)]);
    if index == 0 {
      assert_eq!(open_once(aad, &message), (result, out.clone()), "single-shot open");
    }
    let opened = match message.split_last_chunk::<16>() {
      Some((text, tag)) if index % 2 == 0 => {
        buffer.truncate(text.len());
        let tag = S::Aead::tag_from_slice(tag).expect("the length is valid");
        boxed.open_in_place_detached(aad, &mut buffer, &tag)
      }
      _ => {
        buffer.truncate(out.len());
        boxed.open(aad, &message, &mut buffer)
      }
    };
    assert_eq!((opened, buffer), (result, out));
    sequence = sequence.strict_add(usize::from(result.is_ok()));
    let count = u64::try_from(sequence).expect("a small number");
    assert_eq!([receiver.sequence(), boxed.sequence()], [count; 2]);
  }
  let mut exported = vec![0; export_len];
  assert_eq!(oracle.export(noise, &mut exported).is_ok(), expected.is_ok());
  assert_export(&|out| receiver.export(noise, out), &exported);
  assert_export(&|out| boxed.export(noise, out), &exported);
}

include!("common/hpke.rs");
