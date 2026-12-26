//! The named parser seeds prepend 32 key-seed bytes, 32 randomness bytes, and
//! nine mutation-control bytes to the pinned ACVP runtime key/signature bytes.
//! They enter exact-length parsers without waiting for fuzz-input length growth.

extern crate alloc;

use alloc::alloc::Global;

use rscrypto::{
  MlDsa44PublicKey, MlDsa44SecretKey, MlDsa44Seed, MlDsa44Signature, MlDsa65PublicKey, MlDsa65SecretKey, MlDsa65Seed,
  MlDsa65Signature, MlDsa87PublicKey, MlDsa87SecretKey, MlDsa87Seed, MlDsa87Signature, MlDsaError, MlDsaPrehash,
  MlDsaPrehashAlgorithm,
};
use rscrypto_fuzz::{BitMutation, FuzzInput, some_or_return};

pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let seed: [u8; 32] = some_or_return!(input.bytes());
  let random: [u8; 32] = some_or_return!(input.bytes());
  let mutation = some_or_return!(input.bit_mutation());
  let run = match seed[0] % 3 {
    0 => ml_dsa_44,
    1 => ml_dsa_65,
    _ => ml_dsa_87,
  };
  run(&seed, &random, &mutation, input.rest());
}

/// Each hash with the last arc of its identifier `2.16.840.1.101.3.4.2.n` and its digest length.
const PREHASHES: [(MlDsaPrehashAlgorithm, u8, usize); 12] = [
  (MlDsaPrehashAlgorithm::Sha256, 1, 32),
  (MlDsaPrehashAlgorithm::Sha384, 2, 48),
  (MlDsaPrehashAlgorithm::Sha512, 3, 64),
  (MlDsaPrehashAlgorithm::Sha224, 4, 28),
  (MlDsaPrehashAlgorithm::Sha512_224, 5, 28),
  (MlDsaPrehashAlgorithm::Sha512_256, 6, 32),
  (MlDsaPrehashAlgorithm::Sha3_224, 7, 28),
  (MlDsaPrehashAlgorithm::Sha3_256, 8, 32),
  (MlDsaPrehashAlgorithm::Sha3_384, 9, 48),
  (MlDsaPrehashAlgorithm::Sha3_512, 10, 64),
  (MlDsaPrehashAlgorithm::Shake128, 11, 32),
  (MlDsaPrehashAlgorithm::Shake256, 12, 64),
];

/// What a signature covers.
#[derive(Clone, Copy)]
enum Message<'a> {
  Pure(&'a [u8]),
  /// The arc of the hash identifier, and the digest with its algorithm.
  Prehash(u8, &'a [u8], MlDsaPrehash<'a>),
}

/// The formatted message of FIPS 204 algorithms 2 to 5. A context of more than 255 bytes has none.
fn formatted(message: Message<'_>, context: &[u8]) -> Option<Vec<u8>> {
  let len = u8::try_from(context.len()).ok()?;
  Some(match message {
    Message::Pure(message) => [&[0, len], context, message].concat(),
    Message::Prehash(arc, digest, _) => {
      let identifier = [0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, arc];
      [&[1, len], context, &identifier, digest].concat()
    }
  })
}

/// `genuine` with its first bytes from the input.
fn overwritten(genuine: &[u8], input: &[u8]) -> Vec<u8> {
  let mut bytes = genuine.to_vec();
  bytes.iter_mut().zip(input).for_each(|(byte, input)| *byte = *input);
  bytes
}

macro_rules! sign {
  ($key:expr, $message:expr, $context:expr, $random:expr) => {{
    let fill = |out: &mut [u8]| {
      out.copy_from_slice($random);
      Ok(())
    };
    match $message {
      Message::Pure(message) => $key.sign_with(message, $context, fill),
      Message::Prehash(_, _, prehash) => $key.sign_prehash_with(prehash, $context, fill),
    }
  }};
}

macro_rules! verify {
  ($key:expr, $message:expr, $context:expr, $signature:expr) => {
    match $message {
      Message::Pure(message) => $key.verify_with_context(message, $context, $signature),
      Message::Prehash(_, _, prehash) => $key.verify_prehash(prehash, $context, $signature),
    }
    .is_ok()
  };
}

macro_rules! parameter_set {
  ($run:ident, $arc:literal, $params:ident, $public:ident, $secret:ident, $seed:ident, $signature:ident) => {
    /// The oracle judges each key and each signature: the genuine ones, a change of one bit, and bytes of the input.
    fn $run(seed: &[u8; 32], random: &[u8; 32], mutation: &BitMutation, rest: &[u8]) {
      type OraclePublic = ml_dsa::VerifyingKey<ml_dsa::$params>;
      type OracleSecret = ml_dsa::ExpandedSigningKey<ml_dsa::$params>;
      type OracleSignature = ml_dsa::Signature<ml_dsa::$params>;
      let changed = |bytes: &[u8]| {
        let mut bytes = bytes.to_vec();
        mutation.apply(&mut bytes);
        bytes
      };
      #[expect(
        deprecated,
        reason = "the oracle writes the expanded form only through this function"
      )]
      let expand = |seed: [u8; 32]| OracleSecret::from_seed(&seed.into()).to_expanded().to_vec();

      let oracle = OracleSecret::from_seed(&(*seed).into());
      let (public, secret) = rscrypto::$params::keypair_from_seed(seed).expect("the sampling limits are out of reach");
      assert_eq!(public.as_bytes()[..], oracle.verifying_key().encode()[..], "public key");
      let expanded = secret.expose_secret();
      assert_eq!(expanded.as_bytes()[..], expand(*seed), "private key");

      let [context_len, kind, algorithm, change, form, part, element, fault, ..] = *random;
      let (context, message) = rest.split_at(rest.len().min(usize::from(context_len)));
      let (algorithm, arc, digest_len) = PREHASHES[usize::from(algorithm).rem_euclid(PREHASHES.len())];
      assert_eq!(
        MlDsaPrehash::new(algorithm, message).is_ok(),
        message.len() == digest_len
      );
      let digest = overwritten(&[0; 64][..digest_len], message);
      let prehash = MlDsaPrehash::new(algorithm, &digest).expect("the digest has the right length");
      let mut messages = [Message::Pure(message), Message::Prehash(arc, &digest, prehash)];
      messages.rotate_left(usize::from(kind % 2));
      let [message, other] = messages;

      let formatted_message = formatted(message, context).expect("the context has at most 255 bytes");
      let expected = oracle.sign_internal(&[&formatted_message], &(*random).into()).encode();
      let signature = sign!(secret, message, context, random).expect("the signing limit is out of reach");
      assert_eq!(signature.as_bytes()[..], expected[..], "signature");
      let mut storage = Default::default();
      let prepared = secret.prepare(&mut storage).expect("a generated key is valid");
      let signature = sign!(prepared, message, context, random).expect("the signing limit is out of reach");
      assert_eq!(signature.as_bytes()[..], expected[..], "signature of the prepared key");
      let error = sign!(secret, message, &[0; 256], random).err();
      assert_eq!(error, Some(MlDsaError::ContextTooLong));

      let verdict = |key: &[u8], context: &[u8], message: Message<'_>, signature: &[u8]| {
        let oracle = signature.try_into().ok().and_then(OracleSignature::decode);
        let ours = $signature::try_from_slice(signature);
        assert_eq!(ours.is_ok(), oracle.is_some(), "signature import");
        let (Ok(ours), Some(oracle)) = (ours, oracle) else {
          return false;
        };
        let verdict = formatted(message, context).is_some_and(|message| {
          let key = OraclePublic::decode(key.try_into().expect("a key keeps its length"));
          key.verify_internal(&message, &oracle)
        });
        let key = $public::try_from_slice(key).expect("a key keeps its length");
        let mut storage = Default::default();
        let prepared = key.prepare(&mut storage).expect("the sampling limits are out of reach");
        assert_eq!(verify!(key, message, context, &ours), verdict, "verification");
        assert_eq!(
          verify!(prepared, message, context, &ours),
          verdict,
          "verification with a prepared key"
        );
        verdict
      };
      let (key, signature) = (public.as_bytes(), signature.as_bytes());
      assert!(
        verdict(key, context, message, signature),
        "a genuine signature is valid"
      );
      match change % 9 {
        0 => verdict(key, context, message, &changed(signature)),
        1 => verdict(&changed(key), context, message, signature),
        2 => verdict(key, context, other, signature),
        3 => verdict(key, &[context, &[0]].concat(), message, signature),
        4 => verdict(key, &[0; 256], message, signature),
        5 => verdict(key, context, message, &overwritten(signature, rest)),
        6 => verdict(&overwritten(key, rest), context, message, signature),
        // Two hint positions in the wrong order give the same hints.
        8 => {
          let mut exchanged = signature.to_vec();
          let position = mutation.index($signature::LENGTH.strict_sub(1));
          exchanged.swap(position, position.strict_add(1));
          verdict(key, context, message, &exchanged)
        }
        _ => verdict(key, context, message, rest),
      };

      // One key has one SubjectPublicKeyInfo.
      const OID: [u8; 9] = [0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x03, $arc];
      let write_public = |der: &mut Der| {
        let algorithm = der.algorithm(&OID, &[]);
        der.spki(&algorithm, public.as_bytes())
      };
      let import_public = |der: &[u8]| {
        let ours = $public::from_spki_der(der).ok();
        let oracle = read_public_key(&OID, der).filter(|key| key.len() == $public::LENGTH);
        assert_eq!(ours.as_ref().map(|key| &key.as_bytes()[..]), oracle, "SPKI import");
        ours.is_some()
      };
      let spki = write_public(&mut Der::valid());
      assert_eq!(public.to_spki_der()[..], spki, "SPKI export");
      assert!(import_public(&spki), "a generated public key is valid");
      import_public(&write_public(&mut Der::new([element, fault])));
      import_public(&changed(&spki));
      import_public(rest);
      assert_eq!($public::try_from_slice(rest).is_ok(), rest.len() == $public::LENGTH);

      // Import of an expanded private key, `rho || K || tr || s1 || s2 || t0`. Each part but K depends on the others.
      let bytes = |key: &$secret| key.expose_secret().as_bytes().to_vec();
      let import_expanded = |key: &[u8]| {
        let ours = $secret::try_from_slice(key).ok();
        let boxed = $secret::try_from_slice_in(key, Global).ok();
        assert!(
          ours.as_ref().is_none_or(|ours| bytes(ours) == key),
          "an import keeps the key"
        );
        assert_eq!(
          ours.as_ref().map(bytes),
          boxed.as_deref().map(bytes),
          "both owners of one import"
        );
        ours.is_some()
      };
      assert!(import_expanded(expanded.as_bytes()), "a generated private key is valid");
      let changes_only_k = (32..64).contains(&mutation.index($secret::LENGTH));
      assert_eq!(
        import_expanded(&changed(expanded.as_bytes())),
        changes_only_k,
        "import of a changed private key"
      );
      import_expanded(rest);

      // A PKCS #8 private key. The oracle expands a seed. An expanded key has the verdict of its raw import.
      let judge = |key: &[u8]| {
        let (seed, expanded) = read_choice(key)?;
        let Some(seed) = seed else {
          let key = $secret::try_from_slice(expanded?).ok()?;
          return Some((bytes(&key), key.public_key().as_bytes().to_vec()));
        };
        let seed = <[u8; 32]>::try_from(seed).ok()?;
        let key = expand(seed);
        let public = OracleSecret::from_seed(&seed.into()).verifying_key().encode();
        expanded
          .is_none_or(|expanded| expanded == key)
          .then(|| (key, public.to_vec()))
      };
      let import_private = |der: &[u8]| {
        let is_own = |key: &[u8], public: &[u8]| judge(key).is_some_and(|(_, own)| own == public);
        let choice = read_private_key(&OID, der, is_own).and_then(|key| Some((judge(key)?.0, read_choice(key)?.0)));
        let key = $secret::from_pkcs8_der(der).ok();
        assert_eq!(
          key.as_ref().map(bytes).as_ref(),
          choice.as_ref().map(|(key, _)| key),
          "PKCS #8 import"
        );
        let boxed = $secret::from_pkcs8_der_in(der, Global).ok();
        assert_eq!(
          boxed.as_deref().map(bytes),
          key.as_ref().map(bytes),
          "PKCS #8 import in one allocation"
        );
        let seed = $seed::from_pkcs8_der(der).ok().map(|seed| seed.expose_secret());
        let expected = choice.and_then(|(_, seed)| seed);
        assert_eq!(seed.as_ref().map(|seed| &seed.as_bytes()[..]), expected, "seed import");
        key.is_some()
      };
      let mut parts = [seed.to_vec(), expanded.as_bytes().to_vec(), public.as_bytes().to_vec()];
      let mut exported = ([0; $seed::PKCS8_DER_LENGTH], [0; $secret::PKCS8_DER_LENGTH]);
      $seed::from_bytes(*seed).to_pkcs8_der_into(&mut exported.0);
      secret.to_pkcs8_der_into(&mut exported.1);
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
    }
  };
}

parameter_set!(
  ml_dsa_44,
  17,
  MlDsa44,
  MlDsa44PublicKey,
  MlDsa44SecretKey,
  MlDsa44Seed,
  MlDsa44Signature
);
parameter_set!(
  ml_dsa_65,
  18,
  MlDsa65,
  MlDsa65PublicKey,
  MlDsa65SecretKey,
  MlDsa65Seed,
  MlDsa65Signature
);
parameter_set!(
  ml_dsa_87,
  19,
  MlDsa87,
  MlDsa87PublicKey,
  MlDsa87SecretKey,
  MlDsa87Seed,
  MlDsa87Signature
);

include!("common/ml_private_key.rs");
