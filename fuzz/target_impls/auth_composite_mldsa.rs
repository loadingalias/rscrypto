extern crate alloc;

use alloc::alloc::Global;

use p256::ecdsa::signature::Verifier as _;
use rscrypto::{expert::MlDsa65EcdsaP256PendingSignature, *};
use rscrypto_fuzz::{Der, FuzzInput, some_or_return};
use sha2::Digest as _;

/// The oracle composes ML-DSA-65 with Ed25519 or ECDSA P-256 (RFC 10073). It judges the keys, the signatures, and the
/// encodings after one change each.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  match some_or_return!(input.byte()) % 2 {
    0 => ed25519(input),
    _ => ecdsa_p256(input),
  }
}

/// The traditional half of a composite.
trait Half {
  const ARC: u8;
  const LABEL: &str;

  /// The private key for 32 drawn bytes.
  fn private_key(der: &mut Der, draw: &[u8]) -> Vec<u8>;
  fn public_key(private: &[u8]) -> Option<Vec<u8>>;
  fn is_public_key(public: &[u8]) -> bool;
  fn is_signature(signature: &[u8]) -> bool;
  fn verifies(public: &[u8], message: &[u8], signature: &[u8]) -> bool;

  /// Judge the function that completes a signature of external signers. Both halves of `signature` have a valid form.
  fn assert_finish(_public: &[u8], _context: &[u8], _message: &[u8], _signature: &[u8], _is_valid: bool) {}
}

struct Ed25519Half;

impl Half for Ed25519Half {
  const ARC: u8 = 48;
  const LABEL: &str = "COMPSIG-MLDSA65-Ed25519-SHA512";

  fn private_key(_: &mut Der, draw: &[u8]) -> Vec<u8> {
    draw.to_vec()
  }

  fn public_key(private: &[u8]) -> Option<Vec<u8>> {
    let key = ed25519_dalek::SigningKey::from_bytes(private.try_into().ok()?);
    Some(key.verifying_key().to_bytes().to_vec())
  }

  fn is_public_key(public: &[u8]) -> bool {
    public.len() == 32
  }

  fn is_signature(signature: &[u8]) -> bool {
    signature.len() == 64
  }

  fn verifies(public: &[u8], message: &[u8], signature: &[u8]) -> bool {
    let key = ed25519_dalek::VerifyingKey::try_from(public);
    let signature = ed25519_dalek::Signature::from_slice(signature).expect("the length is valid");
    key.is_ok_and(|key| key.verify_strict(message, &signature).is_ok())
  }
}

struct EcdsaP256Half;

impl Half for EcdsaP256Half {
  const ARC: u8 = 45;
  const LABEL: &str = "COMPSIG-MLDSA65-ECDSA-P256-SHA512";

  /// `ECPrivateKey` (RFC 5915) with the curve and without the public key.
  fn private_key(der: &mut Der, draw: &[u8]) -> Vec<u8> {
    let version = der.integer(&[1]);
    let scalar = der.element(0x04, &[draw]);
    let curve = der.element(0x06, &[&[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07]]);
    let curve = der.element(0xa0, &[&curve]);
    der.element(0x30, &[&version, &scalar, &curve])
  }

  fn public_key(private: &[u8]) -> Option<Vec<u8>> {
    let key = p256::SecretKey::from_sec1_der(private).ok()?;
    let has_the_only_form = Self::private_key(&mut Der::valid(), &key.to_bytes()) == private;
    has_the_only_form.then(|| p256::Sec1Point::from(key.public_key()).as_bytes().to_vec())
  }

  fn is_public_key(public: &[u8]) -> bool {
    public.len() == 65 && public[0] == 4 && p256::PublicKey::from_sec1_bytes(public).is_ok()
  }

  fn is_signature(signature: &[u8]) -> bool {
    p256::ecdsa::Signature::from_der(signature).is_ok()
  }

  fn verifies(public: &[u8], message: &[u8], signature: &[u8]) -> bool {
    let key = p256::ecdsa::VerifyingKey::from_sec1_bytes(public).expect("the point is valid");
    let signature = p256::ecdsa::Signature::from_der(signature).expect("the encoding is valid");
    key.verify(message, &signature).is_ok()
  }

  fn assert_finish(public: &[u8], context: &[u8], message: &[u8], signature: &[u8], is_valid: bool) {
    let (ml_dsa, ecdsa) = public.split_at(MlDsa65PublicKey::LENGTH);
    let public = MlDsa65EcdsaP256PublicKey::from_components(
      &MlDsa65PublicKey::try_from_slice(ml_dsa).expect("the length is valid"),
      &EcdsaP256PublicKey::from_sec1_bytes(ecdsa).expect("the point is valid"),
    );
    let (ml_dsa, ecdsa) = signature.split_at(MlDsa65Signature::LENGTH);
    let ml_dsa = MlDsa65Signature::try_from_slice(ml_dsa).expect("the encoding is valid");
    let ecdsa = EcdsaP256Signature::from_der(ecdsa).expect("the encoding is valid");
    let expected = representative::<Self>(context, message);
    let pending = MlDsa65EcdsaP256PendingSignature::new(message, context).ok();
    assert_eq!(
      pending.as_ref().map(|pending| pending.representative().to_vec()),
      expected
    );
    if let Some((pending, expected)) = pending.zip(expected) {
      assert_eq!(pending.ecdsa_digest()[..], sha2::Sha256::digest(&expected)[..]);
      let finished = pending.finish(&public, &ml_dsa, &ecdsa).ok();
      assert_eq!(
        finished.map(|finished| finished.as_bytes().to_vec()),
        is_valid.then(|| signature.to_vec())
      );
    }
  }
}

type OracleSecret = ml_dsa::ExpandedSigningKey<ml_dsa::MlDsa65>;
type OraclePublic = ml_dsa::VerifyingKey<ml_dsa::MlDsa65>;
type OracleSignature = ml_dsa::Signature<ml_dsa::MlDsa65>;

/// What both halves sign. A context of more than 255 bytes has none.
fn representative<H: Half>(context: &[u8], message: &[u8]) -> Option<Vec<u8>> {
  let len = u8::try_from(context.len()).ok()?;
  let digest = sha2::Sha512::digest(message);
  Some(
    [
      b"CompositeAlgorithmSignatures2025",
      H::LABEL.as_bytes(),
      &[len],
      context,
      &digest,
    ]
    .concat(),
  )
}

/// The ML-DSA half of a signature, with the label as its context.
fn ml_dsa_half<H: Half>(seed: &[u8; 32], representative: &[u8], random: &[u8]) -> Vec<u8> {
  let label = H::LABEL.as_bytes();
  let len = u8::try_from(label.len()).expect("a label is short");
  let random = random.try_into().expect("ML-DSA uses 32 random bytes");
  let signature = OracleSecret::from_seed(&(*seed).into()).sign_internal(&[&[0, len], label, representative], &random);
  signature.encode().to_vec()
}

/// The public key of an encoded private key: the seed of ML-DSA, then the other half.
fn public_key<H: Half>(private: &[u8]) -> Option<Vec<u8>> {
  let (seed, half) = private.split_first_chunk::<32>()?;
  let half = H::public_key(half)?;
  Some(
    [
      &OracleSecret::from_seed(&(*seed).into()).verifying_key().encode()[..],
      &half,
    ]
    .concat(),
  )
}

fn is_public_key<H: Half>(public: &[u8]) -> bool {
  let halves = public.split_at_checked(MlDsa65PublicKey::LENGTH);
  halves.is_some_and(|(_, half)| H::is_public_key(half))
}

/// The ML-DSA half, if both halves have a valid form.
fn read_signature<H: Half>(signature: &[u8]) -> Option<OracleSignature> {
  let (ml_dsa, half) = signature.split_at_checked(MlDsa65Signature::LENGTH)?;
  OracleSignature::decode(ml_dsa.try_into().ok()?).filter(|_| H::is_signature(half))
}

fn verifies<H: Half>(public: &[u8], context: &[u8], message: &[u8], signature: &[u8]) -> bool {
  let ml_dsa_signature = read_signature::<H>(signature).expect("the encoding is valid");
  let (ml_dsa, half) = public.split_at(MlDsa65PublicKey::LENGTH);
  let ml_dsa = OraclePublic::decode(ml_dsa.try_into().expect("the length is valid"));
  representative::<H>(context, message).is_some_and(|message| {
    ml_dsa.verify_with_context(&message, H::LABEL.as_bytes(), &ml_dsa_signature)
      && H::verifies(half, &message, &signature[MlDsa65Signature::LENGTH..])
  })
}

macro_rules! composite {
  (
    $run:ident, $Half:ident, $random_len:literal, $Profile:ident, $Public:ident, $Secret:ident, $Signature:ident
  ) => {
    fn $run(mut input: FuzzInput<'_>) {
      let [part, kind, encoding, form] = some_or_return!(input.bytes());
      let mut der = Der::new(some_or_return!(input.bytes()));
      let mutation = some_or_return!(input.bit_mutation());
      let seed: [u8; 32] = some_or_return!(input.bytes());
      let draw: [u8; 32] = some_or_return!(input.bytes());
      let random: [u8; $random_len] = some_or_return!(input.bytes());
      let (message, noise) = some_or_return!(input.split_rest());

      // The first draw is the seed of ML-DSA. The first valid draw after it becomes the other half.
      let private_key = |der: &mut Der, draw: &[u8; 32]| [&seed[..], &$Half::private_key(der, draw)].concat();
      let candidates = [draw].into_iter().chain(noise.as_chunks().0.iter().copied());
      let mut draws = [seed].into_iter().chain(candidates.clone());
      let generated = $Profile::generate_keypair(|out| {
        out.copy_from_slice(&draws.next().ok_or(CompositeMlDsaError::RandomGenerationFailed)?);
        Ok(())
      });
      let mut keys = candidates.take(32).filter_map(|draw| {
        let private = private_key(&mut Der::valid(), &draw);
        Some((draw, public_key::<$Half>(&private)?, private))
      });
      let key = keys.next();
      assert_eq!(generated.is_ok(), key.is_some(), "key generation");
      let Some(((generated_public, secret), (draw, public, private))) = generated.ok().zip(key) else {
        return;
      };
      assert_eq!(generated_public.to_bytes()[..], public);
      assert_eq!(secret.expose_secret().as_bytes()[..], private);

      // The noise is the context of each signature.
      let random_fails = form & 1 != 0;
      let fill = |out: &mut [u8]| {
        out.copy_from_slice(&random);
        if random_fails {
          Err(CompositeMlDsaError::RandomGenerationFailed)
        } else {
          Ok(())
        }
      };
      let expected = |random: &[u8]| {
        Some(ml_dsa_half::<$Half>(
          &seed,
          &representative::<$Half>(noise, message)?,
          random,
        ))
      };
      let mut storage = Default::default();
      let prepared = secret.prepare(&mut storage).expect("a generated key is valid");
      let hedged = secret.sign_with(message, noise, fill);
      let deterministic = secret.sign_deterministic(message, noise);
      assert_eq!(prepared.sign_with(message, noise, fill), hedged);
      assert_eq!(prepared.sign_deterministic(message, noise), deterministic);
      let error = match noise.len() {
        0..256 => random_fails.then_some(CompositeMlDsaError::RandomGenerationFailed),
        _ => Some(CompositeMlDsaError::ContextTooLong),
      };
      assert_eq!(hedged.as_ref().err(), error.as_ref());
      let mut genuine = Vec::new();
      for (signature, random) in [(hedged.ok(), &random[..32]), (deterministic.ok(), &[0; 32])] {
        let Some(signature) = signature else { continue };
        genuine = signature.as_ref().to_vec();
        assert!(
          genuine.starts_with(&expected(random).expect("the context is short")),
          "the ML-DSA half"
        );
        assert!(
          verifies::<$Half>(&public, noise, message, &genuine),
          "the oracle accepts the signature"
        );
      }
      assert_eq!(genuine.is_empty(), noise.len() > 255);

      // One part has a change. The DER writer can also break the private key.
      let private = private_key(&mut der, &draw);
      let mut parts = [public, noise.to_vec(), message.to_vec(), genuine, private];
      mutation.change_any(kind, noise, &mut parts[usize::from(part % 5)]);
      let [public, context, message, signature, private] = &parts;

      let ours = $Public::try_from_slice(public).ok();
      let oracle = is_public_key::<$Half>(public).then(|| public.clone());
      assert_eq!(ours.as_ref().map(|key| key.to_bytes().to_vec()), oracle, "public key");
      let parsed = $Signature::try_from_slice(signature).ok();
      let oracle = read_signature::<$Half>(signature).map(|_| &signature[..]);
      assert_eq!(parsed.as_ref().map(AsRef::as_ref), oracle, "signature import");
      if let Some((ours, parsed)) = ours.zip(parsed) {
        let verdict = verifies::<$Half>(public, context, message, signature);
        assert_eq!(
          ours.verify_with_context(message, context, &parsed).is_ok(),
          verdict,
          "verification"
        );
        $Half::assert_finish(public, context, message, signature, verdict);
      }

      let oid = [0x2b, 0x06, 0x01, 0x05, 0x05, 0x07, 0x06, $Half::ARC];
      let parameters = if form & 2 != 0 {
        der.element(0x05, &[])
      } else {
        Vec::new()
      };
      let algorithm = der.algorithm(&oid, &parameters);
      let mut spki = der.spki(&algorithm, public);
      mutation.change_any(encoding, noise, &mut spki);
      for der in [&spki[..], noise] {
        let ours = $Public::from_spki_der(der).ok();
        let oracle = read_public_key(&oid, der).filter(|key| is_public_key::<$Half>(key));
        assert_eq!(
          ours.as_ref().map(|key| key.to_bytes().to_vec()).as_deref(),
          oracle,
          "SPKI {der:02x?}"
        );
        assert!(
          ours.is_none_or(|key| key.to_spki_der() == der),
          "SPKI has one form for each key"
        );
      }

      let parts = |key: &$Secret| {
        (
          key.expose_secret().as_bytes().to_vec(),
          key.public_key().to_bytes().to_vec(),
        )
      };
      let judge = |key: &[u8]| Some((key.to_vec(), public_key::<$Half>(key)?));
      let oracle = judge(private);
      assert_eq!(
        $Secret::try_from_slice(private).ok().as_ref().map(parts),
        oracle,
        "private key {private:02x?}"
      );
      let boxed = $Secret::try_from_slice_in(private, Global).ok();
      assert_eq!(boxed.as_deref().map(parts), oracle, "private key in one allocation");
      let mut pkcs8 = der.pkcs8(&algorithm, private, (form & 4 != 0).then_some(public));
      mutation.change_any(encoding, noise, &mut pkcs8);
      let is_own = |key: &[u8], public: &[u8]| public_key::<$Half>(key).is_some_and(|own| own == public);
      let oracle = read_private_key(&oid, &pkcs8, is_own).and_then(judge);
      assert_eq!(
        $Secret::from_pkcs8_der(&pkcs8).ok().as_ref().map(parts),
        oracle,
        "PKCS #8 {pkcs8:02x?}"
      );
      let boxed = $Secret::from_pkcs8_der_in(&pkcs8, Global).ok();
      assert_eq!(boxed.as_deref().map(parts), oracle, "PKCS #8 in one allocation");
      let mut exported = [0; $Secret::PKCS8_DER_LENGTH];
      secret.to_pkcs8_der_into(&mut exported);
      let read = read_private_key(&oid, &exported, |_, _| false);
      assert_eq!(
        read.and_then(judge),
        Some(parts(&secret)),
        "the oracle reads each export"
      );
    }
  };
}

composite!(
  ed25519,
  Ed25519Half,
  32,
  MlDsa65Ed25519,
  MlDsa65Ed25519PublicKey,
  MlDsa65Ed25519SecretKey,
  MlDsa65Ed25519Signature
);
composite!(
  ecdsa_p256,
  EcdsaP256Half,
  96,
  MlDsa65EcdsaP256,
  MlDsa65EcdsaP256PublicKey,
  MlDsa65EcdsaP256SecretKey,
  MlDsa65EcdsaP256Signature
);

include!("common/pkix.rs");
