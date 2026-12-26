extern crate alloc;

use rscrypto_fuzz::{Der, FuzzInput, some_or_return};

/// The oracle computes each public key, verifies each signature, and judges each encoding of a private key.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  match some_or_return!(input.byte()) % 2 {
    0 => p256_target::run(input),
    _ => p384_target::run(input),
  }
}

/// The optional parts of a private key: the curve and the public key of `ECPrivateKey`, and the public key of PKCS #8.
struct Parts<'a> {
  inner_curve: Option<&'a [u8]>,
  inner_public: Option<&'a [u8]>,
  outer_public: Option<&'a [u8]>,
}

/// The parts that the bits of `form` select.
fn parts<'a>(form: u8, curve: &'a [u8], inner_public: &'a [u8], outer_public: &'a [u8]) -> Parts<'a> {
  Parts {
    inner_curve: (form & 1 != 0).then_some(curve),
    inner_public: (form & 2 != 0).then_some(inner_public),
    outer_public: (form & 4 != 0).then_some(outer_public),
  }
}

/// `ECPrivateKey` (RFC 5915).
fn sec1(der: &mut Der, scalar: &[u8], parts: &Parts<'_>) -> Vec<u8> {
  let version = der.integer(&[1]);
  let scalar = der.element(0x04, &[scalar]);
  let curve = parts.inner_curve.map(|curve| {
    let curve = der.element(0x06, &[curve]);
    der.element(0xa0, &[&curve])
  });
  let public = parts.inner_public.map(|public| {
    let public = der.element(0x03, &[&[0], public]);
    der.element(0xa1, &[&public])
  });
  der.element(
    0x30,
    &[
      &version,
      &scalar,
      &curve.unwrap_or_default(),
      &public.unwrap_or_default(),
    ],
  )
}

/// PKCS #8 with an `ECPrivateKey`.
fn pkcs8(der: &mut Der, algorithm: &[u8], curve: &[u8], scalar: &[u8], parts: &Parts<'_>) -> Vec<u8> {
  let curve = der.element(0x06, &[curve]);
  let algorithm = der.algorithm(algorithm, &curve);
  let key = sec1(der, scalar, parts);
  der.pkcs8(&algorithm, &key, parts.outer_public)
}

macro_rules! curve_target {
  (
    $module:ident, $curve:ident::$Curve:ident, $Secret:ident, $Keypair:ident, $blind:literal $(, $from_pkcs8_der_in:ident)?
  ) => {
    mod $module {
      use rscrypto::{EcdsaBlindedSigningError, $Keypair, $Secret};
      use rscrypto_fuzz::{Der, FuzzInput, some_or_return};
      use $curve::{
        SecretKey,
        ecdsa::{Signature, VerifyingKey, signature::Verifier as _},
        elliptic_curve::{ALGORITHM_OID, sec1::ToSec1Point as _},
        pkcs8::{AssociatedOid, DecodePrivateKey as _, EncodePublicKey as _},
        $Curve,
      };

      use super::{parts, pkcs8, sec1};

      const LEN: usize = $Secret::LENGTH;

      pub(super) fn run(mut input: FuzzInput<'_>) {
        let [form, part, kind, encoding, blind_fails] = some_or_return!(input.bytes());
        let mut der = Der::new(some_or_return!(input.bytes()));
        let mutation = some_or_return!(input.bit_mutation());
        let scalar = some_or_return!(input.bytes::<LEN>());
        let (message, noise) = some_or_return!(input.split_rest());

        // The first valid candidate becomes the key.
        let candidates = [scalar].into_iter().chain(noise.as_chunks::<LEN>().0.iter().copied());
        let mut draws = candidates.clone();
        let generated = $Secret::try_generate_with(|out| {
          out.copy_from_slice(&draws.next().ok_or(())?);
          Ok::<_, ()>(())
        });
        let expected = candidates
          .take(32)
          .find(|candidate| SecretKey::from_slice(candidate).is_ok());
        assert_eq!(generated.ok().map(|key| *key.as_bytes()), expected);

        let ours = $Secret::from_bytes(scalar).ok();
        let oracle = SecretKey::from_slice(&scalar).ok();
        assert_eq!(ours.is_some(), oracle.is_some(), "scalar {scalar:02x?}");
        if let (Some(ours), Some(oracle)) = (ours, oracle) {
          assert_operations(&ours, &oracle, message, noise, blind_fails % 2 == 1);
        }

        // Each part can have a hostile change.
        let public = SecretKey::from_slice(&scalar).ok().map(|key| key.public_key());
        let point = public
          .map(|key| key.to_sec1_point(form & 8 != 0).as_bytes().to_vec())
          .unwrap_or_default();
        let curve = $Curve::OID.as_bytes().to_vec();
        let algorithm = ALGORITHM_OID.as_bytes().to_vec();
        let mut values = [scalar.to_vec(), algorithm, curve.clone(), curve, point.clone(), point];
        mutation.change_any(kind, noise, &mut values[usize::from(part % 6)]);
        let [scalar, algorithm, outer_curve, inner_curve, inner_public, outer_public] = &values;
        let parts = parts(form, inner_curve, inner_public, outer_public);

        let mut encoded = sec1(&mut der, scalar, &parts);
        mutation.change_any(encoding, noise, &mut encoded);
        for der in [&encoded[..], noise] {
          let ours = $Secret::from_sec1_der(der).ok().map(|key| key.as_bytes().to_vec());
          assert_eq!(ours, judge(der, false), "ECPrivateKey {der:02x?}");
        }
        let mut encoded = pkcs8(&mut der, algorithm, outer_curve, scalar, &parts);
        mutation.change_any(encoding, noise, &mut encoded);
        for der in [&encoded[..], noise] {
          let oracle = judge(der, true);
          let ours = $Secret::from_pkcs8_der(der).ok().map(|key| key.as_bytes().to_vec());
          assert_eq!(ours, oracle, "PKCS #8 {der:02x?}");
          $(
            let boxed = $Keypair::$from_pkcs8_der_in(der, super::alloc::alloc::Global).ok();
            let ours = boxed.map(|pair| pair.secret_key().as_bytes().to_vec());
            assert_eq!(ours, oracle, "PKCS #8 in one allocation");
          )?
        }
      }

      /// Compare one public key and one signature for each source of blinding.
      fn assert_operations(ours: &$Secret, oracle: &SecretKey, message: &[u8], noise: &[u8], blind_fails: bool) {
        let public = oracle.public_key();
        let blind = |out: &mut [u8; $blind]| {
          out
            .iter_mut()
            .zip(noise.iter().cycle())
            .for_each(|(byte, noise)| *byte = *noise);
          if blind_fails { Err(()) } else { Ok(()) }
        };

        assert_eq!(
          ours.public_key().to_sec1_bytes()[..],
          *public.to_sec1_point(false).as_bytes()
        );
        assert_eq!(
          ours.public_key().to_spki_der()[..],
          *public.to_public_key_der().expect("SPKI").as_bytes()
        );
        let blinded = $Keypair::try_from_secret_key_blinded_with(ours.duplicate_secret(), blind);
        assert_eq!(
          blinded.map(|pair| pair.public_key()),
          blind(&mut [0; $blind]).map(|()| ours.public_key())
        );

        let signature = ours.try_sign(message).expect("the scalar is valid");
        let encoded = Signature::from_slice(&signature.to_bytes()).expect("both numbers are in the range");
        VerifyingKey::from(public)
          .verify(message, &encoded)
          .expect("the oracle accepts the signature");
        let blinded = ours.try_sign_blinded_with(message, blind);
        let expected = blind(&mut [0; $blind])
          .map(|()| signature)
          .map_err(EcdsaBlindedSigningError::Random);
        assert_eq!(blinded, expected);

        let mut der = [0; $Secret::PKCS8_DER_LENGTH];
        ours.to_pkcs8_der_into(&mut der);
        assert_eq!(
          judge(&der, true).as_deref(),
          Some(&ours.as_bytes()[..]),
          "the oracle imports each export"
        );
      }

      /// The scalar that the oracle reads, if `der` is one of the encodings that rscrypto documents.
      fn judge(der: &[u8], is_pkcs8: bool) -> Option<Vec<u8>> {
        let key = match is_pkcs8 {
          true => SecretKey::from_pkcs8_der(der).ok()?,
          false => SecretKey::from_sec1_der(der).ok()?,
        };
        let (scalar, public) = (key.to_bytes().to_vec(), key.public_key().to_sec1_point(false));
        let (curve, public) = ($Curve::OID.as_bytes(), public.as_bytes());
        let is_documented = (0..8).any(|form| {
          let (mut writer, parts) = (Der::valid(), parts(form, curve, public, public));
          der
            == match is_pkcs8 {
              true => pkcs8(&mut writer, ALGORITHM_OID.as_bytes(), curve, &scalar, &parts),
              false => sec1(&mut writer, &scalar, &parts),
            }
        });
        is_documented.then_some(scalar)
      }
    }
  };
}

curve_target!(
  p256_target,
  p256::NistP256,
  EcdsaP256SecretKey,
  EcdsaP256Keypair,
  64,
  from_pkcs8_der_in
);
curve_target!(p384_target, p384::NistP384, EcdsaP384SecretKey, EcdsaP384Keypair, 96);
