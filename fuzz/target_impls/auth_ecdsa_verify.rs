use rscrypto_fuzz::{FuzzInput, some_or_return};

/// The oracle signs with a key of the input. It judges the signature after one change, and each encoding.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  match some_or_return!(input.byte()) % 2 {
    0 => p256_target::run(input),
    _ => p384_target::run(input),
  }
}

macro_rules! curve_target {
  (
    $module:ident, $curve:ident::$Curve:ident, $hash:ident, $Public:ident, $Signature:ident,
    [$verify_sha256:ident, $verify_sha384:ident], $prime:expr
  ) => {
    mod $module {
      use rscrypto::{$Public, $Signature};
      use rscrypto_fuzz::{Der, FuzzInput, some_or_return};
      use sha2::{Digest as _, Sha256, Sha384};
      use $curve::{
        FieldBytes, NonZeroScalar, ProjectivePoint, PublicKey, Scalar,
        ecdsa::{
          Signature, SigningKey, VerifyingKey,
          signature::hazmat::{PrehashSigner as _, PrehashVerifier as _},
        },
        elliptic_curve::{
          ALGORITHM_OID,
          ops::{Invert as _, Reduce},
          point::AffineCoordinates as _,
        },
        pkcs8::{AssociatedOid, DecodePublicKey as _, EncodePublicKey as _},
        $Curve,
      };

      const LEN: usize = $Signature::LENGTH / 2;

      #[expect(clippy::arithmetic_side_effects, reason = "the operators of a scalar are modular")]
      pub(super) fn run(mut input: FuzzInput<'_>) {
        let [has_equal_products, form, change, kind, encoding] = some_or_return!(input.bytes());
        let mut der = Der::new(some_or_return!(input.bytes()));
        let mutation = some_or_return!(input.bit_mutation());
        let scalar = some_or_return!(input.bytes::<LEN>());
        let key = some_or_return!(SigningKey::from_slice(&scalar).ok());
        let (message, noise) = some_or_return!(input.split_rest());

        let digest = $hash::digest(message);
        let (key, signature) = match has_equal_products % 2 {
          0 => (
            key.clone(),
            key.sign_prehash(&digest).expect("the digest is long enough"),
          ),
          _ => some_or_return!(equal_products(&key, &digest)),
        };
        let mut public = point(form, key.verifying_key(), noise);
        let (r, s) = signature.split_scalars();
        let mut signature: [u8; $Signature::LENGTH] = signature.to_bytes().into();
        let mut message = message.to_vec();
        match change % 8 {
          0 => mutation.change(kind, noise, &mut signature),
          1 => mutation.change_any(kind, noise, &mut public),
          2 => mutation.change_any(kind, noise, &mut message),
          // The other valid signature with this `r`.
          3 => signature[LEN..].copy_from_slice(&FieldBytes::from(-*s)),
          // The two products have the sum zero.
          4 => {
            let quotient = *key.as_nonzero_scalar().invert() * reduce(&digest);
            signature[..LEN].copy_from_slice(&FieldBytes::from(-quotient));
          }
          5 => {
            signature = [FieldBytes::from(*s), FieldBytes::from(*r)]
              .concat()
              .try_into()
              .expect("two scalars")
          }
          change => {
            let chosen = chosen_nonce(change == 7, key.as_nonzero_scalar(), &digest, noise);
            if let Some((key, chosen)) = chosen {
              public = point(0, &key, noise);
              signature = chosen.to_bytes().into();
            }
          }
        }

        // rscrypto accepts only the uncompressed form.
        let oracle_key = VerifyingKey::from_sec1_bytes(&public).ok();
        let oracle_key = oracle_key.filter(|_| public.len() == $Public::SEC1_LENGTH && public[0] == 4);
        let ours_key = $Public::from_sec1_bytes(&public).ok();
        assert_eq!(
          ours_key.map(|key| key.to_sec1_bytes().to_vec()),
          oracle_key.map(|_| public.clone())
        );
        let oracle_signature = Signature::from_slice(&signature).ok();
        let ours_signature = $Signature::from_bytes(signature).ok();
        assert_eq!(
          ours_signature.map(|parsed| parsed.to_bytes()),
          oracle_signature.map(|_| signature)
        );

        if let (Some(ours), Some(oracle), Some(ours_signature), Some(oracle_signature)) =
          (ours_key, oracle_key, ours_signature, oracle_signature)
        {
          let prepared = ours.prepare();
          let verdict = |digest: &[u8]| oracle.verify_prehash(digest, &oracle_signature).is_ok();
          let expected = verdict(&Sha256::digest(&message));
          assert_eq!(
            ours.$verify_sha256(&message, &ours_signature).is_ok(),
            expected,
            "SHA-256"
          );
          assert_eq!(
            prepared.$verify_sha256(&message, &ours_signature).is_ok(),
            expected,
            "prepared SHA-256"
          );
          let expected = verdict(&Sha384::digest(&message));
          assert_eq!(
            ours.$verify_sha384(&message, &ours_signature).is_ok(),
            expected,
            "SHA-384"
          );
          assert_eq!(
            prepared.$verify_sha384(&message, &ours_signature).is_ok(),
            expected,
            "prepared SHA-384"
          );
        }

        let curve = der.element(0x06, &[$Curve::OID.as_bytes()]);
        let algorithm = der.algorithm(ALGORITHM_OID.as_bytes(), &curve);
        let mut spki = der.spki(&algorithm, &public);
        mutation.change_any(encoding, noise, &mut spki);
        for der in [&spki[..], noise] {
          let oracle = PublicKey::from_public_key_der(der).ok();
          let oracle = oracle.filter(|key| key.to_public_key_der().is_ok_and(|encoded| encoded.as_bytes() == der));
          let ours = $Public::from_spki_der(der).ok();
          assert_eq!(ours.is_some(), oracle.is_some(), "SPKI {der:02x?}");
          assert!(
            ours.is_none_or(|key| key.to_spki_der() == der),
            "SPKI has one form for each key"
          );
        }

        let [r, s] = [&signature[..LEN], &signature[LEN..]].map(|scalar| der.integer(scalar));
        let mut encoded = der.element(0x30, &[&r, &s]);
        mutation.change_any(encoding, noise, &mut encoded);
        for der in [&encoded[..], noise] {
          let oracle = Signature::from_der(der)
            .ok()
            .map(|signature| signature.to_bytes().to_vec());
          let ours = $Signature::from_der(der).ok();
          assert_eq!(
            ours.map(|signature| signature.to_bytes().to_vec()),
            oracle,
            "signature {der:02x?}"
          );
          let mut out = [0; $Signature::DER_MAX_LENGTH];
          assert!(
            ours.is_none_or(|signature| signature.to_der_into(&mut out) == der),
            "DER has one form for each signature"
          );
        }
      }

      fn reduce(bytes: &FieldBytes) -> Scalar {
        <Scalar as Reduce<FieldBytes>>::reduce(bytes)
      }

      /// A key and its valid signature of `digest`, for which the verifier adds two equal products.
      #[expect(clippy::arithmetic_side_effects, reason = "the operators of a scalar are modular")]
      fn equal_products(nonce: &SigningKey, digest: &FieldBytes) -> Option<(SigningKey, Signature)> {
        let nonce = nonce.as_nonzero_scalar();
        let digest = reduce(digest);
        let r = NonZeroScalar::new(reduce(&(ProjectivePoint::GENERATOR * **nonce).to_affine().x())).into_option()?;
        let key = NonZeroScalar::new(digest * *r.invert()).into_option()?;
        let signature = Signature::from_scalars(*r, digest.double() * *nonce.invert()).ok()?;
        Some((key.into(), signature))
      }

      /// A key and its signature of `digest` for a nonce point with an x-coordinate from the input. A coordinate above the
      /// order gives a valid signature. The other one is small, and the sum of its false `r` and the order is this
      /// coordinate plus the field prime.
      #[expect(
        clippy::arithmetic_side_effects,
        reason = "the operators of a scalar and of a point are modular"
      )]
      fn chosen_nonce(
        is_above_order: bool,
        s: &NonZeroScalar,
        digest: &FieldBytes,
        noise: &[u8],
      ) -> Option<(VerifyingKey, Signature)> {
        let mut nonce = small_x(noise);
        if is_above_order {
          add(&mut nonce[1..], &FieldBytes::from(-Scalar::ONE));
        }
        let mut r = nonce[1..].to_vec();
        if !is_above_order {
          add(&mut r, $prime.map(u64::to_be_bytes).as_flattened());
        }
        let r = NonZeroScalar::new(reduce(r[..].try_into().expect("a coordinate"))).into_option()?;
        let nonce = PublicKey::from_sec1_bytes(&nonce).ok()?.to_projective();
        let key = (nonce * **s - ProjectivePoint::GENERATOR * reduce(digest)) * *r.invert();
        let key = VerifyingKey::from_affine(key.to_affine()).ok()?;
        Some((key, Signature::from_scalars(*r, **s).ok()?))
      }

      /// The compressed form of a point with a small x-coordinate. Half of these coordinates are not on the curve.
      fn small_x(noise: &[u8]) -> [u8; LEN + 1] {
        let mut point = [0; LEN + 1];
        point[0] = 2;
        for (byte, noise) in point[LEN - 2..].iter_mut().zip(noise) {
          *byte = *noise;
        }
        point
      }

      /// Add a number of the same length, without the last carry.
      fn add(number: &mut [u8], addend: &[u8]) {
        let mut carry = false;
        for (digit, addend) in number.iter_mut().zip(addend).rev() {
          (*digit, carry) = digit.carrying_add(*addend, carry);
        }
      }

      /// One SEC1 form of the point of `key`, or a point with a coordinate above the field prime.
      fn point(form: u8, key: &VerifyingKey, noise: &[u8]) -> Vec<u8> {
        let mut point = key.to_sec1_point(form % 6 == 1).as_bytes().to_vec();
        match form % 6 {
          // The hybrid form of X9.62.
          2 => point[0] = 6 | point[2 * LEN] & 1,
          // The point at infinity.
          3 => point = vec![0],
          4 => {
            if let Ok(small) = VerifyingKey::from_sec1_bytes(&small_x(noise)) {
              point = small.to_sec1_point(false).as_bytes().to_vec();
              add(&mut point[1..=LEN], $prime.map(u64::to_be_bytes).as_flattened());
            }
          }
          _ => {}
        }
        point
      }
    }
  };
}

curve_target!(
  p256_target,
  p256::NistP256,
  Sha256,
  EcdsaP256PublicKey,
  EcdsaP256Signature,
  [verify, verify_sha384],
  [0xffff_ffff_0000_0001_u64, 0, 0xffff_ffff, u64::MAX]
);
curve_target!(
  p384_target,
  p384::NistP384,
  Sha384,
  EcdsaP384PublicKey,
  EcdsaP384Signature,
  [verify_sha256, verify],
  [
    u64::MAX,
    u64::MAX,
    u64::MAX,
    u64::MAX - 1,
    0xffff_ffff_0000_0000,
    0xffff_ffff
  ]
);
