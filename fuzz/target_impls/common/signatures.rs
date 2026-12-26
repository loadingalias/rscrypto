use ml_dsa::{MlDsa44, MlDsa65, MlDsa87, MlDsaParams};
use p256::ecdsa::signature::{
  Signer as _,
  hazmat::{PrehashSigner as _, PrehashVerifier as _},
};
use rsa::{BoxedUint, pkcs1::RsaPublicKeyRef, pkcs8::der::Decode as _, traits::PublicKeyParts as _};
use rscrypto_fuzz::{Der, rsa_key, rsa_verify};
use rustls::pki_types::{AlgorithmIdentifier, InvalidSignature, SignatureVerificationAlgorithm, alg_id};
use sha2::{Digest as _, Sha256, Sha384, Sha512};

/// A public key and its signature.
type Signed = (Vec<u8>, Vec<u8>);

/// The oracle for a signature algorithm of the provider.
#[derive(Debug)]
struct Judge {
  public_key: AlgorithmIdentifier,
  signature: AlgorithmIdentifier,
  /// The public key of a seed and its signature of a message. Few seeds have no key.
  sign: fn(&[u8; 32], &[u8]) -> Option<Signed>,
  /// Whether a public key accepts a message and its signature.
  verify: fn(&[u8], &[u8], &[u8]) -> bool,
}

impl SignatureVerificationAlgorithm for Judge {
  fn public_key_alg_id(&self) -> AlgorithmIdentifier {
    self.public_key
  }

  fn signature_alg_id(&self) -> AlgorithmIdentifier {
    self.signature
  }

  fn verify_signature(&self, public: &[u8], message: &[u8], signature: &[u8]) -> Result<(), InvalidSignature> {
    if (self.verify)(public, message, signature) {
      Ok(())
    } else {
      Err(InvalidSignature)
    }
  }
}

/// Both halves of a composite sign the same message (RFC 10073). ML-DSA has the label as its context.
macro_rules! composite {
  ($arc:literal, $label:literal, $sign:expr, $verify:expr) => {{
    fn representative(message: &[u8]) -> Vec<u8> {
      let digest = Sha512::digest(message);
      [b"CompositeAlgorithmSignatures2025", $label.as_bytes(), &[0], &digest].concat()
    }
    const ID: AlgorithmIdentifier = AlgorithmIdentifier::from_slice(&[6, 8, 0x2b, 6, 1, 5, 5, 7, 6, $arc]);
    Judge {
      public_key: ID,
      signature: ID,
      sign: |seed, message| {
        let message = representative(message);
        let (public, signature) = sign_ml_dsa::<MlDsa65>(seed, $label, &message);
        let (other_public, other_signature) = $sign(seed, &message)?;
        Some(([public, other_public].concat(), [signature, other_signature].concat()))
      },
      verify: |public, message, signature| {
        let message = representative(message);
        let parts = public.split_at_checked(1952).zip(signature.split_at_checked(3309));
        parts.is_some_and(|((public, other_public), (signature, other_signature))| {
          verify_ml_dsa::<MlDsa65>(public, $label, &message, signature)
            && $verify(other_public, &message, other_signature)
        })
      },
    }
  }};
}

macro_rules! ml_dsa {
  ($Params:ident, $id:ident) => {
    Judge {
      public_key: alg_id::$id,
      signature: alg_id::$id,
      sign: |seed, message| Some(sign_ml_dsa::<$Params>(seed, "", message)),
      verify: |public, message, signature| verify_ml_dsa::<$Params>(public, "", message, signature),
    }
  };
}

macro_rules! ecdsa {
  ($curve:ident, $public_key:ident, $signature:ident, $Hash:ident) => {
    Judge {
      public_key: alg_id::$public_key,
      signature: alg_id::$signature,
      sign: |seed, message| {
        let key = $curve::ecdsa::SigningKey::from($curve::SecretKey::from_slice(seed).ok()?);
        let signature: $curve::ecdsa::Signature = key.sign_prehash(&$Hash::digest(message)).ok()?;
        let public = key.verifying_key().to_sec1_point(false);
        Some((public.as_bytes().to_vec(), signature.to_der().as_bytes().to_vec()))
      },
      verify: |public, message, signature| {
        // rscrypto accepts only the uncompressed form of a point.
        let public = $curve::ecdsa::VerifyingKey::from_sec1_bytes(public)
          .ok()
          .filter(|_| public[0] == 4);
        let parts = public.zip($curve::ecdsa::Signature::from_der(signature).ok());
        parts.is_some_and(|(key, signature)| key.verify_prehash(&$Hash::digest(message), &signature).is_ok())
      },
    }
  };
}

/// `$salt_len` is the salt length of PSS.
macro_rules! rsa {
  ($signature:expr, $hash:literal, $salt_len:expr) => {
    Judge {
      public_key: alg_id::RSA_ENCRYPTION,
      signature: $signature,
      sign: |seed, message| sign_rsa(seed, $hash, $salt_len, message),
      verify: |public, message, signature| verify_rsa(public, $hash, $salt_len, message, signature),
    }
  };
}

const ED25519: Judge = Judge {
  public_key: alg_id::ED25519,
  signature: alg_id::ED25519,
  sign: |seed, message| {
    let key = ed25519_dalek::SigningKey::from_bytes(seed);
    Some((
      key.verifying_key().to_bytes().to_vec(),
      key.sign(message).to_bytes().to_vec(),
    ))
  },
  verify: |public, message, signature| {
    let public = ed25519_dalek::VerifyingKey::try_from(public).ok();
    let parts = public.zip(ed25519_dalek::Signature::from_slice(signature).ok());
    parts.is_some_and(|(key, signature)| key.verify_strict(message, &signature).is_ok())
  },
};
const P256_SHA256: Judge = ecdsa!(p256, ECDSA_P256, ECDSA_SHA256, Sha256);

/// In the order of `rscrypto_rustls::verify::ALL_ALGORITHMS`.
static JUDGES: [Judge; 19] = [
  composite!(48, "COMPSIG-MLDSA65-Ed25519-SHA512", (ED25519.sign), (ED25519.verify)),
  composite!(
    45,
    "COMPSIG-MLDSA65-ECDSA-P256-SHA512",
    (P256_SHA256.sign),
    (P256_SHA256.verify)
  ),
  ml_dsa!(MlDsa44, ML_DSA_44),
  ml_dsa!(MlDsa65, ML_DSA_65),
  ml_dsa!(MlDsa87, ML_DSA_87),
  P256_SHA256,
  ecdsa!(p256, ECDSA_P256, ECDSA_SHA384, Sha384),
  ecdsa!(p384, ECDSA_P384, ECDSA_SHA256, Sha256),
  ecdsa!(p384, ECDSA_P384, ECDSA_SHA384, Sha384),
  ED25519,
  rsa!(alg_id::RSA_PSS_SHA256, 0, Some(32)),
  rsa!(alg_id::RSA_PSS_SHA384, 1, Some(48)),
  rsa!(alg_id::RSA_PSS_SHA512, 2, Some(64)),
  rsa!(alg_id::RSA_PKCS1_SHA256, 0, None),
  rsa!(alg_id::RSA_PKCS1_SHA384, 1, None),
  rsa!(alg_id::RSA_PKCS1_SHA512, 2, None),
  // RFC 4055 also permits these algorithms without parameters.
  rsa!(
    AlgorithmIdentifier::from_slice(&[6, 9, 0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 1, 1, 11]),
    0,
    None
  ),
  rsa!(
    AlgorithmIdentifier::from_slice(&[6, 9, 0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 1, 1, 12]),
    1,
    None
  ),
  rsa!(
    AlgorithmIdentifier::from_slice(&[6, 9, 0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 1, 1, 13]),
    2,
    None
  ),
];

fn sign_ml_dsa<P: MlDsaParams>(seed: &[u8; 32], context: &str, message: &[u8]) -> (Vec<u8>, Vec<u8>) {
  let key = ml_dsa::ExpandedSigningKey::<P>::from_seed(&(*seed).into());
  let len = u8::try_from(context.len()).expect("a label is short");
  let signature = key.sign_internal(&[&[0, len], context.as_bytes(), message], &Default::default());
  (key.verifying_key().encode().to_vec(), signature.encode().to_vec())
}

fn verify_ml_dsa<P: MlDsaParams>(public: &[u8], context: &str, message: &[u8], signature: &[u8]) -> bool {
  let public = public.try_into().ok().map(ml_dsa::VerifyingKey::<P>::decode);
  let parts = public.zip(signature.try_into().ok().and_then(ml_dsa::Signature::<P>::decode));
  parts.is_some_and(|(key, signature)| key.verify_with_context(message, context.as_bytes(), &signature))
}

/// The seed selects the key, the salt of PSS, and sometimes a public exponent that is the product of two numbers.
fn sign_rsa(seed: &[u8; 32], hash: usize, salt_len: Option<usize>, message: &[u8]) -> Option<Signed> {
  let [key, form, ..] = *seed;
  let key = rsa_key(key);
  let salts = [*seed; 2];
  let encoded = key.encode(hash, salt_len.map(|len| &salts.as_flattened()[..len]), message)?;
  let (exponent, signature) = match form % 4 {
    3 => {
      let factors =
        [&seed[2..6], &seed[6..10]].map(|factor| u32::from_be_bytes(factor.try_into().expect("four bytes")) | 1);
      let mut factors_above_one = factors.iter().filter(|factor| **factor != 1);
      let signature = factors_above_one.try_fold(encoded, |number, factor| key.raw_private_for(*factor, &number))?;
      (factors.map(u64::from).iter().product(), signature)
    }
    _ => (65_537, key.raw_private(&encoded)?),
  };
  let mut der = Der::valid();
  let integers = [
    der.integer(&key.oracle.n().to_be_bytes()),
    der.integer(&u64::to_be_bytes(exponent)),
  ];
  Some((der.element(0x30, &[&integers.concat()]), signature))
}

fn verify_rsa(public: &[u8], hash: usize, salt_len: Option<usize>, message: &[u8], signature: &[u8]) -> bool {
  let Ok(public) = RsaPublicKeyRef::from_der(public) else {
    return false;
  };
  let number = |bytes: &[u8]| BoxedUint::from_be_slice_vartime(bytes);
  let (modulus, exponent) = (
    number(public.modulus.as_bytes()),
    number(public.public_exponent.as_bytes()),
  );
  let key = rsa::PublicKey::new_with_size_limits(modulus, exponent, 2048..=8192);
  key.is_ok_and(|key| rsa_verify(&key, hash, salt_len, message, signature))
}
