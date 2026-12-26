//! RSA keys in rscrypto and in the RustCrypto oracle, and encoders whose steps an input can change.

use core::{convert::Infallible, ops::RangeInclusive};
use std::sync::LazyLock;

use rsa::{
  BoxedUint, Pkcs1v15Sign, Pss,
  hazmat::{rsa_decrypt_and_check, rsa_encrypt},
  pkcs8::{AssociatedOid, DecodePrivateKey as _},
  rand_core::TryCryptoRng,
  sha2::Digest,
  traits::{PrivateKeyParts as _, PublicKeyParts},
};
use rscrypto::{
  RsaPkcs1v15Profile, RsaPrivateKey, RsaPssProfile, RsaPublicKey, RsaPublicKeyPolicy, RsaSignatureProfile,
};

use crate::{BitMutation, Der};

/// Evaluate `$body` with `$digest` as SHA-256, SHA-384, or SHA-512.
#[macro_export]
macro_rules! with_sha2 {
  ($selector:expr, $digest:ident => $body:expr) => {
    match $selector % 3 {
      0 => {
        type $digest = ::rsa::sha2::Sha256;
        $body
      }
      1 => {
        type $digest = ::rsa::sha2::Sha384;
        $body
      }
      _ => {
        type $digest = ::rsa::sha2::Sha512;
        $body
      }
    }
  };
}

/// One key in both implementations.
pub struct RsaKeyPair {
  /// rscrypto refuses the private key of 2049 bits, because its factors have different lengths.
  pub ours: Option<RsaPrivateKey>,
  pub public: RsaPublicKey,
  pub oracle: rsa::PrivateKey,
}

/// A key of 2048, 3072, 4096, 2050, 2114, or 2049 bits. The other selectors also give the first key, because it is the
/// fastest.
pub fn rsa_key(selector: u8) -> &'static RsaKeyPair {
  static KEYS: LazyLock<Vec<RsaKeyPair>> = LazyLock::new(|| {
    let vectors = include_str!("../../../testdata/rsa/implicit_rejection/appendix_b.json")
      .split("\"pkcs8\": \"")
      .skip(1)
      .map(|text| text.split_once('"').expect("a JSON string ends").0)
      .map(|hex| {
        hex
          .as_bytes()
          .as_chunks::<2>()
          .0
          .iter()
          .map(hex_byte)
          .collect::<Vec<u8>>()
      });
    // The product of two factors can have fewer limbs than the factors have together, and the first byte can have
    // unused bits.
    let odd_lengths = [
      include_bytes!("../../../testdata/rsa/odd_lengths/rsa2050_pkcs8.der").to_vec(),
      include_bytes!("../../../testdata/rsa/odd_lengths/rsa2114_pkcs8.der").to_vec(),
    ];
    let policy = RsaPublicKeyPolicy::modulus_2048_to_8192();
    let keys = vectors.chain(odd_lengths).map(|der| {
      let oracle = rsa::PrivateKey::from_pkcs8_der(&der).expect("the oracle accepts each key");
      let ours = RsaPrivateKey::from_pkcs8_der_with_policy(&der, &policy).ok();
      assert_eq!(ours.is_none(), oracle.n().bit_width() == 2049);
      let modulus = oracle.n().to_be_bytes_trimmed_vartime();
      let public = RsaPublicKey::from_modulus_exponent_with_policy(&modulus, 65_537, &policy);
      RsaKeyPair {
        ours,
        public: public.expect("the key is valid"),
        oracle,
      }
    });
    let mut keys: Vec<_> = keys.collect();
    keys.sort_by_key(|key| key.ours.is_none());
    keys
  });
  KEYS.get(usize::from(selector % 8)).unwrap_or(&KEYS[0])
}

fn hex_byte(digits: &[u8; 2]) -> u8 {
  let digits = str::from_utf8(digits).expect("the vector file is ASCII");
  u8::from_str_radix(digits, 16).expect("the vector file holds hexadecimal digits")
}

/// The profile of PSS with this salt length, or of PKCS #1 v1.5.
pub fn rsa_profile(hash: usize, salt_len: Option<usize>) -> RsaSignatureProfile {
  match (hash, salt_len) {
    (0, None) => RsaSignatureProfile::pkcs1v15(RsaPkcs1v15Profile::Sha256),
    (1, None) => RsaSignatureProfile::pkcs1v15(RsaPkcs1v15Profile::Sha384),
    (_, None) => RsaSignatureProfile::pkcs1v15(RsaPkcs1v15Profile::Sha512),
    (0, Some(len)) => RsaSignatureProfile::pss_with_salt_len(RsaPssProfile::Sha256, len),
    (1, Some(len)) => RsaSignatureProfile::pss_with_salt_len(RsaPssProfile::Sha384, len),
    (_, Some(len)) => RsaSignatureProfile::pss_with_salt_len(RsaPssProfile::Sha512, len),
  }
}

impl RsaKeyPair {
  /// The modulus length in bits.
  pub fn bits(&self) -> usize {
    self.oracle.n().bit_width() as usize
  }

  /// The modulus length in bytes.
  pub fn modulus_len(&self) -> usize {
    self.oracle.size()
  }

  /// The raw public operation of the oracle.
  pub fn raw_public(&self, representative: &[u8]) -> Vec<u8> {
    raw_public(&self.oracle, representative)
  }

  /// The raw private operation of the oracle. It gives each encoded message below the modulus a signature.
  pub fn raw_private(&self, representative: &[u8]) -> Option<Vec<u8>> {
    raw_private(&self.oracle, representative)
  }

  /// The raw private operation for another public exponent.
  pub fn raw_private_for(&self, exponent: u32, representative: &[u8]) -> Option<Vec<u8>> {
    let [p, q] = [0, 1].map(|index: usize| self.oracle.primes()[index].as_ref().clone());
    let key = rsa::PrivateKey::from_p_q(p, q, BoxedUint::from(exponent)).ok()?;
    raw_private(&key, representative)
  }

  /// The encoded message for PSS with this salt, or for PKCS #1 v1.5. `None` means that the salt is too long.
  pub fn encode(&self, hash: usize, salt: Option<&[u8]>, message: &[u8]) -> Option<Vec<u8>> {
    with_sha2!(hash, D => match salt {
      Some(salt) => pss_encode::<D>(self.bits(), message, salt, |_| {}),
      None => Some(pkcs1v15_encode::<D>(self.modulus_len(), message, &mut Der::valid(), &[])),
    })
  }

  /// The verdict of the oracle for PSS with this salt length, or for PKCS #1 v1.5.
  pub fn verify(&self, hash: usize, salt_len: Option<usize>, message: &[u8], signature: &[u8]) -> bool {
    rsa_verify(self.oracle.as_public_key(), hash, salt_len, message, signature)
  }

  /// The inverse of a representative modulo the modulus.
  pub fn inverse(&self, representative: &[u8]) -> Vec<u8> {
    let inverse = integer(&self.oracle, representative).invert_mod(self.oracle.n());
    fixed_bytes(
      &inverse.expect("no factor divides the representative"),
      self.modulus_len(),
    )
  }

  /// Make one hostile change of a representative: a change of any kind, or the same residue above the modulus.
  pub fn change(&self, mutation: &BitMutation, kind: u8, input: &[u8], representative: &mut Vec<u8>) {
    if kind % 6 != 5 {
      return mutation.change_any(kind % 6, input, representative);
    }
    let sum = integer(&self.oracle, representative).concatenating_add(self.oracle.n().as_ref());
    // Some sums are longer than the modulus.
    if sum.bit_width() as usize <= self.modulus_len().strict_mul(8) {
      *representative = fixed_bytes(&sum, self.modulus_len());
    }
  }
}

/// The verdict of the oracle for PSS with this salt length, or for PKCS #1 v1.5.
pub fn rsa_verify(
  key: &rsa::PublicKey,
  hash: usize,
  salt_len: Option<usize>,
  message: &[u8],
  signature: &[u8],
) -> bool {
  let verdict = with_sha2!(hash, D => match salt_len {
    Some(len) => key.verify(Pss::<D>::new_with_salt(len), &D::digest(message), signature),
    None => key.verify(Pkcs1v15Sign::new::<D>(), &D::digest(message), signature),
  });
  verdict.is_ok()
}

fn raw_private(key: &rsa::PrivateKey, representative: &[u8]) -> Option<Vec<u8>> {
  let unblinded = None::<&mut dyn TryCryptoRng<Error = Infallible>>;
  let result = rsa_decrypt_and_check(key, unblinded, &integer(key, representative));
  result.ok().map(|value| fixed_bytes(&value, key.size()))
}

/// The raw public operation of the oracle. It reduces a representative above the modulus.
pub fn raw_public(key: &impl PublicKeyParts, representative: &[u8]) -> Vec<u8> {
  let value = rsa_encrypt(key, &integer(key, representative)).expect("the operation has no error");
  fixed_bytes(&value, key.size())
}

fn integer(key: &impl PublicKeyParts, bytes: &[u8]) -> BoxedUint {
  BoxedUint::from_be_slice(bytes, key.n_bits_precision()).expect("the length is the modulus length")
}

fn fixed_bytes(value: &BoxedUint, len: usize) -> Vec<u8> {
  let bytes = value.to_be_bytes();
  bytes[bytes.len().strict_sub(len)..].to_vec()
}

/// An odd number with this bit length and with the other bits from the input.
pub fn odd_number(bits: usize, input: &[u8]) -> Vec<u8> {
  let mut number: Vec<u8> = input
    .iter()
    .copied()
    .chain([0xff])
    .cycle()
    .take(bits.div_ceil(8))
    .collect();
  let unused = number.len().strict_mul(8).strict_sub(bits);
  if let [first, ..] = &mut number[..] {
    *first = *first & (0xff >> unused) | (0x80 >> unused);
  }
  if let [.., last] = &mut number[..] {
    *last |= 1;
  }
  number
}

/// An import policy, and its rules in a second form.
pub struct RsaPolicy {
  pub ours: RsaPublicKeyPolicy,
  bits: RangeInclusive<usize>,
  exponents: u8,
}

impl RsaPolicy {
  pub fn new(selector: u8) -> Self {
    let default = RsaPublicKeyPolicy::default();
    let (ours, bits) = match selector % 4 {
      0 => (RsaPublicKeyPolicy::modulus_2048_to_8192(), 2048..=8192),
      1 => (default, 3072..=8192),
      2 => (default.with_min_modulus_bits(0), 2048..=8192),
      _ => (default.with_max_modulus_bits(3072), 3072..=3072),
    };
    let exponents = selector / 4 % 3;
    let ours = match exponents {
      0 => ours,
      1 => ours.allow_legacy_small_exponents(),
      _ => ours.allow_legacy_odd_exponents(),
    };
    Self { ours, bits, exponents }
  }

  /// Whether the policy permits a public key. Its modulus has no leading zeros.
  pub fn permits(&self, modulus: &[u8], exponent: &[u8]) -> bool {
    let [first @ 1..=u8::MAX, .., last] = modulus else {
      return false;
    };
    let bits = modulus.len().strict_mul(8).strict_sub(first.leading_zeros() as usize);
    let mut digits = exponent.iter();
    let exponent = digits.try_fold(0u64, |value, digit| {
      value.checked_mul(256)?.checked_add(u64::from(*digit))
    });
    let exponent_is_permitted = match (self.exponents, exponent) {
      (_, Some(65_537)) | (1, Some(3 | 17)) => true,
      (2, Some(exponent)) => exponent >= 3 && exponent % 2 == 1,
      _ => false,
    };
    exponent_is_permitted && last % 2 == 1 && self.bits.contains(&bits)
  }
}

/// EMSA-PKCS1-v1_5 (RFC 8017 section 9.2). `der` can give the `DigestInfo` a wrong form, and `tail` follows it.
pub fn pkcs1v15_encode<D: Digest + AssociatedOid>(
  length: usize,
  message: &[u8],
  der: &mut Der,
  tail: &[u8],
) -> Vec<u8> {
  let algorithm = der.algorithm_with_null(D::OID.as_bytes());
  let digest = der.element(0x04, &[&D::digest(message)]);
  let info = [&der.element(0x30, &[&algorithm, &digest])[..], tail].concat();
  let padding = vec![0xff; length.saturating_sub(info.len().strict_add(3))];
  let mut encoded = [&[0, 1][..], &padding, &[0], &info].concat();
  encoded.truncate(length);
  encoded
}

/// EMSA-PSS-ENCODE (RFC 8017 section 9.1.1) for a modulus of `bits`. `change` edits the data block before the mask.
/// `None` means that the modulus is too short for the salt.
pub fn pss_encode<D: Digest>(
  bits: usize,
  message: &[u8],
  salt: &[u8],
  change: impl FnOnce(&mut [u8]),
) -> Option<Vec<u8>> {
  let encoded_bits = bits.strict_sub(1);
  let length = encoded_bits.div_ceil(8);
  let hash_start = length.checked_sub(<D as Digest>::output_size().strict_add(1))?;
  let mut block = vec![0; hash_start];
  let salt_start = hash_start.checked_sub(salt.len())?;
  *block[..salt_start].last_mut()? = 1;
  block[salt_start..].copy_from_slice(salt);
  change(&mut block);
  let hash = D::new()
    .chain_update([0; 8])
    .chain_update(D::digest(message))
    .chain_update(salt)
    .finalize();
  mask::<D>(&hash, &mut block);
  block[0] &= 0xff >> length.strict_mul(8).strict_sub(encoded_bits);
  let zeros = vec![0; bits.div_ceil(8).strict_sub(length)];
  Some([&zeros[..], &block, &hash, &[0xbc]].concat())
}

/// EME-OAEP (RFC 8017 section 7.1.1). `change` edits the data block before the masks. `None` means that the message
/// is too long.
pub fn oaep_encode<D: Digest>(
  length: usize,
  label: &[u8],
  message: &[u8],
  seed: &[u8],
  change: impl FnOnce(&mut [u8]),
) -> Option<Vec<u8>> {
  let label = D::digest(label);
  let mut block = vec![0; length.checked_sub(label.len().strict_add(1))?];
  let message_start = block.len().checked_sub(message.len())?;
  *block[..message_start].get_mut(label.len()..)?.last_mut()? = 1;
  block[..label.len()].copy_from_slice(&label);
  block[message_start..].copy_from_slice(message);
  change(&mut block);
  mask::<D>(seed, &mut block);
  let mut seed = seed.to_vec();
  mask::<D>(&block, &mut seed);
  Some([&[0][..], &seed, &block].concat())
}

/// XOR the MGF1 mask of `seed` (RFC 8017 appendix B.2.1) into `bytes`.
fn mask<D: Digest>(seed: &[u8], bytes: &mut [u8]) {
  for (counter, block) in (0u32..).zip(bytes.chunks_mut(<D as Digest>::output_size())) {
    let mask = D::new()
      .chain_update(seed)
      .chain_update(counter.to_be_bytes())
      .finalize();
    block.iter_mut().zip(mask).for_each(|(byte, mask)| *byte ^= mask);
  }
}
