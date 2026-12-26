use core::ops::{Add, Mul};

use ed25519_dalek::{
  Signature, VerifyingKey,
  hazmat::ExpandedSecretKey,
  pkcs8::{ALGORITHM_OID, DecodePublicKey as _, PublicKeyBytes},
};
use rscrypto::{Ed25519PublicKey, Ed25519Signature};
use rscrypto_fuzz::{Der, FuzzInput, some_or_return};
use sha2::{Digest as _, Sha512};

/// The strict check of the oracle judges a signature. Its two points can have a part of small order.
#[expect(clippy::arithmetic_side_effects, reason = "the operators of a scalar are modular")]
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [public_form, nonce_form, change, kind, has_parameters, encoding] = some_or_return!(input.bytes());
  let mut der = Der::new(some_or_return!(input.bytes()));
  let mutation = some_or_return!(input.bit_mutation());
  let seed: [u8; 32] = some_or_return!(input.bytes());
  let (message, noise) = some_or_return!(input.split_rest());

  let hash = |parts: [&[u8]; 3]| Sha512::digest(parts.concat()).into();
  let mut secret = ExpandedSecretKey::from_bytes(&hash([&seed, &[], &[]]));
  let mut nonce = expanded(&hash([&secret.hash_prefix, message, &[]]));
  let mut public = point(public_form, &mut secret);
  let nonce_point = point(nonce_form, &mut nonce);
  let challenge = expanded(&hash([&nonce_point, &public, message]));
  let mut scalar = (nonce.scalar + challenge.scalar * secret.scalar).to_bytes();

  let mut message = message.to_vec();
  if change % 5 == 1 {
    // The same scalar above the group order.
    let mut carry = false;
    for (digit, order) in scalar.iter_mut().zip(GROUP_ORDER.map(u64::to_le_bytes).as_flattened()) {
      (*digit, carry) = digit.carrying_add(*order, carry);
    }
  }
  let mut signature = [nonce_point, scalar];
  match change % 5 {
    2 => mutation.change(kind, noise, signature.as_flattened_mut()),
    3 => mutation.change(kind, noise, &mut public),
    4 => mutation.change_any(kind, noise, &mut message),
    _ => {}
  }
  let signature = signature.as_flattened().try_into().expect("the parts have 32 bytes");

  let oracle = VerifyingKey::from_bytes(&public).ok();
  let expected = oracle.is_some_and(|key| key.verify_strict(&message, &Signature::from_bytes(signature)).is_ok());
  let result = Ed25519PublicKey::from_bytes(public).verify(&message, &Ed25519Signature::from_bytes(*signature));
  assert_eq!(
    result.is_ok(),
    expected,
    "public key {public:02x?}, signature {signature:02x?}"
  );

  let mut public = public.to_vec();
  mutation.change_any(kind, noise, &mut public);
  let algorithm = match has_parameters % 2 {
    0 => der.algorithm(ALGORITHM_OID.as_bytes(), &[]),
    _ => der.algorithm_with_null(ALGORITHM_OID.as_bytes()),
  };
  let mut spki = der.spki(&algorithm, &public);
  mutation.change_any(encoding, noise, &mut spki);
  for der in [&spki[..], noise] {
    let oracle = PublicKeyBytes::from_public_key_der(der).ok().map(|key| key.to_bytes());
    let ours = Ed25519PublicKey::from_spki_der(der).ok();
    assert_eq!(ours.map(|key| key.to_bytes()), oracle, "SPKI {der:02x?}");
    assert!(
      ours.is_none_or(|key| key.to_spki_der() == der),
      "SPKI has one form for each key"
    );
  }
}

const GROUP_ORDER: [u64; 4] = [0x5812_631a_5cf5_d3ed, 0x14de_f9de_a2f7_9cd6, 0, 0x1000_0000_0000_0000];

/// The y-coordinates of the points of small order. The last two are not canonical.
const SMALL_ORDER: [[u64; 4]; 7] = [
  [0; 4],
  [1, 0, 0, 0],
  [
    0xb027_b2c2_8f95_e826,
    0xf098_eff2_89f4_c345,
    0x3933_c6d3_05ac_dfd5,
    0x05fc_536d_8802_38b1,
  ],
  [
    0x4fd8_4d3d_706a_17c7,
    0x0f67_100d_760b_3cba,
    0xc6cc_392c_fa53_202a,
    0x7a03_ac92_77fd_c74e,
  ],
  [u64::MAX - 19, u64::MAX, u64::MAX, u64::MAX >> 1],
  [u64::MAX - 18, u64::MAX, u64::MAX, u64::MAX >> 1],
  [u64::MAX - 17, u64::MAX, u64::MAX, u64::MAX >> 1],
];

/// The base point times the scalar of `key`, or this point plus the point of order two, or a point of small order. The
/// last form sets the scalar to zero, because the check equation without the cofactor can hold only then.
fn point(form: u8, key: &mut ExpandedSecretKey) -> [u8; 32] {
  let mut point = VerifyingKey::from(&*key).to_bytes();
  match form % 4 {
    1 => {
      // Both coordinates change their sign: p - y is !y - 18, and the inversion also flips the bit for x.
      let mut borrow = 18;
      for byte in &mut point {
        let (difference, is_below) = (!*byte).overflowing_sub(borrow);
        *byte = difference;
        borrow = u8::from(is_below);
      }
    }
    2 => {
      key.scalar = 0u8.into();
      let coordinate = SMALL_ORDER[usize::from(form / 4 % 7)].map(u64::to_le_bytes);
      point.copy_from_slice(coordinate.as_flattened());
      point[31] |= (form / 28) << 7;
    }
    _ => {}
  }
  point
}

/// A key with these little-endian digits as its scalar.
fn expanded(digits: &[u8; 64]) -> ExpandedSecretKey {
  ExpandedSecretKey {
    scalar: reduce(digits),
    hash_prefix: [0; 32],
  }
}

/// The scalar of the oracle with these little-endian digits.
#[expect(clippy::arithmetic_side_effects, reason = "the operators of a scalar are modular")]
fn reduce<S: Copy + From<u64> + Add<Output = S> + Mul<Output = S>>(digits: &[u8; 64]) -> S {
  let shift = S::from(1 << 32) * S::from(1 << 32);
  let words = digits.as_chunks().0.iter().rev();
  words.fold(S::from(0), |sum, word| sum * shift + S::from(u64::from_le_bytes(*word)))
}
