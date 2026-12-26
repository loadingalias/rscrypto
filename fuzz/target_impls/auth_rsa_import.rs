use rsa::{
  BoxedUint, Pkcs1v15Sign, PrivateKey,
  pkcs1::{self, EncodeRsaPrivateKey as _, RsaPrivateKeyRef, UintRef},
  pkcs8::{EncodePrivateKey as _, PrivateKeyInfoRef, der::Decode as _},
  sha2::{Digest as _, Sha256},
  traits::{PrivateKeyParts as _, PublicKeyParts as _},
};
use rscrypto::{RsaKeyError, RsaPkcs1v15Profile, RsaPrivateKey, RsaPrivateKeyParts, SecretVec};
use rscrypto_fuzz::{Der, FuzzInput, RsaPolicy, odd_number, rsa_key, some_or_return};

/// The numbers of PKCS #1: `n`, `e`, `d`, `p`, `q`, `d mod (p - 1)`, `d mod (q - 1)`, and the inverse of `q`.
type Numbers = [Vec<u8>; 8];

/// The oracle judges a private key whose numbers and encoding have up to three changes, and bytes of the input.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [key, policy, form, number, kind, encoding] = some_or_return!(input.bytes());
  let policy = RsaPolicy::new(policy);
  let mut der = Der::new(some_or_return!(input.bytes()));
  let mutation = some_or_return!(input.bit_mutation());
  let rest = input.rest();

  let genuine = &rsa_key(key).oracle;
  let other = other_form(genuine, form, rest);
  let has_composite_factor = form % 8 == COMPOSITE_FACTOR && other.is_some();
  let number = usize::from(number % 8);
  let mut numbers = numbers(other.as_ref().unwrap_or(genuine), form, number);
  mutation.change_any(kind, rest, &mut numbers[number]);
  let judge = |der: &[u8]| judge(&policy, der).filter(|_| !has_composite_factor);

  let (mut pkcs1, mut pkcs8) = encode(&mut der, &numbers);
  mutation.change_any(encoding, rest, &mut pkcs1);
  mutation.change_any(encoding, rest, &mut pkcs8);
  for der in [&pkcs1, &pkcs8, rest] {
    let ours = RsaPrivateKey::from_pkcs1_der_with_policy(der, &policy.ours);
    assert_import(judge(der), ours, der, RsaPrivateKey::to_pkcs1_der);
    let oracle = PrivateKeyInfoRef::from_der(der)
      .ok()
      .and_then(|info| judge(info.private_key.as_bytes()));
    let oracle = oracle.filter(|key| key.to_pkcs8_der().is_ok_and(|encoded| encoded.as_bytes() == der));
    let ours = RsaPrivateKey::from_pkcs8_der_with_policy(der, &policy.ours);
    assert_import(oracle, ours, der, RsaPrivateKey::to_pkcs8_der);
  }

  // Components have no leading zeros. The public exponent is an integer.
  let (der, _) = encode(&mut Der::valid(), &numbers);
  let [
    modulus,
    exponent,
    private_exponent,
    prime_p,
    prime_q,
    exponent_p,
    exponent_q,
    coefficient,
  ] = &numbers;
  let canonical = numbers
    .iter()
    .all(|number| number.first().is_some_and(|byte| *byte != 0));
  let mut digits = exponent.iter();
  let exponent = digits.try_fold(0u64, |value, digit| {
    value.checked_mul(256)?.checked_add(u64::from(*digit))
  });
  if let Some(public_exponent) = exponent.filter(|_| canonical) {
    let parts = RsaPrivateKeyParts {
      modulus,
      public_exponent,
      private_exponent,
      prime_p,
      prime_q,
      exponent_p,
      exponent_q,
      coefficient,
    };
    let ours = RsaPrivateKey::from_components_with_policy(parts, &policy.ours);
    assert_import(judge(&der), ours, &der, RsaPrivateKey::to_pkcs1_der);
  }
}

/// Two forms that eight more change for the other factor.
const COMPOSITE_FACTOR: u8 = 1;
const HALF_RIGHT_EXPONENT: u8 = 7;
const NOT_REDUCED: u8 = 8;

/// Another key with the factors of `key`, or a key with one composite factor. The oracle does not examine primality.
fn other_form(key: &PrivateKey, form: u8, input: &[u8]) -> Option<PrivateKey> {
  let [p, q] = [&key.primes()[0], &key.primes()[1]].map(|prime| prime.as_ref().clone());
  let (n, e, d) = (key.n().as_ref().clone(), key.e().clone(), key.d().clone());
  let other = match form % 8 {
    COMPOSITE_FACTOR => {
      let (left, right) = input.split_at(input.len() / 2);
      let [left, right] = [left, right].map(|input| {
        // The product has the full length, because the first two bits of each half are set.
        let mut half = odd_number(p.bit_width() as usize / 2, input);
        half[0] |= half[0] >> 1;
        BoxedUint::from_be_slice(&half, p.bits_precision()).expect("a half is shorter than a factor")
      });
      let product = left.wrapping_mul(&right);
      if form / 8 % 2 == 0 {
        PrivateKey::from_p_q(product, q, e)
      } else {
        PrivateKey::from_p_q(p, product, e)
      }
    }
    2 => PrivateKey::from_components(n, e, d, vec![q, p]),
    // The private exponent modulo Euler's function, which is above the least common multiple.
    3 => PrivateKey::from_primes(vec![p, q], e),
    4 => PrivateKey::from_p_q(p, q, BoxedUint::from(3u64)),
    5 => PrivateKey::from_p_q(p, q, BoxedUint::from(17u64)),
    6 => {
      let bytes = input.first_chunk().copied().unwrap_or_default();
      PrivateKey::from_p_q(p, q, BoxedUint::from(u64::from(u32::from_be_bytes(bytes) | 1)))
    }
    _ => return None,
  };
  other.ok()
}

/// The numbers of a key. One form has a private exponent that is wrong for one factor, and the remainders agree with
/// this exponent. Another form adds its modulus to one number.
fn numbers(key: &PrivateKey, form: u8, number: usize) -> Numbers {
  let [p, q] = [&key.primes()[0], &key.primes()[1]].map(|prime| prime.as_ref());
  let [p_order, q_order] = [p, q].map(|prime| prime.wrapping_sub(BoxedUint::one()));
  let d = if form % 8 == HALF_RIGHT_EXPONENT {
    key
      .d()
      .wrapping_add(if form / 8 % 2 == 0 { &p_order } else { &q_order })
  } else {
    key.d().clone()
  };
  let [dp, dq] = [&p_order, &q_order].map(|order| d.rem(order.as_nz_vartime().expect("a factor is above one")));
  let coefficient = key.crt_coefficient().expect("the factors are different");
  let modulus = match number {
    // The product of the two orders.
    2 => key.n().wrapping_sub(p).wrapping_sub(&q_order),
    5 => p_order,
    6 => q_order,
    7 => p.clone(),
    _ => BoxedUint::zero(),
  };
  let mut numbers = [
    key.n().as_ref().clone(),
    key.e().clone(),
    d,
    p.clone(),
    q.clone(),
    dp,
    dq,
    coefficient,
  ];
  if form % 16 == NOT_REDUCED {
    numbers[number] = numbers[number].concatenating_add(&modulus);
  }
  numbers.map(|number| number.to_be_bytes_trimmed_vartime().into_vec())
}

/// The PKCS #1 and PKCS #8 encodings of a key.
fn encode(der: &mut Der, numbers: &Numbers) -> (Vec<u8>, Vec<u8>) {
  let version = der.integer(&[0]);
  let integers = numbers.each_ref().map(|number| der.integer(number)).concat();
  let pkcs1 = der.element(0x30, &[&version, &integers]);
  let algorithm = der.algorithm_with_null(pkcs1::ALGORITHM_OID.as_bytes());
  let pkcs8 = der.pkcs8(&algorithm, &pkcs1, None);
  (pkcs1, pkcs8)
}

/// The key that a strict PKCS #1 encoding gives under the policy, if both factors have half the modulus length and the
/// private exponent is below the modulus (RFC 8017 section 3.2).
fn judge(policy: &RsaPolicy, der: &[u8]) -> Option<PrivateKey> {
  let parts = RsaPrivateKeyRef::from_der(der).ok()?;
  let (modulus, exponent) = (parts.modulus.as_bytes(), parts.public_exponent.as_bytes());
  if !policy.permits(modulus, exponent) {
    return None;
  }
  let bits = u32::try_from(modulus.len().strict_mul(8)).ok()?;
  let number = |part: UintRef<'_>| BoxedUint::from_be_slice(part.as_bytes(), bits).ok();
  let primes = vec![number(parts.prime1)?, number(parts.prime2)?];
  let [n, e, d] = [parts.modulus, parts.public_exponent, parts.private_exponent].map(number);
  let key = PrivateKey::from_components_with_large_exponent(n?, e?, d?, primes).ok()?;
  let half = key.n().bit_width().div_ceil(2);
  let is_canonical = key.to_pkcs1_der().is_ok_and(|encoded| encoded.as_bytes() == der);
  let is_reduced = key.d() < key.n().as_ref();
  (is_canonical && is_reduced && key.primes().iter().all(|prime| prime.bit_width() == half)).then_some(key)
}

fn assert_import(
  oracle: Option<PrivateKey>,
  ours: Result<RsaPrivateKey, RsaKeyError>,
  der: &[u8],
  encode: fn(&RsaPrivateKey) -> SecretVec,
) {
  assert_eq!(ours.is_ok(), oracle.is_some(), "import of {der:02x?}: {:?}", ours.err());
  if let (Ok(ours), Some(oracle)) = (ours, oracle) {
    assert_eq!(encode(&ours).as_bytes(), der, "DER has one form for each key");
    let mut signature = vec![0; ours.signature_len()];
    ours
      .sign_pkcs1v15(RsaPkcs1v15Profile::Sha256, der, &mut signature)
      .expect("the operating system has entropy");
    let verdict = oracle
      .to_public_key()
      .verify(Pkcs1v15Sign::new::<Sha256>(), &Sha256::digest(der), &signature);
    assert_eq!(verdict, Ok(()), "signature of an imported key");
  }
}
