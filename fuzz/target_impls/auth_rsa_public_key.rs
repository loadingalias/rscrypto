use core::iter;

use rsa::{
  BoxedUint,
  pkcs1::{self, RsaPublicKeyRef},
  pkcs8::{SubjectPublicKeyInfoRef, der::Decode as _},
};
use rscrypto::{RsaKeyError, RsaPublicKey};
use rscrypto_fuzz::{Der, FuzzInput, RsaPolicy, odd_number, raw_public, some_or_return};

/// The oracle parses each encoding: a key from the input with up to two changes, and bytes of the input.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [policy, kind] = some_or_return!(input.bytes());
  let policy = RsaPolicy::new(policy);
  let bits = usize::from(u16::from_le_bytes(some_or_return!(input.bytes())) % 8200);
  let exponent: [u8; 9] = some_or_return!(input.bytes());
  let mut der = Der::new(some_or_return!(input.bytes()));
  let mutation = some_or_return!(input.bit_mutation());
  let rest = input.rest();

  let modulus = odd_number(bits, rest);
  let integers = [der.integer(&modulus), der.integer(&exponent)].concat();
  let mut pkcs1 = der.element(0x30, &[&integers]);
  let algorithm = der.algorithm_with_null(pkcs1::ALGORITHM_OID.as_bytes());
  let mut spki = der.spki(&algorithm, &pkcs1);
  mutation.change_any(kind, rest, &mut pkcs1);
  mutation.change_any(kind, rest, &mut spki);
  for der in [&pkcs1, &spki, rest] {
    import(&policy, der);
  }

  // The change also gives numbers near the modulus, for the range check of the raw operation.
  let mut changed = modulus.clone();
  mutation.change_any(kind, rest, &mut changed);
  let [_, exponent @ ..] = exponent;
  for number in [&modulus, &changed] {
    let key = RsaPublicKey::from_modulus_exponent_with_policy(number, u64::from_be_bytes(exponent), &policy.ours);
    assert_eq!(key.is_ok(), policy.permits(number, &exponent), "import of components");
    if let Ok(key) = key {
      apply(&key, &changed);
      apply(
        &key,
        &rest
          .iter()
          .copied()
          .chain(iter::repeat(0))
          .take(number.len())
          .collect::<Vec<_>>(),
      );
    }
  }
}

/// Import `der` as each kind of public key.
fn import(policy: &RsaPolicy, der: &[u8]) {
  let pkcs1 = RsaPublicKeyRef::from_der(der).ok();
  let ours = RsaPublicKey::from_pkcs1_der_with_policy(der, &policy.ours);
  assert_import(policy, der, pkcs1, ours, RsaPublicKey::to_pkcs1_der);
  let spki = SubjectPublicKeyInfoRef::from_der(der)
    .ok()
    .filter(|spki| spki.algorithm == pkcs1::ALGORITHM_ID);
  let spki = spki.and_then(|spki| RsaPublicKeyRef::from_der(spki.subject_public_key.as_bytes()?).ok());
  let ours = RsaPublicKey::from_spki_der_with_policy(der, &policy.ours);
  assert_import(policy, der, spki, ours, RsaPublicKey::to_spki_der);
}

fn assert_import(
  policy: &RsaPolicy,
  der: &[u8],
  oracle: Option<RsaPublicKeyRef<'_>>,
  ours: Result<RsaPublicKey, RsaKeyError>,
  encode: fn(&RsaPublicKey) -> Vec<u8>,
) {
  let permits = |key: &RsaPublicKeyRef<'_>| policy.permits(key.modulus.as_bytes(), key.public_exponent.as_bytes());
  let oracle = oracle.filter(permits);
  assert_eq!(ours.is_ok(), oracle.is_some(), "import of {der:02x?}");
  if let (Ok(ours), Some(oracle)) = (ours, oracle) {
    assert_eq!(ours.modulus(), oracle.modulus.as_bytes());
    assert_eq!(encode(&ours), der, "DER has one form for each key");
  }
}

/// The raw operation accepts exactly the representatives below the modulus with its length.
fn apply(key: &RsaPublicKey, representative: &[u8]) {
  let modulus = key.modulus();
  let expected = (representative.len() == modulus.len() && representative < modulus).then(|| {
    let exponent = BoxedUint::from(key.public_exponent().as_u64());
    raw_public(
      &rsa::PublicKey::new_unchecked(BoxedUint::from_be_slice_vartime(modulus), exponent),
      representative,
    )
  });
  let verdict = expected.is_some();
  let expected = expected.unwrap_or_else(|| vec![0; modulus.len()]);
  let mut out = vec![0xa5; modulus.len()];
  assert_eq!(
    (key.public_operation(representative, &mut out).is_ok(), &out),
    (verdict, &expected)
  );
  out.fill(0xa5);
  let result = key.public_operation_with_scratch(representative, &mut out, &mut key.public_scratch());
  assert_eq!(
    (result.is_ok(), out),
    (verdict, expected),
    "operation with prepared scratch"
  );
}
