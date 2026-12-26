use ml_dsa::pkcs8::{
  PrivateKeyInfoRef,
  der::{Decode as _, Encode as _},
  spki::{AlgorithmIdentifierRef, SubjectPublicKeyInfoRef},
};

/// The key in a `SubjectPublicKeyInfo` for `oid` without parameters.
fn read_public_key<'a>(oid: &[u8], der: &'a [u8]) -> Option<&'a [u8]> {
  let info = SubjectPublicKeyInfoRef::from_der(der).ok()?;
  info
    .subject_public_key
    .as_bytes()
    .filter(|_| is_algorithm(oid, info.algorithm))
}

/// The private key in a PKCS #8 key for `oid` without parameters and attributes. `is_own` judges the public key of
/// version 2.
fn read_private_key<'a>(oid: &[u8], der: &'a [u8], is_own: impl FnOnce(&[u8], &[u8]) -> bool) -> Option<&'a [u8]> {
  let info = PrivateKeyInfoRef::from_der(der).ok()?;
  let key = info.private_key.as_bytes();
  let is_canonical = info.to_der().is_ok_and(|encoded| encoded == der);
  let has_own_public = match info.public_key {
    None => true,
    Some(public) => public.as_bytes().is_some_and(|public| is_own(key, public)),
  };
  (is_algorithm(oid, info.algorithm) && is_canonical && has_own_public).then_some(key)
}

fn is_algorithm(oid: &[u8], algorithm: AlgorithmIdentifierRef<'_>) -> bool {
  algorithm.oid.as_bytes() == oid && algorithm.parameters.is_none()
}
