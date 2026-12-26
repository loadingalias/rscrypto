use rsa::{
  pkcs1::{self, RsaPublicKeyRef},
  pkcs8::{
    AlgorithmIdentifierRef, ObjectIdentifier, SubjectPublicKeyInfoRef,
    der::{
      self, Decode as _, Reader as _, Tag, TagMode, TagNumber, Tagged as _,
      asn1::{AnyRef, BitStringRef},
    },
  },
};
use rscrypto::{RsaJwtAlgorithm, RsaSignatureProfile, RsaX509PublicKey, RsaX509PublicKeyAlgorithm};
use rscrypto_fuzz::{Der, FuzzInput, RsaPolicy, rsa_key, rsa_profile, some_or_return};

const MGF1: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.8");
const PSS: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.10");
const PKCS1V15: [ObjectIdentifier; 4] = [
  ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.11"),
  ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.12"),
  ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.13"),
  // SHA-1
  ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.5"),
];
const HASHES: [ObjectIdentifier; 4] = [
  ObjectIdentifier::new_unwrap("2.16.840.1.101.3.4.2.1"),
  ObjectIdentifier::new_unwrap("2.16.840.1.101.3.4.2.2"),
  ObjectIdentifier::new_unwrap("2.16.840.1.101.3.4.2.3"),
  // SHA-1
  ObjectIdentifier::new_unwrap("1.3.14.3.2.26"),
];

/// Sign a certificate with fields from the input and up to two changes. The oracle reads each structure again, and
/// judges the signature.
pub(super) fn run(data: &[u8]) {
  let mut input = FuzzInput::new(data);
  let [key, form, changed] = some_or_return!(input.bytes());
  let (signature_fields, key_fields) = (some_or_return!(input.bytes()), some_or_return!(input.bytes()));
  let scheme = u16::from_be_bytes(some_or_return!(input.bytes()));
  let cose = i64::from(i16::from_be_bytes(some_or_return!(input.bytes())));
  let [pinned, header] = some_or_return!(input.bytes());
  let mut der = Der::new(some_or_return!(input.bytes()));
  let mutation = some_or_return!(input.bit_mutation());
  let rest = input.rest();
  let change = |bytes: &[u8]| {
    let mut bytes = bytes.to_vec();
    mutation.change_any(changed, rest, &mut bytes);
    bytes
  };
  let key = rsa_key(key);

  let algorithm = algorithm_identifier(&mut der, form % 2 == 0, signature_fields);
  for der in [&algorithm, &change(&algorithm), rest] {
    let expected = read_signature_algorithm(der).map(|(hash, salt_len)| rsa_profile(hash, salt_len));
    assert_eq!(
      RsaSignatureProfile::from_x509_signature_algorithm_der(der).ok(),
      expected,
      "{der:02x?}"
    );
  }

  let key_algorithm = match form / 2 % 3 {
    0 => der.algorithm_with_null(pkcs1::ALGORITHM_OID.as_bytes()),
    1 => der.algorithm(PSS.as_bytes(), &[]),
    _ => algorithm_identifier(&mut der, true, key_fields),
  };
  let info = der.spki(&key_algorithm, &key.public.to_pkcs1_der());
  import(&change(&info));
  import(rest);
  let (ours, restriction) = some_or_return!(import(&info));

  let version = der.integer(&[2]);
  let version = der.element(0xa0, &[&version]);
  let serial = der.integer(&rest[..rest.len().min(20)]);
  // Both algorithms of a certificate must be equal.
  let inner = if form / 6 % 2 == 0 { &algorithm } else { &key_algorithm };
  let signed = der.element(0x30, &[&version, &serial, inner, rest]);
  // A certificate without a supported algorithm has the signature of a supported one.
  let (hash, salt_len) = read_signature_algorithm(&algorithm).unwrap_or((0, None));
  let salt = salt_len.map(|len| vec![0x5a; len]);
  let encoded = key.encode(hash, salt.as_deref(), &signed);
  let signature = encoded
    .and_then(|encoded| key.raw_private(&encoded))
    .unwrap_or_else(|| vec![0; key.modulus_len()]);
  let bits = der.element(0x03, &[&[0], &signature]);
  let certificate = der.element(0x30, &[&signed, &algorithm, &bits]);
  let mut scratch = ours.public_key().public_scratch();
  let judge = |algorithm: &[u8], signed: &[u8], signature: &[u8]| {
    read_signature_algorithm(algorithm).is_some_and(|(hash, salt_len)| {
      restriction.permits(hash, salt_len) && key.verify(hash, salt_len, signed, signature)
    })
  };
  for der in [&certificate, &change(&certificate), rest] {
    let expected =
      read_certificate(der).is_some_and(|(signed, algorithm, signature)| judge(algorithm, signed, signature));
    let results = [
      ours.verify_x509_certificate_signature_der(der),
      ours.verify_x509_certificate_signature_der_with_scratch(der, &mut scratch),
    ];
    assert_eq!(
      results.map(|result| result.is_ok()),
      [expected; 2],
      "certificate {der:02x?}"
    );
  }
  for der in [&algorithm, &change(&algorithm), rest] {
    let results = [
      ours.verify_signature_from_x509_algorithm_der(der, &signed, &signature),
      ours.verify_signature_from_x509_algorithm_der_with_scratch(der, &signed, &signature, &mut scratch),
    ];
    let expected = judge(der, &signed, &signature);
    assert_eq!(
      results.map(|result| result.is_ok()),
      [expected; 2],
      "algorithm {der:02x?}"
    );
  }

  // The names of the algorithm in TLS, COSE, and JWT are not part of the signed message. The input also selects the
  // name and the profile that a receiver expects.
  let valid = |names: &Names| key.verify(names.hash, names.salt_len, &signed, &signature);
  let select = |index: u8| &NAMES[usize::from(index).rem_euclid(NAMES.len())];
  let (pinned, local) = (select(pinned), select(header));
  let profile = rsa_profile(local.hash, local.salt_len);
  let is_consistent = pinned.cose == local.cose;

  let is_pss_key = usize::from(!matches!(restriction, Restriction::None));
  let names = NAMES.iter().find(|names| names.tls[is_pss_key] == scheme);
  let names = names.filter(|names| restriction.permits(names.hash, names.salt_len) && valid(names));
  let expected = pinned.tls[is_pss_key];
  let is_expected = is_consistent && expected == scheme;
  let results = [
    ours.verify_tls_certificate_signature_scheme(scheme, &signed, &signature),
    ours.verify_tls_certificate_signature_scheme_with_scratch(scheme, &signed, &signature, &mut scratch),
  ];
  let verdict = names.is_some();
  assert_eq!(
    results.map(|result| result.is_ok()),
    [verdict; 2],
    "TLS certificate scheme {scheme:#06x}"
  );
  let results = [
    ours.verify_expected_tls_certificate_signature_scheme(expected, scheme, profile, &signed, &signature),
    ours.verify_expected_tls_certificate_signature_scheme_with_scratch(
      expected,
      scheme,
      profile,
      &signed,
      &signature,
      &mut scratch,
    ),
  ];
  let verdict = is_expected && names.is_some();
  assert_eq!(
    results.map(|result| result.is_ok()),
    [verdict; 2],
    "expected TLS certificate scheme {expected:#06x}"
  );
  let names = names.filter(|names| names.salt_len.is_some());
  let results = [
    ours.verify_tls13_signature_scheme(scheme, &signed, &signature),
    ours.verify_tls13_signature_scheme_with_scratch(scheme, &signed, &signature, &mut scratch),
  ];
  let verdict = names.is_some();
  assert_eq!(
    results.map(|result| result.is_ok()),
    [verdict; 2],
    "TLS 1.3 scheme {scheme:#06x}"
  );
  let results = [
    ours.verify_expected_tls13_signature_scheme(expected, scheme, profile, &signed, &signature),
    ours.verify_expected_tls13_signature_scheme_with_scratch(
      expected,
      scheme,
      profile,
      &signed,
      &signature,
      &mut scratch,
    ),
  ];
  let verdict = is_expected && names.is_some();
  assert_eq!(
    results.map(|result| result.is_ok()),
    [verdict; 2],
    "expected TLS 1.3 scheme {expected:#06x}"
  );

  let ours = ours.public_key();
  let names = NAMES.iter().find(|names| names.cose == cose);
  let results = [
    ours.verify_cose_algorithm_id(cose, &signed, &signature),
    ours.verify_cose_algorithm_id_with_scratch(cose, &signed, &signature, &mut scratch),
  ];
  let verdict = names.is_some_and(valid);
  assert_eq!(
    results.map(|result| result.is_ok()),
    [verdict; 2],
    "COSE algorithm {cose}"
  );
  let results = [
    ours.verify_expected_cose_algorithm_id(pinned.cose, cose, profile, &signed, &signature),
    ours.verify_expected_cose_algorithm_id_with_scratch(pinned.cose, cose, profile, &signed, &signature, &mut scratch),
  ];
  let verdict = is_consistent && pinned.cose == cose && valid(pinned);
  assert_eq!(
    results.map(|result| result.is_ok()),
    [verdict; 2],
    "expected COSE algorithm {}",
    pinned.cose
  );
  let header = NAMES
    .get(usize::from(header))
    .map_or_else(|| String::from_utf8_lossy(rest), |names| names.jwt.into());
  let verifier = ours.jwt_verifier(pinned.algorithm);
  let results = [
    verifier.verify(&header, &signed, &signature),
    verifier.verify_with_scratch(&header, &signed, &signature, &mut scratch),
  ];
  let verdict = header == pinned.jwt && valid(pinned);
  assert_eq!(
    results.map(|result| result.is_ok()),
    [verdict; 2],
    "JWT header {header:?}"
  );
}

/// One algorithm in TLS (RFC 8446 section 4.2.3), COSE (RFC 8230 and RFC 8812), and JWT (RFC 7518 section 3.1).
struct Names {
  hash: usize,
  salt_len: Option<usize>,
  /// The schemes for an `rsaEncryption` key and for an `id-RSASSA-PSS` key.
  tls: [u16; 2],
  cose: i64,
  jwt: &'static str,
  algorithm: RsaJwtAlgorithm,
}

#[rustfmt::skip]
const NAMES: [Names; 6] = [
  Names { hash: 0, salt_len: None, tls: [0x0401; 2], cose: -257, jwt: "RS256", algorithm: RsaJwtAlgorithm::Rs256 },
  Names { hash: 1, salt_len: None, tls: [0x0501; 2], cose: -258, jwt: "RS384", algorithm: RsaJwtAlgorithm::Rs384 },
  Names { hash: 2, salt_len: None, tls: [0x0601; 2], cose: -259, jwt: "RS512", algorithm: RsaJwtAlgorithm::Rs512 },
  Names { hash: 0, salt_len: Some(32), tls: [0x0804, 0x0809], cose: -37, jwt: "PS256", algorithm: RsaJwtAlgorithm::Ps256 },
  Names { hash: 1, salt_len: Some(48), tls: [0x0805, 0x080a], cose: -38, jwt: "PS384", algorithm: RsaJwtAlgorithm::Ps384 },
  Names { hash: 2, salt_len: Some(64), tls: [0x0806, 0x080b], cose: -39, jwt: "PS512", algorithm: RsaJwtAlgorithm::Ps512 },
];

/// The signatures that the algorithm of a key permits (RFC 4055 sections 1.2 and 3.3).
enum Restriction {
  None,
  Pss,
  /// One hash, and the smallest salt length.
  PssParameters(usize, usize),
}

impl Restriction {
  fn permits(&self, hash: usize, salt_len: Option<usize>) -> bool {
    match *self {
      Self::None => true,
      Self::Pss => salt_len.is_some(),
      Self::PssParameters(required, minimum) => salt_len.is_some_and(|len| hash == required && len >= minimum),
    }
  }
}

/// A signature algorithm with fields from the input. Each bit of `absent` leaves out one optional element.
fn algorithm_identifier(der: &mut Der, is_pss: bool, fields: [u8; 6]) -> Vec<u8> {
  let [hash, mask_hash, salt_len @ .., trailer, absent] = fields;
  let is_present = |bit: u8| absent >> bit & 1 == 0;
  let [hash, mask_hash] = [hash, mask_hash].map(|hash| usize::from(hash % 4));
  if !is_pss {
    let null = if is_present(0) {
      der.element(0x05, &[])
    } else {
      Vec::new()
    };
    return der.algorithm(PKCS1V15[hash].as_bytes(), &null);
  }
  let [digest, mask] = [(hash, 0), (mask_hash, 1)].map(|(hash, bit)| {
    let null = if is_present(bit) {
      der.element(0x05, &[])
    } else {
      Vec::new()
    };
    der.algorithm(HASHES[hash].as_bytes(), &null)
  });
  let mask = der.algorithm(MGF1.as_bytes(), &mask);
  let salt_len = der.integer(&salt_len);
  let trailer = der.integer(&[trailer]);
  let mut parameters = Vec::new();
  for (field, tag) in [digest, mask, salt_len, trailer].iter().zip(0xa0..) {
    if is_present(tag & 3 | 4) {
      parameters.extend(der.element(tag, &[field]));
    }
  }
  let parameters = der.element(0x30, &[&parameters]);
  der.algorithm(PSS.as_bytes(), &parameters)
}

/// The index of a supported hash. The parameters are NULL or absent (RFC 4055 section 2.1).
fn read_hash(algorithm: AlgorithmIdentifierRef<'_>, identifiers: &[ObjectIdentifier; 4]) -> Option<usize> {
  let is_plain = algorithm.parameters.is_none_or(AnyRef::is_null);
  identifiers[..3]
    .iter()
    .position(|oid| *oid == algorithm.oid && is_plain)
}

/// The hash and the salt length of RSASSA-PSS-params (RFC 8017 appendix A.2.3). SHA-1, the default, is not supported.
fn read_pss_parameters(parameters: AnyRef<'_>) -> Option<(usize, usize)> {
  let explicit = TagMode::Explicit;
  let fields = parameters.sequence(|fields| {
    let digest = fields.context_specific::<AlgorithmIdentifierRef<'_>>(TagNumber(0), explicit)?;
    let mask = fields.context_specific::<AlgorithmIdentifierRef<'_>>(TagNumber(1), explicit)?;
    let salt_len = fields.context_specific::<u64>(TagNumber(2), explicit)?;
    let trailer = fields.context_specific::<u64>(TagNumber(3), explicit)?;
    Ok::<_, der::Error>((digest, mask, salt_len.unwrap_or(20), trailer.unwrap_or(1)))
  });
  let (digest, mask, salt_len, trailer) = fields.ok()?;
  let mask = mask.filter(|mask| mask.oid == MGF1)?.parameters?.decode_as().ok()?;
  let hash = read_hash(digest?, &HASHES)?;
  let is_supported = read_hash(mask, &HASHES) == Some(hash) && trailer == 1;
  is_supported.then_some((hash, usize::try_from(salt_len).ok()?))
}

/// The hash of a signature algorithm, and the salt length of RSASSA-PSS.
fn read_signature_algorithm(der: &[u8]) -> Option<(usize, Option<usize>)> {
  let algorithm = AlgorithmIdentifierRef::from_der(der).ok()?;
  if algorithm.oid == PSS {
    let (hash, salt_len) = read_pss_parameters(algorithm.parameters?)?;
    return Some((hash, Some(salt_len)));
  }
  Some((read_hash(algorithm, &PKCS1V15)?, None))
}

/// The signed part, the algorithm, and the signature of a certificate (RFC 5280 section 4.1). Both algorithms are equal.
/// Neither reader examines the version, the serial number, or the fields after the algorithm.
fn read_certificate(der: &[u8]) -> Option<(&[u8], &[u8], &[u8])> {
  let fields = AnyRef::from_der(der)
    .ok()?
    .sequence(|fields| Ok::<_, der::Error>((fields.tlv_bytes()?, fields.tlv_bytes()?, BitStringRef::decode(fields)?)));
  let (signed, algorithm, signature) = fields.ok()?;
  let inner = AnyRef::from_der(signed).ok()?.sequence(|fields| {
    if fields.peek_byte() == Some(0xa0) {
      fields.tlv_bytes()?;
    }
    AnyRef::decode(fields)?.tag().assert_eq(Tag::Integer)?;
    let algorithm = fields.tlv_bytes()?;
    fields.drain(fields.remaining_len())?;
    Ok::<_, der::Error>(algorithm)
  });
  (inner.ok()? == algorithm).then_some((signed, algorithm, signature.as_bytes()?))
}

/// Import a public key, and give the restriction that the oracle reads.
fn import(der: &[u8]) -> Option<(RsaX509PublicKey, Restriction)> {
  let policy = RsaPolicy::new(0);
  let ours = RsaX509PublicKey::from_spki_der_with_policy(der, &policy.ours).ok();
  let restriction = read_public_key(&policy, der);
  let expected = restriction.as_ref().map(|restriction| match *restriction {
    Restriction::None => RsaX509PublicKeyAlgorithm::RsaEncryption,
    Restriction::Pss => RsaX509PublicKeyAlgorithm::RsaPss,
    Restriction::PssParameters(hash, salt_len) => {
      let (profile, minimum_salt_len) = rsa_profile(hash, Some(salt_len)).pss_parts().expect("a profile of PSS");
      RsaX509PublicKeyAlgorithm::RsaPssRestricted {
        profile,
        minimum_salt_len,
      }
    }
  });
  assert_eq!(
    ours.as_ref().map(RsaX509PublicKey::key_algorithm),
    expected,
    "key {der:02x?}"
  );
  ours.zip(restriction)
}

fn read_public_key(policy: &RsaPolicy, der: &[u8]) -> Option<Restriction> {
  let info = SubjectPublicKeyInfoRef::from_der(der).ok()?;
  let key = RsaPublicKeyRef::from_der(info.subject_public_key.as_bytes()?).ok()?;
  let restriction = match info.algorithm.parameters {
    Some(parameters) if info.algorithm.oid == PSS => {
      let (hash, salt_len) = read_pss_parameters(parameters)?;
      Restriction::PssParameters(hash, salt_len)
    }
    None if info.algorithm.oid == PSS => Restriction::Pss,
    Some(parameters) if info.algorithm.oid == pkcs1::ALGORITHM_OID && parameters.is_null() => Restriction::None,
    _ => return None,
  };
  policy
    .permits(key.modulus.as_bytes(), key.public_exponent.as_bytes())
    .then_some(restriction)
}
