use super::*;
use alloc::{vec, vec::Vec};
use serde_json::Value;

fn hex(value: &Value) -> Vec<u8> {
  value
    .as_str()
    .expect("vector hex string")
    .as_bytes()
    .as_chunks::<2>()
    .0
    .iter()
    .map(|pair| u8::from_str_radix(core::str::from_utf8(pair).expect("ASCII hex"), 16).expect("hex byte"))
    .collect()
}

#[expect(clippy::panic, reason = "unknown pinned ACVP metadata is a broken fixture")]
fn vectors(name: &str) -> Value {
  let source = match name {
    "keyGen-prompt" => include_str!("../../../testdata/mldsa/acvp/keyGen-prompt.json"),
    "keyGen-expected" => include_str!("../../../testdata/mldsa/acvp/keyGen-expectedResults.json"),
    "sigGen-prompt" => include_str!("../../../testdata/mldsa/acvp/sigGen-prompt.json"),
    "sigGen-expected" => include_str!("../../../testdata/mldsa/acvp/sigGen-expectedResults.json"),
    "sigVer-prompt" => include_str!("../../../testdata/mldsa/acvp/sigVer-prompt.json"),
    "sigVer-expected" => include_str!("../../../testdata/mldsa/acvp/sigVer-expectedResults.json"),
    _ => panic!("unknown vector file"),
  };
  serde_json::from_str(source).expect("official vector JSON")
}

fn groups(value: &Value) -> &[Value] {
  value["testGroups"].as_array().expect("vector groups")
}
fn cases(value: &Value) -> &[Value] {
  value["tests"].as_array().expect("vector cases")
}

#[expect(clippy::panic, reason = "unknown pinned ACVP metadata is a broken fixture")]
fn params(group: &Value) -> Parameters {
  match group["parameterSet"].as_str().expect("parameter set") {
    "ML-DSA-44" => P44,
    "ML-DSA-65" => P65,
    "ML-DSA-87" => P87,
    _ => panic!("unrecognized parameter set"),
  }
}

macro_rules! with_parameters {
  ($p:expr, $function:ident ($($arg:expr),*)) => {
    match $p.k {
      4 => portable::$function::<4, 4>($($arg),*),
      6 => portable::$function::<6, 5>($($arg),*),
      8 => portable::$function::<8, 7>($($arg),*),
      _ => panic!("invalid test dimensions"),
    }
  };
}

#[expect(clippy::panic, reason = "unknown pinned ACVP metadata is a broken fixture")]
fn prehash(name: &str, message: &[u8]) -> (MlDsaPrehashAlgorithm, Vec<u8>) {
  use MlDsaPrehashAlgorithm as A;
  use digest::Digest as _;
  use tiny_keccak::Hasher as _;
  match name {
    "SHA2-224" => (A::Sha224, sha2::Sha224::digest(message).to_vec()),
    "SHA2-256" => (A::Sha256, sha2::Sha256::digest(message).to_vec()),
    "SHA2-384" => (A::Sha384, sha2::Sha384::digest(message).to_vec()),
    "SHA2-512" => (A::Sha512, sha2::Sha512::digest(message).to_vec()),
    "SHA2-512/224" => (A::Sha512_224, sha2::Sha512_224::digest(message).to_vec()),
    "SHA2-512/256" => (A::Sha512_256, sha2::Sha512_256::digest(message).to_vec()),
    "SHA3-224" => (A::Sha3_224, sha3::Sha3_224::digest(message).to_vec()),
    "SHA3-256" => (A::Sha3_256, sha3::Sha3_256::digest(message).to_vec()),
    "SHA3-384" => (A::Sha3_384, sha3::Sha3_384::digest(message).to_vec()),
    "SHA3-512" => (A::Sha3_512, sha3::Sha3_512::digest(message).to_vec()),
    "SHAKE-128" => {
      let mut hash = tiny_keccak::Shake::v128();
      hash.update(message);
      let mut out = vec![0; 32];
      hash.finalize(&mut out);
      (A::Shake128, out)
    }
    "SHAKE-256" => {
      let mut hash = tiny_keccak::Shake::v256();
      hash.update(message);
      let mut out = vec![0; 64];
      hash.finalize(&mut out);
      (A::Shake256, out)
    }
    _ => panic!("unrecognized ACVP prehash"),
  }
}

fn mu(group: &Value, case: &Value, tr: &[u8]) -> [u8; 64] {
  if group["externalMu"] == true {
    return hex(&case["mu"]).try_into().expect("64-byte mu");
  }
  let message = hex(&case["message"]);
  if group["signatureInterface"] == "internal" {
    let mut mu = [0; 64];
    sampling::hash(&[tr, &message], &mut mu);
    return mu;
  }
  let context = hex(&case["context"]);
  if group["preHash"] == "preHash" {
    let (algorithm, digest) = prehash(case["hashAlg"].as_str().expect("hash identifier"), &message);
    let prehash = MlDsaPrehash::new(algorithm, &digest).expect("valid digest");
    let mut mu = [0; 64];
    representative(tr, &[], &context, Some(prehash), &mut mu).expect("valid context");
    mu
  } else {
    let mut mu = [0; 64];
    representative(tr, &message, &context, None, &mut mu).expect("valid context");
    mu
  }
}

#[test]
fn acvp_key_generation_all_parameter_sets() {
  let prompt = vectors("keyGen-prompt");
  let expected = vectors("keyGen-expected");
  let mut count = 0usize;
  for group in groups(&prompt) {
    let p = params(group);
    let answers = groups(&expected)
      .iter()
      .find(|g| g["tgId"] == group["tgId"])
      .expect("matching group");
    for case in cases(group) {
      let answer = cases(answers)
        .iter()
        .find(|t| t["tcId"] == case["tcId"])
        .expect("matching case");
      let seed = hex(&case["seed"]).try_into().expect("32-byte seed");
      let expected_pk = hex(&answer["pk"]);
      let expected_sk = hex(&answer["sk"]);
      let mut pk = vec![0; expected_pk.len()];
      let mut sk = vec![0; expected_sk.len()];
      with_parameters!(p, keygen(&seed, p, &mut pk, &mut sk)).expect("key generation");
      assert!(pk == expected_pk, "public key mismatch: {}", case["tcId"]);
      assert!(sk == expected_sk, "secret key mismatch: {}", case["tcId"]);
      let mut recovered = vec![0; pk.len()];
      with_parameters!(p, validate_secret(&sk, p, &mut recovered)).expect("official key validation");
      assert!(recovered == expected_pk, "import public-key mismatch");
      count = count.strict_add(1);
    }
  }
  assert_eq!(count, 75);
}

/// FIPS 204 binds rho, tr, s1, s2, and t0 of an expanded secret key to each other, so validation
/// rejects a change to any of them. K is free.
#[test]
fn validation_rejects_each_changed_field() {
  for p in [P44, P65, P87] {
    let noise = p.eta_bits.strict_mul(32);
    let s2 = 128usize.strict_add(p.l.strict_mul(noise));
    let t0 = s2.strict_add(p.k.strict_mul(noise));
    let length = t0.strict_add(p.k.strict_mul(416));
    let mut public = vec![0; 32usize.strict_add(p.k.strict_mul(320))];
    let mut secret = vec![0; length];
    with_parameters!(p, keygen(&[7; 32], p, &mut public, &mut secret)).expect("key generation");
    let mut recovered = vec![0; public.len()];
    with_parameters!(p, validate_secret(&secret, p, &mut recovered)).expect("generated key");
    assert!(recovered == public, "recovered public key");
    // The first s2 coefficient set to another value in 0..=2η, and to 2η + 1.
    let mask = u8::try_from((1u32 << p.eta_bits).strict_sub(1)).expect("noise mask fits a byte");
    let first = secret[s2] & mask;
    let mut cases = Vec::new();
    for value in [
      u8::from(first == 0),
      u8::try_from(p.eta.strict_mul(2).strict_add(1)).expect("2η + 1 fits a byte"),
    ] {
      let mut changed = secret.clone();
      changed[s2] = (secret[s2] & !mask) | value;
      cases.push(changed);
    }
    // One bit of rho, tr, and the first and last bytes of s2 and t0.
    for (index, bit) in [
      (0, 1),
      (64, 1),
      (t0.strict_sub(1), 0x80),
      (t0, 1),
      (length.strict_sub(1), 0x80),
    ] {
      let mut changed = secret.clone();
      changed[index] ^= bit;
      cases.push(changed);
    }
    for (case, changed) in cases.iter().enumerate() {
      assert_eq!(
        with_parameters!(p, validate_secret(changed, p, &mut recovered)),
        Err(MlDsaKeyError::InvalidSecretKey),
        "k = {}, case {case}",
        p.k
      );
    }
  }
}

#[test]
fn acvp_signature_generation_all_modes() {
  let prompt = vectors("sigGen-prompt");
  let expected = vectors("sigGen-expected");
  let mut count = 0usize;
  for group in groups(&prompt) {
    let p = params(group);
    let answers = groups(&expected)
      .iter()
      .find(|g| g["tgId"] == group["tgId"])
      .expect("matching group");
    for case in cases(group) {
      let answer = cases(answers)
        .iter()
        .find(|t| t["tcId"] == case["tcId"])
        .expect("matching case");
      let sk = hex(&case["sk"]);
      let expected_signature = hex(&answer["signature"]);
      let mu = mu(group, case, &sk[64..128]);
      let random = if group["deterministic"] == true {
        [0; 32]
      } else {
        hex(&case["rnd"]).try_into().expect("32-byte randomness")
      };
      let mut signature = vec![0; p.signature_len()];
      with_parameters!(p, sign(&sk, &mu, &random, p, &mut signature)).expect("official signing case");
      assert!(signature == expected_signature, "signature mismatch: {}", case["tcId"]);
      // Official sigGen successes also cover prehash combinations missing from
      // the upstream sigVer positive cases; expected bytes remain independent.
      let mut pk = vec![0; 32usize.strict_add(p.k.strict_mul(320))];
      with_parameters!(p, validate_secret(&sk, p, &mut pk)).expect("official secret import");
      with_parameters!(p, verify(&pk, &mu, &expected_signature, p)).expect("official positive signature");
      count = count.strict_add(1);
    }
  }
  assert_eq!(count, 360);
}

fn exhaustion_and_reuse<const K: usize, const L: usize>(
  secret: &[u8],
  mu: &[u8; 64],
  random: &[u8; 32],
  p: Parameters,
  expected: &[u8],
) {
  let mut rejecting = p;
  // Fault injection through an existing private input: gamma2 - beta becomes
  // zero, so every candidate fails the production norm check. Sampling, NTTs,
  // and the full production retry loop still execute. Public APIs cannot
  // select these nonstandard parameters.
  rejecting.beta = p.gamma2;
  let mut signature = vec![0xa5; p.signature_len()];
  assert_eq!(
    portable::sign::<K, L>(secret, mu, random, rejecting, &mut signature),
    Err(MlDsaError::RejectionLimit)
  );
  assert!(signature.iter().all(|&byte| byte == 0), "rejected output escaped");
  portable::sign::<K, L>(secret, mu, random, p, &mut signature).expect("compact signing after exhaustion");
  assert_eq!(signature, expected, "compact key reuse must match ACVP");

  let mut state = portable::SigningState::<K, L>::zero();
  assert!(state.decode(secret, p), "official secret decode");
  let mut matrix = portable::Matrix::<K, L>::zero();
  matrix.expand_into(&secret[..32]).expect("public matrix expansion");
  signature.fill(0xa5);
  // Prepared keys keep only rho, K, and tr from the encoded key.
  let seeds = &secret[..128];
  assert_eq!(
    portable::sign_with_state(seeds, mu, random, rejecting, &mut signature, &state, Some(&matrix)),
    Err(MlDsaError::RejectionLimit)
  );
  assert!(
    signature.iter().all(|&byte| byte == 0),
    "prepared rejected output escaped"
  );
  portable::sign_with_state(seeds, mu, random, p, &mut signature, &state, Some(&matrix))
    .expect("prepared signing after exhaustion");
  assert_eq!(signature, expected, "prepared state reuse must match ACVP");
}

macro_rules! prepared_storage_lifecycle {
  ($profile:ident, $secret:ident, $secret_storage:ident, $public_storage:ident, $p:ident) => {{
    let mut storage = $secret_storage::new();
    let mut public_storage = $public_storage::new();
    assert_eq!(
      alloc::format!("{storage:?}"),
      concat!(stringify!($secret_storage), "(****)")
    );
    let first = $profile::keypair_from_seed(&[1; 32]).expect("first key");
    let second = $profile::keypair_from_seed(&[2; 32]).expect("second key");
    // Reuse across different keys must not retain state from the previous key.
    for (public, secret) in [&first, &second, &first] {
      let expected = secret
        .sign_deterministic(b"message", b"context")
        .expect("compact signature");
      {
        let prepared = secret.prepare(&mut storage).expect("prepare secret");
        assert!(
          !crate::auth::mldsa::portable::tests::is_clear(&prepared.storage.state),
          "preparation must fill storage"
        );
        assert_eq!(
          prepared.storage.seeds.as_array(),
          &secret.bytes.as_array()[..128],
          "preparation must keep rho, K, and tr"
        );
        assert_eq!(
          prepared
            .sign_deterministic(b"message", b"context")
            .expect("prepared signature"),
          expected
        );
        let verifier = public.prepare(&mut public_storage).expect("prepare public");
        let copy = verifier;
        verifier
          .verify_with_context(b"message", b"context", &expected)
          .expect("prepared verification");
        copy
          .verify_with_context(b"other", b"context", &expected)
          .expect_err("changed message");
      }
      assert!(
        crate::auth::mldsa::portable::tests::is_clear(&storage.state),
        "dropping the handle must clear secrets"
      );
      assert_eq!(storage.seeds.as_array(), &[0; 128], "dropping the handle must clear K");
    }

    // A forgotten handle leaves secrets in storage. A failed preparation must
    // clear what it decoded before returning. Out-of-range noise fails decode
    // only after every polynomial has been written.
    let _leaked = core::mem::ManuallyDrop::new(first.1.prepare(&mut storage).expect("prepare secret"));
    assert!(!crate::auth::mldsa::portable::tests::is_clear(&storage.state));
    let mut bytes = *first.1.bytes.as_array();
    let noise_end = 128usize.strict_add($p.eta_bits.strict_mul(32));
    bytes[128..noise_end].fill(0xff);
    let invalid = $secret {
      bytes: ZeroizingBytes::new(bytes),
      public: first.0.clone(),
    };
    assert_eq!(
      invalid.prepare(&mut storage).map(|_| ()),
      Err(MlDsaError::InvalidSecretKey)
    );
    assert!(
      crate::auth::mldsa::portable::tests::is_clear(&storage.state),
      "failed preparation must clear secrets"
    );
    assert_eq!(storage.seeds.as_array(), &[0; 128], "failed preparation must clear K");
  }};
}

#[cfg(feature = "alloc")]
macro_rules! allocated_keys {
  ($profile:ident, $secret:ident, $seed:ident, $pkcs8:literal) => {{
    use alloc::alloc::Global;
    let rfc9881_seed = $seed::from_bytes(core::array::from_fn(|index| {
      u8::try_from(index).expect("seed index fits a byte")
    }));
    let (rfc9881_public, rfc9881_secret) = rfc9881_seed.keypair().expect("key generation");
    let (seed_public, from_seed) = rfc9881_seed.keypair_in(Global).expect("allocated seed expansion");
    assert_eq!(seed_public, rfc9881_public);
    assert_eq!(
      from_seed.expose_secret().as_bytes(),
      rfc9881_secret.expose_secret().as_bytes()
    );
    for form in ["seed", "expanded", "both"] {
      let der = match form {
        "seed" => include_bytes!(concat!("../../../testdata/mldsa/rfc9881/", $pkcs8, "_seed.der")).as_slice(),
        "expanded" => include_bytes!(concat!("../../../testdata/mldsa/rfc9881/", $pkcs8, "_expanded.der")).as_slice(),
        _ => include_bytes!(concat!("../../../testdata/mldsa/rfc9881/", $pkcs8, "_both.der")).as_slice(),
      };
      let boxed = $secret::from_pkcs8_der_in(der, Global).expect("allocated PKCS #8 import");
      assert_eq!(
        boxed.expose_secret().as_bytes(),
        rfc9881_secret.expose_secret().as_bytes(),
        "{form}"
      );
      assert_eq!(boxed.public_key(), &rfc9881_public);
      let mut truncated = der.to_vec();
      truncated.pop();
      assert_eq!(
        $secret::from_pkcs8_der_in(&truncated, Global).err(),
        Some(MlDsaKeyError::MalformedDer)
      );
    }
    for seed in [[0u8; 32], [0x5a; 32]] {
      let (public, secret) = $profile::keypair_from_seed(&seed).expect("key generation");
      let (boxed_public, boxed) = $profile::keypair_from_seed_in(&seed, Global).expect("allocated key generation");
      assert_eq!(boxed_public, public);
      assert_eq!(boxed.expose_secret().as_bytes(), secret.expose_secret().as_bytes());
      assert_eq!(boxed.public_key(), &public);
      let imported = $secret::try_from_slice_in(secret.expose_secret().as_bytes(), Global).expect("allocated import");
      assert_eq!(
        imported.sign_deterministic(b"message", b"context").expect("signature"),
        secret.sign_deterministic(b"message", b"context").expect("signature")
      );
      let (generated_public, generated) = $profile::generate_keypair_in(
        |out| {
          out.copy_from_slice(&seed);
          Ok(())
        },
        Global,
      )
      .expect("allocated callback generation");
      assert_eq!(generated_public, public);
      assert_eq!(generated.expose_secret().as_bytes(), secret.expose_secret().as_bytes());
    }
    // Import rejections match the by-value constructor, including length.
    let (_, secret) = $profile::keypair_from_seed(&[1; 32]).expect("key generation");
    let mut invalid = *secret.expose_secret().as_bytes();
    invalid[128] = 0xff;
    assert_eq!(
      $secret::try_from_slice(&invalid).err(),
      Some(MlDsaKeyError::InvalidSecretKey)
    );
    assert_eq!(
      $secret::try_from_slice_in(&invalid, Global).err(),
      Some(MlDsaKeyError::InvalidSecretKey)
    );
    assert_eq!(
      $secret::try_from_slice_in(&invalid[1..], Global).err(),
      Some(MlDsaKeyError::InvalidSecretKey)
    );
    let failed = $profile::generate_keypair_in(|_| Err(MlDsaError::RandomGenerationFailed), Global);
    assert_eq!(failed.err(), Some(MlDsaError::RandomGenerationFailed));
  }};
}

#[cfg(feature = "alloc")]
#[test]
fn allocated_constructors_match_by_value_keys() {
  allocated_keys!(MlDsa44, MlDsa44SecretKey, MlDsa44Seed, "mldsa44_pkcs8");
  allocated_keys!(MlDsa65, MlDsa65SecretKey, MlDsa65Seed, "mldsa65_pkcs8");
  allocated_keys!(MlDsa87, MlDsa87SecretKey, MlDsa87Seed, "mldsa87_pkcs8");
  // RFC 9881 section 8.2: the allocated import also rejects a seed that disagrees with its key.
  assert_eq!(
    MlDsa44SecretKey::from_pkcs8_der_in(
      include_bytes!("../../../testdata/mldsa/rfc9881/mldsa44_pkcs8_inconsistent_seed.der"),
      alloc::alloc::Global
    )
    .err(),
    Some(MlDsaKeyError::InvalidSecretKey)
  );
}

#[test]
fn prepared_storage_is_reusable_and_cleared() {
  prepared_storage_lifecycle!(
    MlDsa44,
    MlDsa44SecretKey,
    MlDsa44PreparedSecretKeyStorage,
    MlDsa44PreparedPublicKeyStorage,
    P44
  );
  prepared_storage_lifecycle!(
    MlDsa65,
    MlDsa65SecretKey,
    MlDsa65PreparedSecretKeyStorage,
    MlDsa65PreparedPublicKeyStorage,
    P65
  );
  prepared_storage_lifecycle!(
    MlDsa87,
    MlDsa87SecretKey,
    MlDsa87PreparedSecretKeyStorage,
    MlDsa87PreparedPublicKeyStorage,
    P87
  );
}

/// Sign one external-interface ACVP case through `$signer`'s public API.
macro_rules! sign_case {
  ($signer:expr, $message:expr, $context:expr, $digest:expr, $random:expr) => {
    match ($digest, $random) {
      (Some((algorithm, digest)), Some(random)) => $signer.sign_prehash_with(
        MlDsaPrehash::new(*algorithm, digest).expect("official digest"),
        $context,
        |out| {
          out.copy_from_slice(random);
          Ok(())
        },
      ),
      (Some((algorithm, digest)), None) => $signer.sign_prehash_deterministic(
        MlDsaPrehash::new(*algorithm, digest).expect("official digest"),
        $context,
      ),
      (None, Some(random)) => $signer.sign_with($message, $context, |out| {
        out.copy_from_slice(random);
        Ok(())
      }),
      (None, None) => $signer.sign_deterministic($message, $context),
    }
  };
}

/// The compact key, a prepared key in borrowed storage, and a prepared key in
/// allocated storage must each produce the official signature. The allocated
/// key signs after the compact key is dropped.
#[cfg(feature = "alloc")]
macro_rules! public_signing_case {
  ($secret:ident, $storage:ident, $sk:expr, $message:expr, $context:expr, $digest:expr, $random:expr, $expected:expr) => {{
    let secret = $secret::try_from_slice($sk).expect("official secret key");
    let compact = sign_case!(secret, $message, $context, $digest, $random).expect("compact signature");
    assert_eq!(compact.as_bytes().as_slice(), $expected, "compact signature");
    let mut storage = $storage::new();
    let borrowed = secret.prepare(&mut storage).expect("borrowed preparation");
    let borrowed = sign_case!(borrowed, $message, $context, $digest, $random).expect("borrowed signature");
    assert_eq!(borrowed.as_bytes().as_slice(), $expected, "borrowed prepared signature");
    let owned = secret.prepare_in(alloc::alloc::Global).expect("allocated preparation");
    drop(secret);
    let owned = sign_case!(owned, $message, $context, $digest, $random).expect("allocated signature");
    assert_eq!(owned.as_bytes().as_slice(), $expected, "allocated prepared signature");
  }};
}

#[cfg(feature = "alloc")]
#[test]
fn acvp_public_signing_matches_through_every_key_form() {
  let prompt = vectors("sigGen-prompt");
  let expected = vectors("sigGen-expected");
  let mut count = [0usize; 3];
  for group in groups(&prompt) {
    if group["signatureInterface"] != "external" || group["externalMu"] == true {
      continue;
    }
    let answers = groups(&expected)
      .iter()
      .find(|g| g["tgId"] == group["tgId"])
      .expect("matching group");
    for case in cases(group) {
      let answer = cases(answers)
        .iter()
        .find(|t| t["tcId"] == case["tcId"])
        .expect("matching case");
      let sk = hex(&case["sk"]);
      let message = hex(&case["message"]);
      let context = hex(&case["context"]);
      let digest =
        (group["preHash"] == "preHash").then(|| prehash(case["hashAlg"].as_str().expect("hash identifier"), &message));
      let random: Option<[u8; 32]> =
        (group["deterministic"] != true).then(|| hex(&case["rnd"]).try_into().expect("32-byte randomness"));
      let signature = hex(&answer["signature"]);
      let (message, context, digest, random) = (&message[..], &context[..], &digest, &random);
      match params(group).k {
        4 => public_signing_case!(
          MlDsa44SecretKey,
          MlDsa44PreparedSecretKeyStorage,
          &sk,
          message,
          context,
          digest,
          random,
          signature
        ),
        6 => public_signing_case!(
          MlDsa65SecretKey,
          MlDsa65PreparedSecretKeyStorage,
          &sk,
          message,
          context,
          digest,
          random,
          signature
        ),
        _ => public_signing_case!(
          MlDsa87SecretKey,
          MlDsa87PreparedSecretKeyStorage,
          &sk,
          message,
          context,
          digest,
          random,
          signature
        ),
      }
      let index = match params(group).k {
        4 => 0,
        6 => 1,
        _ => 2,
      };
      count[index] = count[index].strict_add(1);
    }
  }
  assert!(
    count.iter().all(|&cases| cases > 0),
    "every parameter set needs cases: {count:?}"
  );
}

/// Verify one external-interface ACVP case with the compact key, a prepared
/// key in borrowed storage, and a prepared key in allocated storage.
#[cfg(feature = "alloc")]
macro_rules! public_verification_case {
  ($public:ident, $signature:ident, $storage:ident, $pk:expr, $message:expr, $context:expr, $digest:expr, $signature_bytes:expr) => {{
    let public = $public::try_from_slice($pk).expect("official public key");
    let signature = $signature::try_from_slice($signature_bytes);
    let mut storage = $storage::new();
    let borrowed = public.prepare(&mut storage).expect("borrowed preparation");
    let owned = public.prepare_in(alloc::alloc::Global).expect("allocated preparation");
    let verdict = |key: &dyn Fn(&$signature) -> Result<(), VerificationError>| {
      signature.as_ref().is_ok_and(|signature| key(signature).is_ok())
    };
    match $digest {
      Some((algorithm, digest)) => {
        let prehash = MlDsaPrehash::new(*algorithm, digest).expect("official digest");
        [
          verdict(&|s| public.verify_prehash(prehash, $context, s)),
          verdict(&|s| borrowed.verify_prehash(prehash, $context, s)),
          verdict(&|s| owned.verify_prehash(prehash, $context, s)),
        ]
      }
      None => [
        verdict(&|s| public.verify_with_context($message, $context, s)),
        verdict(&|s| borrowed.verify_with_context($message, $context, s)),
        verdict(&|s| owned.verify_with_context($message, $context, s)),
      ],
    }
  }};
}

#[cfg(feature = "alloc")]
#[test]
fn acvp_public_verification_matches_through_every_key_form() {
  let prompt = vectors("sigVer-prompt");
  let expected = vectors("sigVer-expected");
  let mut verdicts = [0usize; 2];
  for group in groups(&prompt) {
    if group["signatureInterface"] != "external" || group["externalMu"] == true {
      continue;
    }
    let answers = groups(&expected)
      .iter()
      .find(|g| g["tgId"] == group["tgId"])
      .expect("matching group");
    for case in cases(group) {
      let answer = cases(answers)
        .iter()
        .find(|t| t["tcId"] == case["tcId"])
        .expect("matching case");
      let pk = hex(&case["pk"]);
      let message = hex(&case["message"]);
      let context = hex(&case["context"]);
      let digest =
        (group["preHash"] == "preHash").then(|| prehash(case["hashAlg"].as_str().expect("hash identifier"), &message));
      let signature = hex(&case["signature"]);
      let (message, context, digest) = (&message[..], &context[..], &digest);
      let results = match params(group).k {
        4 => public_verification_case!(
          MlDsa44PublicKey,
          MlDsa44Signature,
          MlDsa44PreparedPublicKeyStorage,
          &pk,
          message,
          context,
          digest,
          &signature
        ),
        6 => public_verification_case!(
          MlDsa65PublicKey,
          MlDsa65Signature,
          MlDsa65PreparedPublicKeyStorage,
          &pk,
          message,
          context,
          digest,
          &signature
        ),
        _ => public_verification_case!(
          MlDsa87PublicKey,
          MlDsa87Signature,
          MlDsa87PreparedPublicKeyStorage,
          &pk,
          message,
          context,
          digest,
          &signature
        ),
      };
      let passed = answer["testPassed"].as_bool().expect("expected verdict");
      assert_eq!(results, [passed; 3], "case {}", case["tcId"]);
      verdicts[usize::from(passed)] = verdicts[usize::from(passed)].strict_add(1);
    }
  }
  assert!(
    verdicts.iter().all(|&cases| cases > 0),
    "need accepted and rejected cases: {verdicts:?}"
  );
}

#[cfg(feature = "alloc")]
#[test]
fn allocated_prepared_keys_are_independent_and_shareable() {
  fn shareable<T: Send + Sync + 'static>(_: &T) {}
  let (public, secret) = MlDsa65::keypair_from_seed(&[5; 32]).expect("key generation");
  let signing = secret.prepare_in(alloc::alloc::Global).expect("allocated preparation");
  let verifying = public.prepare_in(alloc::alloc::Global).expect("allocated preparation");
  shareable(&signing);
  shareable(&verifying);
  let expected = secret.sign_deterministic(b"message", b"").expect("compact signature");
  drop((public, secret));
  assert_eq!(
    signing.sign_deterministic(b"message", b"").expect("prepared signature"),
    expected
  );
  verifying.verify(b"message", &expected).expect("prepared verification");
  assert_eq!(
    alloc::format!("{signing:?} {verifying:?}"),
    "MlDsa65PreparedSecretKey(****) MlDsa65PreparedPublicKey { .. }"
  );

  // An invalid stored key fails before any prepared key is returned.
  let mut bytes = *MlDsa65::keypair_from_seed(&[6; 32])
    .expect("key generation")
    .1
    .bytes
    .as_array();
  bytes[128..128 + P65.eta_bits * 32].fill(0xff);
  let invalid = MlDsa65SecretKey {
    bytes: ZeroizingBytes::new(bytes),
    public: MlDsa65PublicKey([0; 1952]),
  };
  assert_eq!(
    invalid.prepare_in(alloc::alloc::Global).map(|_| ()),
    Err(MlDsaError::InvalidSecretKey)
  );
}

#[cfg(feature = "alloc")]
#[test]
fn allocated_prepared_secrets_are_cleared_before_deallocation() {
  use alloc::alloc::Global;
  use core::{
    alloc::{AllocError, Allocator, Layout},
    cell::Cell,
    ptr::NonNull,
  };

  macro_rules! check {
    ($profile:ident, $storage:ident, $p:ident) => {{
      struct Observe<'a> {
        allocations: &'a Cell<usize>,
        deallocations: &'a Cell<usize>,
        cleared: &'a Cell<bool>,
      }

      // SAFETY: allocations and deallocations, with their original layouts,
      // pass through Global. This observer retains no allocation or reference.
      unsafe impl Allocator for Observe<'_> {
        fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
          let allocation = Global.allocate(layout)?;
          self.allocations.set(self.allocations.get().strict_add(1));
          Ok(allocation)
        }

        unsafe fn deallocate(&self, pointer: NonNull<u8>, layout: Layout) {
          assert_eq!(layout, Layout::new::<$storage>());
          // SAFETY: this allocator is used only for Box<$storage> in
          // prepare_in below. Its drop glue ran, but Global still owns the
          // live allocation. The storage contains only initialized integer
          // arrays, which remain valid after their clearing destructors.
          // This borrow ends before the allocation is released.
          let storage = unsafe { pointer.cast::<$storage>().as_ref() };
          let cleared =
            crate::auth::mldsa::portable::tests::is_clear(&storage.state) && storage.seeds.as_array() == &[0; 128];
          self.cleared.set(self.cleared.get() && cleared);
          self.deallocations.set(self.deallocations.get().strict_add(1));
          // SAFETY: the pointer and original layout are forwarded to the
          // allocator that created them, after the last observation.
          unsafe { Global.deallocate(pointer, layout) };
        }
      }

      let allocations = Cell::new(0usize);
      let deallocations = Cell::new(0usize);
      let cleared = Cell::new(true);
      let observer = Observe {
        allocations: &allocations,
        deallocations: &deallocations,
        cleared: &cleared,
      };
      let (_, mut secret) = $profile::keypair_from_seed(&[0x5a; 32]).expect("key generation");
      let prepared = secret.prepare_in(&observer).expect("allocated preparation");
      assert_eq!(allocations.get(), 1, "one storage allocation per preparation");
      assert_eq!(deallocations.get(), 0, "prepared key retains its allocation");
      assert!(
        !crate::auth::mldsa::portable::tests::is_clear(&prepared.storage.state),
        "observe nonzero transformed secrets"
      );
      assert_ne!(
        prepared.storage.seeds.as_array(),
        &[0; 128],
        "observe nonzero seed fields"
      );
      drop(prepared);
      assert_eq!(deallocations.get(), 1);
      assert!(cleared.get(), "success clears secrets before allocator callback");

      // Fault injection through this private test's key owner reaches the
      // production recoverable decode failure after every polynomial was
      // written. Public constructors reject this encoding before preparation.
      let noise_end = 128usize.strict_add($p.eta_bits.strict_mul(32));
      secret.bytes.as_mut_array()[128..noise_end].fill(0xff);
      assert_eq!(
        secret.prepare_in(&observer).map(|_| ()),
        Err(MlDsaError::InvalidSecretKey)
      );
      assert_eq!(allocations.get(), 2, "failed preparation allocates storage once");
      assert_eq!(deallocations.get(), 2, "failed preparation releases its storage");
      assert!(cleared.get(), "failure clears secrets before allocator callback");
    }};
  }

  check!(MlDsa44, MlDsa44PreparedSecretKeyStorage, P44);
  check!(MlDsa65, MlDsa65PreparedSecretKeyStorage, P65);
  check!(MlDsa87, MlDsa87PreparedSecretKeyStorage, P87);
}

#[test]
fn signing_exhaustion_clears_output_and_preserves_reusable_state() {
  let prompt = vectors("sigGen-prompt");
  let expected = vectors("sigGen-expected");
  for p in [P44, P65, P87] {
    let group = groups(&prompt)
      .iter()
      .find(|group| params(group).k == p.k)
      .expect("official parameter-set group");
    let case = &cases(group)[0];
    let answers = groups(&expected)
      .iter()
      .find(|answer| answer["tgId"] == group["tgId"])
      .expect("matching group");
    let answer = cases(answers)
      .iter()
      .find(|answer| answer["tcId"] == case["tcId"])
      .expect("matching case");
    let secret = hex(&case["sk"]);
    let mu = mu(group, case, &secret[64..128]);
    let random = if group["deterministic"] == true {
      [0; 32]
    } else {
      hex(&case["rnd"]).try_into().expect("32-byte randomness")
    };
    let signature = hex(&answer["signature"]);
    match p.k {
      4 => exhaustion_and_reuse::<4, 4>(&secret, &mu, &random, p, &signature),
      6 => exhaustion_and_reuse::<6, 5>(&secret, &mu, &random, p, &signature),
      _ => exhaustion_and_reuse::<8, 7>(&secret, &mu, &random, p, &signature),
    }
  }
}

#[test]
fn acvp_verification_accepts_and_rejects() {
  let prompt = vectors("sigVer-prompt");
  let expected = vectors("sigVer-expected");
  let mut count = 0usize;
  for group in groups(&prompt) {
    let p = params(group);
    let answers = groups(&expected)
      .iter()
      .find(|g| g["tgId"] == group["tgId"])
      .expect("matching group");
    for case in cases(group) {
      let answer = cases(answers)
        .iter()
        .find(|t| t["tcId"] == case["tcId"])
        .expect("matching case");
      let pk = hex(&case["pk"]);
      let signature = hex(&case["signature"]);
      let mut tr = [0; 64];
      sampling::hash(&[&pk], &mut tr);
      let mu = mu(group, case, &tr);
      let result = with_parameters!(p, verify(&pk, &mu, &signature, p));
      assert_eq!(
        result.is_ok(),
        answer["testPassed"].as_bool().expect("expected verdict"),
        "case {}",
        case["tcId"]
      );
      count = count.strict_add(1);
    }
  }
  assert_eq!(count, 180);
}

// C2SP Wycheproof ML-DSA corpora; provenance in testdata/mldsa/wycheproof/README.md.
macro_rules! wycheproof {
  ($name:literal) => {
    serde_json::from_str::<Value>(include_str!(concat!("../../../testdata/mldsa/wycheproof/", $name)))
      .expect("Wycheproof JSON")
  };
}

fn optional_hex(value: &Value, field: &str) -> Vec<u8> {
  value.get(field).map(hex).unwrap_or_default()
}

fn wycheproof_valid(case: &Value) -> bool {
  let valid = case["result"] == "valid";
  assert!(
    valid || case["result"] == "invalid",
    "unexpected result {}",
    case["result"]
  );
  valid
}

/// Sign every case. Seeded corpora derive the key from `privateSeed`; the others
/// import an expanded key. Invalid cases are wrong seed or key lengths,
/// out-of-range secret vectors, and oversized contexts: each must refuse to sign.
macro_rules! wycheproof_sign {
  ($suite:expr, seeded = $seeded:literal, $profile:ident, $secret:ident, $p:ident, $valid:literal, $invalid:literal) => {{
    let suite = $suite;
    let (mut valid, mut invalid) = (0usize, 0usize);
    for group in groups(&suite) {
      let secret = if $seeded {
        <[u8; 32]>::try_from(optional_hex(group, "privateSeed").as_slice())
          .ok()
          .map(|seed| {
            let (public, secret) = $profile::keypair_from_seed(&seed).expect("key generation");
            assert!(
              public.as_bytes().as_slice() == hex(&group["publicKey"]).as_slice(),
              "seeded public key"
            );
            secret
          })
      } else {
        $secret::try_from_slice(&optional_hex(group, "privateKey")).ok()
      };
      for case in cases(group) {
        let tc_id = &case["tcId"];
        let expected_valid = wycheproof_valid(case);
        let Some(secret) = secret.as_ref() else {
          assert!(!expected_valid, "tcId {tc_id}: valid case with a rejected key");
          invalid = invalid.strict_add(1);
          continue;
        };
        let exposed = secret.expose_secret();
        let secret_bytes = exposed.as_bytes();
        let context = optional_hex(case, "ctx");
        let random: [u8; 32] = case
          .get("rnd")
          .map_or([0; 32], |rnd| hex(rnd).try_into().expect("32-byte randomness"));
        let signature = if let Some(message) = case.get("msg") {
          let message = hex(message);
          if let Some(expected_mu) = case.get("mu") {
            let mut mu = [0; 64];
            representative(&secret_bytes[64..128], &message, &context, None, &mut mu).expect("valid context");
            assert!(mu.as_slice() == hex(expected_mu).as_slice(), "tcId {tc_id} mu");
          }
          let signed = if case.get("rnd").is_some() {
            secret.sign_with(&message, &context, |out| {
              out.copy_from_slice(&random);
              Ok(())
            })
          } else {
            secret.sign_deterministic(&message, &context)
          };
          signed.ok().map(|signature| signature.to_bytes().to_vec())
        } else {
          let mu: [u8; 64] = hex(&case["mu"]).try_into().expect("64-byte mu");
          let mut signature = vec![0; $p.signature_len()];
          with_parameters!($p, sign(secret_bytes, &mu, &random, $p, &mut signature))
            .ok()
            .map(|()| signature)
        };
        if expected_valid {
          let signature = signature.expect("valid case must sign");
          assert!(signature == hex(&case["sig"]), "tcId {tc_id} signature");
          valid = valid.strict_add(1);
        } else {
          assert!(signature.is_none(), "tcId {tc_id}: invalid case produced a signature");
          invalid = invalid.strict_add(1);
        }
      }
    }
    assert_eq!((valid, invalid), ($valid, $invalid));
  }};
}

/// Verify every case through the public API. Rejection at key import, signature
/// parsing, or verification all count as rejection.
macro_rules! wycheproof_verify {
  ($suite:expr, $public:ident, $signature:ident, $valid:literal, $invalid:literal) => {{
    let suite = $suite;
    let (mut valid, mut invalid) = (0usize, 0usize);
    for group in groups(&suite) {
      let key = $public::try_from_slice(&hex(&group["publicKey"])).ok();
      for case in cases(group) {
        let expected_valid = wycheproof_valid(case);
        let message = hex(&case["msg"]);
        let context = optional_hex(case, "ctx");
        let accepted = key.as_ref().is_some_and(|key| {
          $signature::try_from_slice(&hex(&case["sig"]))
            .is_ok_and(|signature| key.verify_with_context(&message, &context, &signature).is_ok())
        });
        assert_eq!(accepted, expected_valid, "tcId {}", case["tcId"]);
        if expected_valid {
          valid = valid.strict_add(1);
        } else {
          invalid = invalid.strict_add(1);
        }
      }
    }
    assert_eq!((valid, invalid), ($valid, $invalid));
  }};
}

#[test]
fn wycheproof_mldsa44() {
  wycheproof_sign!(
    wycheproof!("mldsa_44_sign_noseed_test.json"),
    seeded = false,
    MlDsa44,
    MlDsa44SecretKey,
    P44,
    68,
    5
  );
  wycheproof_sign!(
    wycheproof!("mldsa_44_sign_seed_test.json"),
    seeded = true,
    MlDsa44,
    MlDsa44SecretKey,
    P44,
    82,
    4
  );
  wycheproof_verify!(
    wycheproof!("mldsa_44_verify_test.json"),
    MlDsa44PublicKey,
    MlDsa44Signature,
    77,
    103
  );
}

#[test]
fn wycheproof_mldsa65() {
  wycheproof_sign!(
    wycheproof!("mldsa_65_sign_noseed_test.json"),
    seeded = false,
    MlDsa65,
    MlDsa65SecretKey,
    P65,
    73,
    5
  );
  wycheproof_sign!(
    wycheproof!("mldsa_65_sign_seed_test.json"),
    seeded = true,
    MlDsa65,
    MlDsa65SecretKey,
    P65,
    101,
    4
  );
  wycheproof_verify!(
    wycheproof!("mldsa_65_verify_test.json"),
    MlDsa65PublicKey,
    MlDsa65Signature,
    79,
    131
  );
}

#[test]
fn wycheproof_mldsa87() {
  wycheproof_sign!(
    wycheproof!("mldsa_87_sign_noseed_test.json"),
    seeded = false,
    MlDsa87,
    MlDsa87SecretKey,
    P87,
    64,
    5
  );
  wycheproof_sign!(
    wycheproof!("mldsa_87_sign_seed_test.json"),
    seeded = true,
    MlDsa87,
    MlDsa87SecretKey,
    P87,
    92,
    4
  );
  wycheproof_verify!(
    wycheproof!("mldsa_87_verify_test.json"),
    MlDsa87PublicKey,
    MlDsa87Signature,
    71,
    170
  );
}
