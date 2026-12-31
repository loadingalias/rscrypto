//! Prepared-anchor verifiers against rustls's WebPKI verifiers for the same roots.
//!
//! Rustls's verifiers, configured with this crate's algorithms and the same
//! revocation lists and policies, are the oracle: every accepted and rejected
//! chain must give the same result and the same error.

use alloc::{format, sync::Arc, vec::Vec};
use core::assert_matches;
use core::time::Duration;

use rustls::client::WebPkiServerVerifier;
use rustls::client::danger::{ServerIdentity, ServerVerifier};
use rustls::crypto::{CertificateIdentity, Identity, VerifiedIdentity};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::server::WebPkiClientVerifier;
use rustls::server::danger::ClientVerifier;
use rustls::{ClientConfig, RootCertStore, ServerConfig};

use super::tls::{Credential, application_exchange, connections_from_configs, credentials, drive};
use crate::verify::{PreparedClientVerifier, PreparedServerVerifier};

const CREDENTIALS: &[Credential] = &[
  #[cfg(feature = "ecdsa-p256")]
  Credential::P256,
  #[cfg(feature = "ecdsa-p384")]
  Credential::P384,
  #[cfg(feature = "ed25519")]
  Credential::Ed25519,
  #[cfg(feature = "rsa")]
  Credential::Rsa,
  #[cfg(feature = "ml-dsa")]
  Credential::MlDsa65,
];

// 2026-10-22 UTC, inside the fixtures' 2026–2036 validity, and a time after it.
const VALID: UnixTime = UnixTime::since_unix_epoch(Duration::from_secs(1_792_627_200));
const EXPIRED: UnixTime = UnixTime::since_unix_epoch(Duration::from_secs(2_208_988_800));

fn roots(kind: Credential) -> Arc<RootCertStore> {
  let mut roots = RootCertStore::empty();
  roots
    .add(CertificateDer::from(credentials(kind).0.to_vec()))
    .expect("root fixture");
  Arc::new(roots)
}

fn identity(leaf: &[u8]) -> Identity<'static> {
  Identity::X509(CertificateIdentity::new(
    CertificateDer::from(leaf.to_vec()),
    Vec::new(),
  ))
}

/// Another enabled credential's roots, which did not issue `kind`'s leaf.
fn foreign_roots(kind: Credential) -> Option<Arc<RootCertStore>> {
  CREDENTIALS
    .iter()
    .copied()
    .find(|candidate| candidate.scheme() != kind.scheme())
    .map(roots)
}

/// Valid, re-signed, wrong-issuer, malformed and expired inputs for `kind`.
fn cases(kind: Credential) -> Vec<(&'static str, Arc<RootCertStore>, Identity<'static>, UnixTime)> {
  let (_, leaf, _) = credentials(kind);
  let mut corrupted = leaf.to_vec();
  // The certificate's last byte belongs to its signature value.
  *corrupted.last_mut().expect("nonempty leaf") ^= 0x01;
  let mut cases = vec![
    ("valid", roots(kind), identity(leaf), VALID),
    ("bad signature", roots(kind), identity(&corrupted), VALID),
    ("malformed", roots(kind), identity(&leaf[..leaf.len() / 2]), VALID),
    ("expired", roots(kind), identity(leaf), EXPIRED),
    (
      "raw public key",
      roots(kind),
      Identity::RawPublicKey(rustls::pki_types::SubjectPublicKeyInfoDer::from(&[0x30, 0x00][..])),
      VALID,
    ),
  ];
  // A single-credential build has no other issuer.
  if let Some(foreign) = foreign_roots(kind) {
    cases.push(("unknown issuer", foreign, identity(leaf), VALID));
  }
  cases
}

#[test]
fn prepared_server_verifier_matches_webpki_results_and_errors() {
  let provider = super::tls::provider();
  for &kind in CREDENTIALS {
    for (case, roots, identity, now) in cases(kind) {
      let stock = WebPkiServerVerifier::builder(Arc::clone(&roots), &provider)
        .build()
        .expect("stock verifier");
      let prepared = PreparedServerVerifier::new(roots).expect("prepared verifier");
      for name in ["localhost", "example.invalid"] {
        let server_name = ServerName::try_from(name).expect("server name");
        let input = ServerIdentity::new(&identity, &server_name, now);
        assert_eq!(
          format!("{:?}", prepared.verify_identity(&input)),
          format!("{:?}", stock.verify_identity(&input)),
          "{kind:?} {case} {name}"
        );
      }
    }
  }
}

#[derive(Debug)]
struct At(UnixTime);

impl rustls::time_provider::TimeProvider for At {
  fn current_time(&self) -> Option<UnixTime> {
    Some(self.0)
  }
}

/// Run one mutual handshake whose server verifies the client with `verifier`, and return the identity that it accepts.
fn client_authentication(
  kind: Credential,
  verifier: Arc<dyn ClientVerifier>,
  client_leaf: &[u8],
  server_time: UnixTime,
) -> Result<Option<VerifiedIdentity<'static>>, rustls::Error> {
  let (_, _, key) = credentials(kind);
  client_chain_authentication(kind, verifier, Some((&[client_leaf][..], key)), server_time)
}

/// Run one mutual handshake with `kind`'s server credential, whose server verifies `client` with `verifier`.
/// A client with no credential presents no certificate.
fn client_chain_authentication(
  kind: Credential,
  verifier: Arc<dyn ClientVerifier>,
  client: Option<(&[&[u8]], &[u8])>,
  server_time: UnixTime,
) -> Result<Option<VerifiedIdentity<'static>>, rustls::Error> {
  let (_, leaf, key) = credentials(kind);
  let private = |key: &[u8]| rustls::pki_types::PrivateKeyDer::try_from(key.to_vec()).expect("key fixture");
  let chain = |certificates: &[&[u8]]| {
    let chain = certificates
      .iter()
      .map(|certificate| CertificateDer::from(certificate.to_vec()))
      .collect();
    Arc::new(rustls::crypto::Identity::from_cert_chain(chain).expect("identity"))
  };
  let builder = ClientConfig::builder_with_details(Arc::new(super::tls::provider()), Arc::new(At(VALID)))
    .with_root_certificates(roots(kind));
  let client = match client {
    Some((certificates, client_key)) => builder.with_client_auth_cert(chain(certificates), private(client_key)),
    None => builder.with_no_client_auth(),
  }
  .expect("client configuration");
  let server = ServerConfig::builder_with_details(Arc::new(super::tls::provider()), Arc::new(At(server_time)))
    .with_client_cert_verifier(verifier)
    .with_single_cert(chain(&[leaf]), private(key))
    .expect("server configuration");
  let (mut client, mut server) = connections_from_configs(Arc::new(client), Arc::new(server));
  drive(&mut client, &mut server)?;
  Ok(server.connection.peer_identity().cloned())
}

#[test]
fn prepared_client_verifier_matches_webpki_results_and_errors() {
  // `ClientIdentity` has no public constructor, so each case runs a real
  // handshake twice: once per verifier, with identical client inputs.
  let provider = super::tls::provider();
  for &kind in CREDENTIALS {
    let (_, leaf, _) = credentials(kind);
    let mut corrupted = leaf.to_vec();
    *corrupted.last_mut().expect("nonempty leaf") ^= 0x01;
    let mut cases = vec![
      ("valid", roots(kind), leaf, VALID),
      ("bad signature", roots(kind), corrupted.as_slice(), VALID),
      ("expired", roots(kind), leaf, EXPIRED),
    ];
    // A single-credential build has no other issuer.
    if let Some(foreign) = foreign_roots(kind) {
      cases.push(("unknown issuer", foreign, leaf, VALID));
    }
    for (case, server_roots, client_leaf, server_time) in cases {
      let stock = WebPkiClientVerifier::builder(Arc::clone(&server_roots), &provider)
        .build()
        .expect("stock verifier");
      let prepared = PreparedClientVerifier::new(server_roots).expect("prepared verifier");
      assert_eq!(prepared.root_hint_subjects(), stock.root_hint_subjects());
      assert_eq!(prepared.supported_verify_schemes(), stock.supported_verify_schemes());
      assert_eq!(prepared.client_auth_mandatory(), stock.client_auth_mandatory());
      let expected = client_authentication(kind, Arc::new(stock), client_leaf, server_time);
      let actual = client_authentication(kind, Arc::new(prepared), client_leaf, server_time);
      assert_eq!(format!("{actual:?}"), format!("{expected:?}"), "{kind:?} {case}");
      assert_eq!(actual.is_ok(), case == "valid", "{kind:?} {case}");
    }
  }
}

#[cfg(feature = "ecdsa-p256")]
#[test]
fn supplied_catalog_controls_both_certificate_chains_independently_of_tls_schemes() {
  use rustls::crypto::WebPkiSupportedAlgorithms;

  let name = ServerName::try_from("localhost").expect("fixture name");
  let mapping = crate::verify::SUPPORTED_ALGORITHMS.mapping();
  let p256 = mapping
    .iter()
    .find(|entry| entry.0 == Credential::P256.scheme())
    .expect("P-256 scheme")
    .1;
  let catalog = |all| WebPkiSupportedAlgorithms::new(all, mapping).expect("valid TLS mapping");
  #[cfg(feature = "ml-dsa")]
  let mldsa65 = {
    let entry = mapping
      .iter()
      .find(|entry| entry.0 == Credential::MlDsa65.scheme())
      .expect("ML-DSA-65 scheme");
    WebPkiSupportedAlgorithms::new(entry.1, core::slice::from_ref(entry)).expect("ML-DSA-only catalog")
  };
  for (kind, catalog, accepts) in [
    (Credential::P256, catalog(p256), true),
    (Credential::P256, catalog(&[]), false),
    #[cfg(feature = "ed25519")]
    (Credential::Ed25519, catalog(p256), false),
    #[cfg(feature = "ml-dsa")]
    (Credential::P256, mldsa65, false),
    #[cfg(feature = "ml-dsa")]
    (Credential::MlDsa65, mldsa65, true),
    #[cfg(any(feature = "mldsa65-ed25519", feature = "mldsa65-ecdsa-p256"))]
    (Credential::P256, crate::verify::COMPOSITE_ALGORITHMS, false),
    #[cfg(feature = "mldsa65-ed25519")]
    (Credential::MlDsa65Ed25519, crate::verify::COMPOSITE_ALGORITHMS, true),
    #[cfg(feature = "mldsa65-ecdsa-p256")]
    (Credential::MlDsa65EcdsaP256, crate::verify::COMPOSITE_ALGORITHMS, true),
  ] {
    let (_, leaf, _) = credentials(kind);
    let leaf_identity = identity(leaf);
    let server_input = ServerIdentity::new(&leaf_identity, &name, VALID);
    let mut provider = super::tls::provider();
    provider.signature_verification_algorithms = catalog;
    let stock_server = WebPkiServerVerifier::builder(roots(kind), &provider)
      .build()
      .expect("stock server verifier");
    let server = PreparedServerVerifier::builder(roots(kind))
      .with_algorithms(catalog)
      .build()
      .expect("server verifier");
    let expected = stock_server.verify_identity(&server_input).map(|_| ());
    assert_eq!(expected.is_ok(), accepts);
    assert_eq!(server.verify_identity(&server_input).map(|_| ()), expected);

    let stock_client = WebPkiClientVerifier::builder(roots(kind), &provider)
      .build()
      .expect("stock client verifier");
    let client = PreparedClientVerifier::builder(roots(kind))
      .with_algorithms(catalog)
      .build()
      .expect("client verifier");
    let expected = client_authentication(kind, Arc::new(stock_client), leaf, VALID);
    assert_eq!(expected.is_ok(), accepts);
    assert_eq!(client_authentication(kind, Arc::new(client), leaf, VALID), expected);
  }
}

#[cfg(all(feature = "ed25519", feature = "ecdsa-p256"))]
#[test]
fn handshake_only_mapping_keeps_prepared_p256_roots() {
  let mapping = crate::verify::SUPPORTED_ALGORITHMS.mapping();
  let index = mapping
    .iter()
    .position(|entry| entry.0 == Credential::Ed25519.scheme())
    .expect("Ed25519 scheme");
  let ed25519 = &mapping[index..=index];
  let server = PreparedServerVerifier::builder(roots(Credential::P256))
    .with_tls_signature_mapping(ed25519)
    .expect("valid mapping")
    .build()
    .expect("server verifier");
  let client = PreparedClientVerifier::builder(roots(Credential::P256))
    .with_tls_signature_mapping(ed25519)
    .expect("valid mapping")
    .build()
    .expect("client verifier");
  assert!(server.retained_anchor_bytes() > 0 && client.retained_anchor_bytes() > 0);
  assert_eq!(server.supported_verify_schemes(), [Credential::Ed25519.scheme()]);
  assert_eq!(client.supported_verify_schemes(), [Credential::Ed25519.scheme()]);
  let (_, leaf, _) = credentials(Credential::P256);
  let leaf = identity(leaf);
  let name = ServerName::try_from("localhost").expect("fixture name");
  server
    .verify_identity(&ServerIdentity::new(&leaf, &name, VALID))
    .expect("P-256 chain is permitted");
}

#[test]
fn ecdsa_and_mldsa_anchor_keys_are_retained() {
  for &kind in CREDENTIALS {
    let expected = match kind {
      #[cfg(feature = "ecdsa-p256")]
      Credential::P256 => 65 + size_of::<rscrypto::EcdsaP256PreparedPublicKey>(),
      #[cfg(feature = "ecdsa-p384")]
      Credential::P384 => 97 + size_of::<rscrypto::EcdsaP384PreparedPublicKey>(),
      #[cfg(feature = "ml-dsa")]
      Credential::MlDsa65 => {
        1952
          + size_of::<Box<rscrypto::MlDsa65PreparedPublicKeyStorage>>()
          + size_of::<rscrypto::MlDsa65PreparedPublicKeyStorage>()
      }
      // Ed25519, RSA, ML-DSA-44 and ML-DSA-87 anchors are not in `CREDENTIALS`
      // or are not prepared.
      #[cfg(any(
        feature = "ed25519",
        feature = "rsa",
        feature = "ml-dsa",
        feature = "mldsa65-ed25519",
        feature = "mldsa65-ecdsa-p256"
      ))]
      _ => 0,
    };
    let server = PreparedServerVerifier::new(roots(kind)).expect("prepared verifier");
    let client = PreparedClientVerifier::new(roots(kind)).expect("prepared verifier");
    assert_eq!(server.retained_anchor_bytes(), expected, "{kind:?}");
    assert_eq!(client.retained_anchor_bytes(), expected, "{kind:?}");
  }
  assert_matches!(
    PreparedServerVerifier::new(Arc::new(RootCertStore::empty())),
    Err(rustls::client::VerifierBuilderError::NoRootAnchors)
  );
  assert_matches!(
    PreparedClientVerifier::new(Arc::new(RootCertStore::empty())),
    Err(rustls::server::VerifierBuilderError::NoRootAnchors)
  );
}

#[test]
fn mutual_handshakes_complete_through_prepared_verifiers() {
  for &kind in CREDENTIALS {
    let (_, leaf, key) = credentials(kind);
    let chain = || {
      Arc::new(rustls::crypto::Identity::from_cert_chain(vec![CertificateDer::from(leaf.to_vec())]).expect("identity"))
    };
    let key = || rustls::pki_types::PrivateKeyDer::try_from(key.to_vec()).expect("key fixture");
    let time = Arc::new(super::tls::FixtureTime);
    let client = ClientConfig::builder_with_details(Arc::new(super::tls::provider()), time.clone())
      .dangerous()
      .with_custom_certificate_verifier(Arc::new(PreparedServerVerifier::new(roots(kind)).expect("verifier")))
      .with_client_auth_cert(chain(), key())
      .expect("client configuration");
    let server = ServerConfig::builder_with_details(Arc::new(super::tls::provider()), time)
      .with_client_cert_verifier(Arc::new(PreparedClientVerifier::new(roots(kind)).expect("verifier")))
      .with_single_cert(chain(), key())
      .expect("server configuration");
    let (mut client, mut server) = connections_from_configs(Arc::new(client), Arc::new(server));
    assert_eq!(format!("{:?}", drive(&mut client, &mut server)), "Ok(())", "{kind:?}");
    application_exchange(&mut client, &mut server);
  }
}

/// One OpenSSL revocation fixture: a certificate, a list, or the leaves' key.
#[cfg(feature = "ecdsa-p256")]
macro_rules! crl_fixture {
  ($name:literal) => {
    &include_bytes!(concat!("../../tests/vectors/credentials/crl-", $name, ".der"))[..]
  };
}

#[cfg(feature = "ecdsa-p256")]
fn crl_roots() -> Arc<RootCertStore> {
  let mut roots = RootCertStore::empty();
  roots
    .add(CertificateDer::from(crl_fixture!("root").to_vec()))
    .expect("root fixture");
  Arc::new(roots)
}

/// Revocation options, set identically on rustls's builders and this crate's.
#[cfg(feature = "ecdsa-p256")]
#[derive(Clone, Copy, Debug, Default)]
struct Policy {
  end_entity_only: bool,
  allow_unknown: bool,
  enforce_expiration: bool,
}

#[cfg(feature = "ecdsa-p256")]
macro_rules! configure {
  ($builder:expr, $lists:expr, $policy:expr) => {{
    let mut builder = $builder.with_crls(
      $lists
        .iter()
        .map(|list| rustls::pki_types::CertificateRevocationListDer::from(list.to_vec())),
    );
    if $policy.end_entity_only {
      builder = builder.only_check_end_entity_revocation();
    }
    if $policy.allow_unknown {
      builder = builder.allow_unknown_revocation_status();
    }
    if $policy.enforce_expiration {
      builder = builder.enforce_revocation_expiration();
    }
    builder
  }};
}

#[cfg(feature = "ecdsa-p256")]
#[test]
fn prepared_verifiers_match_webpki_revocation_results_and_errors() {
  use rustls::error::{CertRevocationListError, CertificateError};

  let provider = super::tls::provider();
  let at = |seconds| UnixTime::since_unix_epoch(Duration::from_secs(seconds));
  let (leaf, revoked) = (crl_fixture!("leaf"), crl_fixture!("revoked-leaf"));
  let (root, revoking_root) = (crl_fixture!("root.crl"), crl_fixture!("root-revokes-intermediate.crl"));
  let (intermediate, expired, future) = (
    crl_fixture!("intermediate.crl"),
    crl_fixture!("intermediate-expired.crl"),
    crl_fixture!("intermediate-future.crl"),
  );
  let mut forged = intermediate.to_vec();
  // The list's last byte belongs to its signature value.
  *forged.last_mut().expect("nonempty list") ^= 0x01;
  let default = Policy::default();
  let end_entity = Policy {
    end_entity_only: true,
    ..default
  };
  let unknown = Policy {
    allow_unknown: true,
    ..default
  };
  let enforced = Policy {
    enforce_expiration: true,
    ..default
  };
  // The expected outcomes come from the fixtures, which OpenSSL checked when it issued them.
  let cases = [
    ("not revoked", leaf, vec![root, intermediate], default, VALID, Ok(())),
    (
      "revoked leaf",
      revoked,
      vec![root, intermediate],
      default,
      VALID,
      Err(CertificateError::Revoked.into()),
    ),
    (
      "revoked intermediate",
      leaf,
      vec![revoking_root, intermediate],
      default,
      VALID,
      Err(CertificateError::Revoked.into()),
    ),
    (
      "revoked intermediate, end entity only",
      leaf,
      vec![revoking_root, intermediate],
      end_entity,
      VALID,
      Ok(()),
    ),
    (
      "no root list",
      leaf,
      vec![intermediate],
      default,
      VALID,
      Err(CertificateError::UnknownRevocationStatus.into()),
    ),
    (
      "no root list, unknown allowed",
      leaf,
      vec![intermediate],
      unknown,
      VALID,
      Ok(()),
    ),
    (
      "no root list, end entity only",
      leaf,
      vec![intermediate],
      end_entity,
      VALID,
      Ok(()),
    ),
    ("expired list", leaf, vec![root, expired], default, VALID, Ok(())),
    (
      "expired list, enforced",
      leaf,
      vec![root, expired],
      enforced,
      VALID,
      Err(
        CertificateError::ExpiredRevocationListContext {
          time: VALID,
          next_update: at(1_780_272_000),
        }
        .into(),
      ),
    ),
    (
      "future list, enforced",
      leaf,
      vec![root, future],
      enforced,
      VALID,
      Err(
        CertificateError::NotValidYetRevocationListContext {
          time: VALID,
          this_update: at(1_893_456_000),
        }
        .into(),
      ),
    ),
    (
      "forged list",
      leaf,
      vec![root, forged.as_slice()],
      default,
      VALID,
      Err(CertRevocationListError::BadSignature.into()),
    ),
    ("revoked leaf, no lists", revoked, vec![], default, VALID, Ok(())),
    (
      "expired leaf",
      leaf,
      vec![root, intermediate],
      default,
      EXPIRED,
      Err(
        CertificateError::ExpiredContext {
          time: EXPIRED,
          not_after: at(2_082_758_400),
        }
        .into(),
      ),
    ),
  ];
  let name = ServerName::try_from("localhost").expect("fixture name");
  let intermediate_certificate = crl_fixture!("intermediate");
  for (case, client_leaf, lists, policy, now, expected) in cases {
    let identity = Identity::X509(CertificateIdentity::new(
      CertificateDer::from(client_leaf.to_vec()),
      vec![CertificateDer::from(intermediate_certificate.to_vec())],
    ));
    let input = ServerIdentity::new(&identity, &name, now);
    let stock = configure!(WebPkiServerVerifier::builder(crl_roots(), &provider), lists, policy)
      .build()
      .expect("stock server verifier");
    assert_eq!(stock.verify_identity(&input).map(|_| ()), expected, "{case}");
    let stock_client = configure!(WebPkiClientVerifier::builder(crl_roots(), &provider), lists, policy)
      .build()
      .expect("stock client verifier");
    let chain = [client_leaf, intermediate_certificate];
    let client = Some((&chain[..], crl_fixture!("leaf-key")));
    let handshake = client_chain_authentication(Credential::P256, Arc::new(stock_client), client, now);
    assert_eq!(handshake.is_ok(), expected.is_ok(), "{case}");

    // Prepared anchors, and rustls's own chain checks through `with_algorithms`.
    for prepare in [true, false] {
      let server = PreparedServerVerifier::builder(crl_roots());
      let server = if prepare {
        server
      } else {
        server.with_algorithms(crate::verify::SUPPORTED_ALGORITHMS)
      };
      let server = configure!(server, lists, policy).build().expect("server verifier");
      assert_eq!(
        format!("{:?}", server.verify_identity(&input)),
        format!("{:?}", stock.verify_identity(&input)),
        "{case} {prepare}"
      );
      let verifier = PreparedClientVerifier::builder(crl_roots());
      let verifier = if prepare {
        verifier
      } else {
        verifier.with_algorithms(crate::verify::SUPPORTED_ALGORITHMS)
      };
      let verifier = configure!(verifier, lists, policy).build().expect("client verifier");
      let actual = client_chain_authentication(Credential::P256, Arc::new(verifier), client, now);
      assert_eq!(format!("{actual:?}"), format!("{handshake:?}"), "{case} {prepare}");
    }
  }

  // A list that does not parse fails each builder with rustls's error.
  let malformed = [rustls::pki_types::CertificateRevocationListDer::from(vec![0x30, 0x00])];
  let expected = WebPkiServerVerifier::builder(crl_roots(), &provider)
    .with_crls(malformed.clone())
    .build()
    .map(|_| ());
  assert_matches!(
    expected,
    Err(rustls::client::VerifierBuilderError::InvalidCrl(
      CertRevocationListError::ParseError
    ))
  );
  for prepare in [true, false] {
    let server = PreparedServerVerifier::builder(crl_roots());
    let server = if prepare {
      server
    } else {
      server.with_algorithms(crate::verify::SUPPORTED_ALGORITHMS)
    };
    let client = PreparedClientVerifier::builder(crl_roots());
    let client = if prepare {
      client
    } else {
      client.with_algorithms(crate::verify::SUPPORTED_ALGORITHMS)
    };
    let server = server.with_crls(malformed.clone()).build().map(|_| ());
    let client = client.with_crls(malformed.clone()).build().map(|_| ());
    assert_eq!(format!("{server:?}"), format!("{expected:?}"), "{prepare}");
    assert_eq!(format!("{client:?}"), format!("{expected:?}"), "{prepare}");
  }
}

#[cfg(feature = "ecdsa-p256")]
#[test]
fn revocation_configuration_separates_resumption_domains() {
  use core::hash::Hasher;

  let lists = [crl_fixture!("root.crl"), crl_fixture!("intermediate.crl")];
  let hash = |builder: crate::verify::PreparedServerVerifierBuilder| {
    let mut hasher = std::hash::DefaultHasher::new();
    builder.build().expect("server verifier").hash_config(&mut hasher);
    hasher.finish()
  };
  let listed = hash(configure!(
    PreparedServerVerifier::builder(crl_roots()),
    lists,
    Policy::default()
  ));
  assert_eq!(
    listed,
    hash(configure!(
      PreparedServerVerifier::builder(crl_roots()),
      lists,
      Policy::default()
    ))
  );
  for other in [
    PreparedServerVerifier::builder(crl_roots()),
    configure!(
      PreparedServerVerifier::builder(crl_roots()),
      lists[..1],
      Policy::default()
    ),
    configure!(
      PreparedServerVerifier::builder(crl_roots()),
      lists,
      Policy {
        enforce_expiration: true,
        ..Policy::default()
      }
    ),
  ] {
    assert_ne!(hash(other), listed);
  }
}

#[cfg(feature = "ecdsa-p256")]
#[test]
fn prepared_client_verifier_admits_anonymous_clients_and_sends_chosen_hints() {
  let provider = super::tls::provider();
  let roots = || roots(Credential::P256);
  // Another root's subject, so the hint differs from the default.
  let hint = crl_roots().subjects().remove(0);
  let stock = WebPkiClientVerifier::builder(roots(), &provider)
    .allow_unauthenticated()
    .clear_root_hint_subjects()
    .add_root_hint_subjects([hint.clone()])
    .build()
    .expect("stock verifier");
  let prepared = PreparedClientVerifier::builder(roots())
    .allow_unauthenticated()
    .clear_root_hint_subjects()
    .add_root_hint_subjects([hint.clone()])
    .build()
    .expect("prepared verifier");
  assert_eq!(*prepared.root_hint_subjects(), [hint]);
  assert_eq!(prepared.root_hint_subjects(), stock.root_hint_subjects());
  assert!(!prepared.client_auth_mandatory());
  client_chain_authentication(Credential::P256, Arc::new(prepared), None, VALID).expect("anonymous client");

  // By default each root is a hint, and a client must authenticate.
  let mandatory = PreparedClientVerifier::new(roots()).expect("prepared verifier");
  let stock = WebPkiClientVerifier::builder(roots(), &provider)
    .build()
    .expect("stock verifier");
  assert_eq!(mandatory.root_hint_subjects(), stock.root_hint_subjects());
  let expected = client_chain_authentication(Credential::P256, Arc::new(stock), None, VALID);
  let actual = client_chain_authentication(Credential::P256, Arc::new(mandatory), None, VALID);
  assert!(actual.is_err());
  assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
}
