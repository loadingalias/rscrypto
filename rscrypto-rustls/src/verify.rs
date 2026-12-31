//! Certificate and TLS signature verification through rscrypto.

/// Enabled certificate algorithms and TLS signature-scheme mappings.
#[cfg(any(
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "rsa",
  feature = "ml-dsa",
  feature = "mldsa65-ed25519",
  feature = "mldsa65-ecdsa-p256"
))]
pub const SUPPORTED_ALGORITHMS: rustls::crypto::WebPkiSupportedAlgorithms = implementation::ALGORITHMS;

/// Enabled certificate algorithms, including encodings used only in certificate chains.
///
/// Use this list with [`rustls::crypto::WebPkiSupportedAlgorithms::new`] when selecting a subset
/// of the TLS signature schemes in [`SUPPORTED_ALGORITHMS`].
#[cfg(any(
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "rsa",
  feature = "ml-dsa",
  feature = "mldsa65-ed25519",
  feature = "mldsa65-ecdsa-p256"
))]
pub const ALL_ALGORITHMS: &[&dyn rustls::pki_types::SignatureVerificationAlgorithm] = implementation::ALL;

/// ML-DSA-87 alone, for certificate paths and CertificateVerify, as the CNSA 2.0 TLS profile requires.
#[cfg(all(
  feature = "os-entropy",
  feature = "hkdf",
  feature = "aes-gcm",
  feature = "ml-kem",
  feature = "ml-dsa"
))]
pub(crate) const CNSA2_ALGORITHMS: rustls::crypto::WebPkiSupportedAlgorithms = implementation::CNSA2;

/// Provisional `SignatureScheme` for `mldsa65_ed25519_sha512`
/// (draft-ietf-tls-composite-mldsa-00, `id-MLDSA65-Ed25519-SHA512`).
///
/// IANA has not assigned the composite codepoints. 0xFE41 lies in the
/// private-use range of RFC 8446, so the provider advertises no unassigned
/// value. The earlier individual draft (draft-reddy-tls-composite-mldsa,
/// revisions -00 through -05) gave this composite 0x090B, which IANA lists as
/// unassigned; this provider neither offers nor accepts it. The value will
/// change when IANA assigns one.
#[cfg(feature = "mldsa65-ed25519")]
pub const MLDSA65_ED25519_SHA512: rustls::crypto::SignatureScheme = rustls::crypto::SignatureScheme(0xfe41);

/// Provisional `SignatureScheme` for `mldsa65_ecdsa_secp256r1_sha512`
/// (draft-ietf-tls-composite-mldsa-00, `id-MLDSA65-ECDSA-P256-SHA512`).
///
/// IANA has not assigned the composite codepoints, and no earlier draft gave
/// this composite one. 0xFE40 lies in the private-use range of RFC 8446 and
/// is used by no known implementation; it will change when IANA assigns one.
#[cfg(feature = "mldsa65-ecdsa-p256")]
pub const MLDSA65_ECDSA_SECP256R1_SHA512: rustls::crypto::SignatureScheme = rustls::crypto::SignatureScheme(0xfe40);

/// Only the enabled composite ML-DSA schemes and certificate algorithms.
///
/// A relying party that installs this catalog accepts neither stand-alone
/// ML-DSA nor a traditional signature, so a peer cannot downgrade it to one
/// component, as section 5 of draft-ietf-tls-composite-mldsa-00 warns.
#[cfg(any(feature = "mldsa65-ed25519", feature = "mldsa65-ecdsa-p256"))]
pub const COMPOSITE_ALGORITHMS: rustls::crypto::WebPkiSupportedAlgorithms = implementation::COMPOSITE;
#[cfg(any(
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "rsa",
  feature = "ml-dsa",
  feature = "mldsa65-ed25519",
  feature = "mldsa65-ecdsa-p256"
))]
pub use verifiers::{
  PreparedClientVerifier, PreparedClientVerifierBuilder, PreparedServerVerifier, PreparedServerVerifierBuilder,
};

#[cfg(any(
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "rsa",
  feature = "ml-dsa",
  feature = "mldsa65-ed25519",
  feature = "mldsa65-ecdsa-p256"
))]
mod verifiers {
  //! Certificate verifiers that prepare operator-configured trust anchors once.
  //!
  //! Each verifier wraps rustls's WebPKI verifier for the same roots and algorithm catalog. A verifier with prepared
  //! anchors builds each chain through webpki with those keys and checks its own revocation lists, which it parses
  //! once. The wrapped verifier then holds no lists and checks only handshake signatures.
  //! Anchor preparation uses the exact public key bytes that webpki supplies for each trust anchor.
  //! Verifiers import peer keys per signature.

  use alloc::{borrow::Cow, sync::Arc, vec::Vec};
  use core::hash::{Hash, Hasher};

  use rustls::client::WebPkiServerVerifier;
  use rustls::client::danger::{HandshakeSignatureValid, ServerIdentity, ServerVerifier, SignatureVerificationInput};
  use rustls::crypto::{
    CryptoProvider, GetRandomFailed, Identity, SignatureScheme, VerifiedIdentity, WebPkiSupportedAlgorithms,
  };
  use rustls::enums::CertificateType;
  use rustls::error::{CertRevocationListError, CertificateError, ExtendedKeyPurpose, OtherError};
  use rustls::pki_types::{CertificateDer, CertificateRevocationListDer, SignatureVerificationAlgorithm, UnixTime};
  use rustls::server::danger::{ClientIdentity, ClientVerifier};
  use rustls::server::{VerifierBuilderError, WebPkiClientVerifier};
  use rustls::{DistinguishedName, Error, RootCertStore};
  use webpki::{
    CertRevocationList, EndEntityCert, ExpirationPolicy, ExtendedKeyUsage, InvalidNameContext, OwnedCertRevocationList,
    PathBuilder, RequiredEkuNotFoundContext, RevocationCheckDepth, RevocationOptionsBuilder, UnknownStatusPolicy,
  };

  use super::implementation::{Anchors, PreparedAlgorithm, prepared_algorithms};

  // Both peer roles must bind the same catalog to chain and handshake verification.
  macro_rules! verifier_constructors {
    ($builder:ident) => {
      /// Prepare P-256, P-384 and ML-DSA trust anchors for the default algorithm catalog.
      ///
      /// # Errors
      ///
      /// Returns [`VerifierBuilderError::NoRootAnchors`] for an empty store, as
      /// the wrapped builder does.
      pub fn new(roots: Arc<RootCertStore>) -> Result<Self, VerifierBuilderError> {
        Self::builder(roots).build()
      }

      /// Start a verifier for `roots` with prepared anchors, the default algorithm catalog, and no revocation lists.
      pub fn builder(roots: Arc<RootCertStore>) -> $builder {
        $builder::new(roots)
      }

      /// Bytes retained by prepared anchor keys and their lookup keys, excluding map overhead.
      ///
      /// On 64-bit targets: 1,425 per P-256 anchor, 2,001 per P-384 anchor, and
      /// 21,864, 38,888 or 68,200 per ML-DSA-44, 65 or 87 anchor.
      #[must_use]
      pub const fn retained_anchor_bytes(&self) -> usize {
        match &self.prepared {
          Some(anchors) => anchors.keys.retained_bytes(),
          None => 0,
        }
      }
    };
  }

  // The options that both builders share, named as rustls's builders name them.
  macro_rules! builder_options {
    () => {
      /// Prepare anchors for [`ALL_ALGORITHMS`](super::ALL_ALGORITHMS) and use `mapping` for TLS handshake signatures.
      ///
      /// # Errors
      ///
      /// Rustls rejects an empty mapping or an entry without algorithms with [`Error::ApiMisuse`].
      pub fn with_tls_signature_mapping(
        mut self,
        mapping: &'static [(
          SignatureScheme,
          &'static [&'static dyn SignatureVerificationAlgorithm],
        )],
      ) -> Result<Self, Error> {
        self.common.supported = WebPkiSupportedAlgorithms::new(super::ALL_ALGORITHMS, mapping)?;
        self.common.prepare = true;
        Ok(self)
      }

      /// Use the certificate algorithms and TLS signature schemes in `supported`.
      ///
      /// Rustls verifies each chain with the supplied catalog and checks the revocation lists. The verifier retains
      /// no prepared anchor keys. Use [`Self::with_tls_signature_mapping`] to restrict only handshake signatures.
      pub fn with_algorithms(mut self, supported: WebPkiSupportedAlgorithms) -> Self {
        self.common.supported = supported;
        self.common.prepare = false;
        self
      }

      /// Check the revocation status of each chain against `crls`. Each call appends lists.
      ///
      /// By default, each certificate except the trust anchor needs a status, a certificate with no known status is
      /// rejected, and a list past its next update still applies.
      pub fn with_crls(mut self, crls: impl IntoIterator<Item = CertificateRevocationListDer<'static>>) -> Self {
        self.common.revocation.crls.extend(crls);
        self
      }

      /// Check the revocation status of the end-entity certificate only.
      pub fn only_check_end_entity_revocation(mut self) -> Self {
        self.common.revocation.end_entity_only = true;
        self
      }

      /// Accept a certificate whose revocation status no list gives.
      pub fn allow_unknown_revocation_status(mut self) -> Self {
        self.common.revocation.allow_unknown = true;
        self
      }

      /// Reject a chain when a list that gives a status is before its issue time or past its next update.
      pub fn enforce_revocation_expiration(mut self) -> Self {
        self.common.revocation.enforce_expiration = true;
        self
      }
    };
  }

  // Build the wrapped verifier and, when anchors are prepared, the anchors and the parsed lists.
  macro_rules! build {
    ($verifier:ident, $common:expr, $stock:ident, |$builder:ident| $configure:expr) => {{
      let Common {
        roots,
        supported,
        prepare,
        revocation,
      } = $common;
      let provider = verification_provider(supported);
      let $builder = $stock::builder(Arc::clone(&roots), &provider);
      let builder = $configure;
      if !prepare {
        let RevocationConfig {
          crls,
          end_entity_only,
          allow_unknown,
          enforce_expiration,
        } = revocation;
        let mut builder = builder.with_crls(crls);
        if end_entity_only {
          builder = builder.only_check_end_entity_revocation();
        }
        if allow_unknown {
          builder = builder.allow_unknown_revocation_status();
        }
        if enforce_expiration {
          builder = builder.enforce_revocation_expiration();
        }
        return Ok($verifier {
          stock: builder.build()?,
          prepared: None,
        });
      }
      let stock = builder.build()?;
      // Rustls parses each list with the same webpki call. For a list that webpki rejects, rustls's builder
      // supplies the exact error.
      let revocation = revocation.parse(|crl, error| {
        match $stock::builder(Arc::clone(&roots), &provider).with_crls([crl]).build() {
          Err(rejected) => rejected,
          Ok(_) => VerifierBuilderError::InvalidCrl(CertRevocationListError::Other(OtherError::new(error))),
        }
      })?;
      Ok($verifier {
        stock,
        prepared: Some(PreparedAnchors {
          keys: Anchors::new(&roots),
          roots,
          revocation,
        }),
      })
    }};
  }

  /// Verifies server certificates and can prepare trusted P-256, P-384 and ML-DSA keys.
  ///
  /// Validation, name checks, revocation checks, errors and signature schemes match [`WebPkiServerVerifier`] with the
  /// same roots, algorithm catalog and revocation configuration. Configuration hashing covers the same settings.
  /// Install it with `ClientConfig::builder(..).dangerous().with_custom_certificate_verifier`.
  #[derive(Debug)]
  pub struct PreparedServerVerifier {
    stock: WebPkiServerVerifier,
    prepared: Option<PreparedAnchors>,
  }

  impl PreparedServerVerifier {
    verifier_constructors!(PreparedServerVerifierBuilder);
  }

  /// Builds a [`PreparedServerVerifier`]. Start with [`PreparedServerVerifier::builder`].
  #[derive(Debug)]
  #[must_use]
  pub struct PreparedServerVerifierBuilder {
    common: Common,
  }

  impl PreparedServerVerifierBuilder {
    fn new(roots: Arc<RootCertStore>) -> Self {
      Self {
        common: Common::new(roots),
      }
    }

    builder_options!();

    /// Build the verifier.
    ///
    /// # Errors
    ///
    /// Returns rustls's [`VerifierBuilderError`] for an empty root store or a revocation list that does not parse.
    pub fn build(self) -> Result<PreparedServerVerifier, VerifierBuilderError> {
      build!(PreparedServerVerifier, self.common, WebPkiServerVerifier, |builder| {
        builder
      })
    }
  }

  impl ServerVerifier for PreparedServerVerifier {
    fn verify_identity<'a>(&self, identity: &ServerIdentity<'a, '_>) -> Result<VerifiedIdentity<'a>, Error> {
      let (Some(anchors), Identity::X509(certificates)) = (&self.prepared, identity.identity) else {
        return self.stock.verify_identity(identity);
      };
      let cert = EndEntityCert::try_from(&certificates.end_entity).map_err(rejection)?;
      let expiry = anchors
        .verify(
          &cert,
          &certificates.intermediates,
          &ExtendedKeyUsage::SERVER_AUTH,
          identity.now,
        )
        .map_err(rejection)?;
      cert
        .verify_is_valid_for_subject_name(identity.server_name)
        .map_err(rejection)?;
      Ok(VerifiedIdentity::assertion(identity.identity.clone(), Some(expiry)))
    }

    fn verify_tls12_signature(&self, input: &SignatureVerificationInput<'_>) -> Result<HandshakeSignatureValid, Error> {
      self.stock.verify_tls12_signature(input)
    }

    fn verify_tls13_signature(&self, input: &SignatureVerificationInput<'_>) -> Result<HandshakeSignatureValid, Error> {
      self.stock.verify_tls13_signature(input)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
      self.stock.supported_verify_schemes()
    }

    fn request_ocsp_response(&self) -> bool {
      self.stock.request_ocsp_response()
    }

    fn supported_certificate_types(&self) -> &'static [CertificateType] {
      self.stock.supported_certificate_types()
    }

    fn root_hint_subjects(&self) -> Option<Arc<[DistinguishedName]>> {
      self.stock.root_hint_subjects()
    }

    fn hash_config(&self, mut h: &mut dyn Hasher) {
      self.stock.hash_config(h);
      // The wrapped verifier holds no lists when anchors are prepared.
      if let Some(anchors) = &self.prepared {
        anchors.revocation.hash(&mut h);
      }
    }
  }

  /// Verifies client certificates and can prepare trusted P-256, P-384 and ML-DSA keys.
  ///
  /// Results, errors, revocation checks, root hints, signature schemes and the client-authentication policy are those
  /// of [`WebPkiClientVerifier`] with the same configuration. Client authentication is mandatory unless the builder
  /// allows anonymous clients.
  /// Install it with `ServerConfig::builder(..).with_client_cert_verifier`.
  #[derive(Debug)]
  pub struct PreparedClientVerifier {
    stock: WebPkiClientVerifier,
    prepared: Option<PreparedAnchors>,
  }

  impl PreparedClientVerifier {
    verifier_constructors!(PreparedClientVerifierBuilder);
  }

  /// Builds a [`PreparedClientVerifier`]. Start with [`PreparedClientVerifier::builder`].
  #[derive(Debug)]
  #[must_use]
  pub struct PreparedClientVerifierBuilder {
    common: Common,
    anonymous: bool,
    clear_hints: bool,
    hints: Vec<DistinguishedName>,
  }

  impl PreparedClientVerifierBuilder {
    fn new(roots: Arc<RootCertStore>) -> Self {
      Self {
        common: Common::new(roots),
        anonymous: false,
        clear_hints: false,
        hints: Vec::new(),
      }
    }

    builder_options!();

    /// Accept clients that present no certificate. A presented certificate must still verify.
    pub fn allow_unauthenticated(mut self) -> Self {
      self.anonymous = true;
      self
    }

    /// Send no trust-anchor subjects to clients, so that each client chooses its certificate freely.
    ///
    /// By default, the verifier sends the subject of each root.
    pub fn clear_root_hint_subjects(mut self) -> Self {
      self.clear_hints = true;
      self.hints.clear();
      self
    }

    /// Add `subjects` to the trust-anchor subjects that the verifier sends to clients.
    pub fn add_root_hint_subjects(mut self, subjects: impl IntoIterator<Item = DistinguishedName>) -> Self {
      self.hints.extend(subjects);
      self
    }

    /// Build the verifier.
    ///
    /// # Errors
    ///
    /// Returns rustls's [`VerifierBuilderError`] for an empty root store or a revocation list that does not parse.
    pub fn build(self) -> Result<PreparedClientVerifier, VerifierBuilderError> {
      let Self {
        common,
        anonymous,
        clear_hints,
        hints,
      } = self;
      build!(PreparedClientVerifier, common, WebPkiClientVerifier, |builder| {
        let mut builder = if clear_hints {
          builder.clear_root_hint_subjects()
        } else {
          builder
        };
        builder = builder.add_root_hint_subjects(hints);
        if anonymous {
          builder.allow_unauthenticated()
        } else {
          builder
        }
      })
    }
  }

  impl ClientVerifier for PreparedClientVerifier {
    fn verify_identity<'a>(&self, identity: &ClientIdentity<'a, '_>) -> Result<VerifiedIdentity<'a>, Error> {
      let (Some(anchors), Identity::X509(certificates)) = (&self.prepared, identity.identity) else {
        return self.stock.verify_identity(identity);
      };
      let cert = EndEntityCert::try_from(&certificates.end_entity).map_err(rejection)?;
      let expiry = anchors
        .verify(
          &cert,
          &certificates.intermediates,
          &ExtendedKeyUsage::CLIENT_AUTH,
          identity.now,
        )
        .map_err(rejection)?;
      Ok(VerifiedIdentity::assertion(identity.identity.clone(), Some(expiry)))
    }

    fn verify_tls12_signature(&self, input: &SignatureVerificationInput<'_>) -> Result<HandshakeSignatureValid, Error> {
      self.stock.verify_tls12_signature(input)
    }

    fn verify_tls13_signature(&self, input: &SignatureVerificationInput<'_>) -> Result<HandshakeSignatureValid, Error> {
      self.stock.verify_tls13_signature(input)
    }

    fn root_hint_subjects(&self) -> Arc<[DistinguishedName]> {
      self.stock.root_hint_subjects()
    }

    fn client_auth_mandatory(&self) -> bool {
      self.stock.client_auth_mandatory()
    }

    fn offer_client_auth(&self) -> bool {
      self.stock.offer_client_auth()
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
      self.stock.supported_verify_schemes()
    }

    fn choose_certificate_type(&self, offered: &[CertificateType]) -> Option<CertificateType> {
      self.stock.choose_certificate_type(offered)
    }
  }

  /// The configuration that both builders share.
  #[derive(Debug)]
  struct Common {
    roots: Arc<RootCertStore>,
    supported: WebPkiSupportedAlgorithms,
    prepare: bool,
    revocation: RevocationConfig,
  }

  impl Common {
    fn new(roots: Arc<RootCertStore>) -> Self {
      Self {
        roots,
        supported: super::SUPPORTED_ALGORITHMS,
        prepare: true,
        revocation: RevocationConfig::default(),
      }
    }
  }

  /// Revocation lists and policies as the builder options set them. The defaults are rustls's.
  #[derive(Debug, Default)]
  struct RevocationConfig {
    crls: Vec<CertificateRevocationListDer<'static>>,
    end_entity_only: bool,
    allow_unknown: bool,
    enforce_expiration: bool,
  }

  impl RevocationConfig {
    fn parse(
      self,
      reject: impl Fn(CertificateRevocationListDer<'static>, webpki::Error) -> VerifierBuilderError,
    ) -> Result<Revocation, VerifierBuilderError> {
      let crls = self
        .crls
        .into_iter()
        .map(|crl| match OwnedCertRevocationList::from_der(crl.as_ref()) {
          Ok(parsed) => Ok(parsed.into()),
          Err(error) => Err(reject(crl, error)),
        })
        .collect::<Result<_, _>>()?;
      Ok(Revocation {
        crls,
        depth: if self.end_entity_only {
          RevocationCheckDepth::EndEntity
        } else {
          RevocationCheckDepth::Chain
        },
        status: if self.allow_unknown {
          UnknownStatusPolicy::Allow
        } else {
          UnknownStatusPolicy::Deny
        },
        expiration: if self.enforce_expiration {
          ExpirationPolicy::Enforce
        } else {
          ExpirationPolicy::Ignore
        },
      })
    }
  }

  /// Parsed revocation lists and the policies that apply them.
  #[derive(Debug, Hash)]
  struct Revocation {
    crls: Vec<CertRevocationList<'static>>,
    depth: RevocationCheckDepth,
    status: UnknownStatusPolicy,
    expiration: ExpirationPolicy,
  }

  #[derive(Debug)]
  struct PreparedAnchors {
    roots: Arc<RootCertStore>,
    keys: Anchors,
    revocation: Revocation,
  }

  impl PreparedAnchors {
    /// Build a path from `cert` to a root through the prepared keys, and check the revocation lists along it.
    /// Returns the earliest expiry of the certificates in the path.
    fn verify(
      &self,
      cert: &EndEntityCert<'_>,
      intermediates: &[CertificateDer<'_>],
      usage: &ExtendedKeyUsage,
      now: UnixTime,
    ) -> Result<UnixTime, webpki::Error> {
      let algorithms = prepared_algorithms(&self.keys);
      let algorithms = references(&algorithms);
      let crls = self.revocation.crls.iter().collect::<Vec<_>>();
      // Webpki refuses an empty list set, so no lists means no revocation check.
      let revocation = RevocationOptionsBuilder::new(&crls).ok().map(|options| {
        options
          .with_depth(self.revocation.depth)
          .with_status_policy(self.revocation.status)
          .with_expiration_policy(self.revocation.expiration)
          .build()
      });
      PathBuilder::new(&[intermediates], revocation, usage, &algorithms, &self.roots.roots)
        .build(cert, now)
        .map(|path| path.not_after())
    }
  }

  /// Rustls's error for a webpki error. Rustls keeps its mapping private, so this function repeats it.
  fn rejection(error: webpki::Error) -> Error {
    use webpki::Error as Webpki;
    let purpose = |values: Vec<usize>| match &*values {
      ExtendedKeyUsage::CLIENT_AUTH_REPR => ExtendedKeyPurpose::ClientAuth,
      ExtendedKeyUsage::SERVER_AUTH_REPR => ExtendedKeyPurpose::ServerAuth,
      _ => ExtendedKeyPurpose::Other(values),
    };
    match error {
      Webpki::BadDer | Webpki::BadDerTime | Webpki::TrailingData(_) => CertificateError::BadEncoding.into(),
      Webpki::CertNotValidYet { time, not_before } => CertificateError::NotValidYetContext { time, not_before }.into(),
      Webpki::CertExpired { time, not_after } => CertificateError::ExpiredContext { time, not_after }.into(),
      Webpki::InvalidCertValidity => CertificateError::Expired.into(),
      Webpki::UnknownIssuer => CertificateError::UnknownIssuer.into(),
      Webpki::IssuerNotCertSigner => CertificateError::IssuerKeyUsageMissingCertSign.into(),
      Webpki::CertNotValidForName(InvalidNameContext { expected, presented }) => {
        CertificateError::NotValidForNameContext { expected, presented }.into()
      }
      Webpki::InvalidSignatureForPublicKey => CertificateError::BadSignature.into(),
      Webpki::UnsupportedSignatureAlgorithm(context) => CertificateError::UnsupportedSignatureAlgorithm {
        signature_algorithm_id: context.signature_algorithm_id,
        supported_algorithms: context.supported_algorithms,
      }
      .into(),
      Webpki::UnsupportedSignatureAlgorithmForPublicKey(context) => {
        CertificateError::UnsupportedSignatureAlgorithmForPublicKey {
          signature_algorithm_id: context.signature_algorithm_id,
          public_key_algorithm_id: context.public_key_algorithm_id,
        }
        .into()
      }
      Webpki::RequiredEkuNotFound(RequiredEkuNotFoundContext { required, present }) => {
        CertificateError::InvalidPurposeContext {
          required: purpose(required.oid_values().collect()),
          presented: present.into_iter().map(purpose).collect(),
        }
        .into()
      }
      Webpki::CertRevoked | Webpki::CertDistrusted => CertificateError::Revoked.into(),
      Webpki::UnknownRevocationStatus => CertificateError::UnknownRevocationStatus.into(),
      Webpki::CrlExpired { time, next_update } => {
        CertificateError::ExpiredRevocationListContext { time, next_update }.into()
      }
      Webpki::CrlNotValidYet { time, this_update } => {
        CertificateError::NotValidYetRevocationListContext { time, this_update }.into()
      }
      Webpki::IssuerNotCrlSigner => CertRevocationListError::IssuerInvalidForCrl.into(),
      Webpki::InvalidCrlSignatureForPublicKey => CertRevocationListError::BadSignature.into(),
      Webpki::UnsupportedCrlSignatureAlgorithm(context) => CertRevocationListError::UnsupportedSignatureAlgorithm {
        signature_algorithm_id: context.signature_algorithm_id,
        supported_algorithms: context.supported_algorithms,
      }
      .into(),
      Webpki::UnsupportedCrlSignatureAlgorithmForPublicKey(context) => {
        CertRevocationListError::UnsupportedSignatureAlgorithmForPublicKey {
          signature_algorithm_id: context.signature_algorithm_id,
          public_key_algorithm_id: context.public_key_algorithm_id,
        }
        .into()
      }
      error => CertificateError::Other(OtherError::new(error)).into(),
    }
  }

  fn references<'a, const N: usize>(
    algorithms: &'a [PreparedAlgorithm<'_>; N],
  ) -> [&'a dyn SignatureVerificationAlgorithm; N] {
    algorithms
      .each_ref()
      .map(|algorithm| algorithm as &dyn SignatureVerificationAlgorithm)
  }

  // The wrapped builders read only `signature_verification_algorithms`. The
  // other fields are inert so this provider can never negotiate or sign.
  fn verification_provider(supported: WebPkiSupportedAlgorithms) -> CryptoProvider {
    CryptoProvider {
      tls12_cipher_suites: Cow::Borrowed(&[]),
      tls13_cipher_suites: Cow::Borrowed(&[]),
      kx_groups: Cow::Borrowed(&[]),
      signature_verification_algorithms: supported,
      secure_random: &NoRandom,
      key_provider: &crate::client::NoKeys,
      ticketer_factory: &crate::client::NoTickets,
    }
  }

  #[derive(Debug)]
  struct NoRandom;

  impl rustls::crypto::SecureRandom for NoRandom {
    fn fill(&self, _: &mut [u8]) -> Result<(), GetRandomFailed> {
      Err(GetRandomFailed)
    }
  }
}

#[cfg(any(
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "rsa",
  feature = "ml-dsa",
  feature = "mldsa65-ed25519",
  feature = "mldsa65-ecdsa-p256"
))]
mod implementation {

  #[cfg(feature = "ml-dsa")]
  use alloc::alloc::Global;
  #[cfg(any(feature = "ecdsa-p256", feature = "ecdsa-p384", feature = "ml-dsa"))]
  use alloc::boxed::Box;
  #[cfg(feature = "ecdsa-p256")]
  use rscrypto::{EcdsaP256PreparedPublicKey, EcdsaP256PublicKey, EcdsaP256Signature};
  #[cfg(feature = "ecdsa-p384")]
  use rscrypto::{EcdsaP384PreparedPublicKey, EcdsaP384PublicKey, EcdsaP384Signature};
  #[cfg(feature = "ed25519")]
  use rscrypto::{Ed25519PublicKey, Ed25519Signature};
  #[cfg(feature = "ml-dsa")]
  use rscrypto::{
    MlDsa44PreparedPublicKey, MlDsa44PreparedPublicKeyStorage, MlDsa65PreparedPublicKey,
    MlDsa65PreparedPublicKeyStorage, MlDsa87PreparedPublicKey, MlDsa87PreparedPublicKeyStorage,
  };
  #[cfg(feature = "mldsa65-ecdsa-p256")]
  use rscrypto::{MlDsa65EcdsaP256PublicKey, MlDsa65EcdsaP256Signature};
  #[cfg(feature = "mldsa65-ed25519")]
  use rscrypto::{MlDsa65Ed25519PublicKey, MlDsa65Ed25519Signature};
  #[cfg(feature = "rsa")]
  use rscrypto::{RsaPublicKey, RsaPublicKeyPolicy, RsaSignatureProfile};
  use rustls::RootCertStore;
  use rustls::crypto::SignatureScheme;
  use rustls::crypto::WebPkiSupportedAlgorithms;
  #[cfg(any(
    feature = "ecdsa-p256",
    feature = "ecdsa-p384",
    feature = "ed25519",
    feature = "rsa",
    feature = "ml-dsa"
  ))]
  use rustls::pki_types::alg_id;
  use rustls::pki_types::{AlgorithmIdentifier, InvalidSignature, SignatureVerificationAlgorithm};
  #[cfg(any(feature = "ecdsa-p256", feature = "ecdsa-p384", feature = "ml-dsa"))]
  use std::collections::HashMap;
  #[derive(Clone, Copy, Debug)]
  enum Operation {
    #[cfg(feature = "ecdsa-p256")]
    P256Sha256,
    #[cfg(feature = "ecdsa-p256")]
    P256Sha384,
    #[cfg(feature = "ecdsa-p384")]
    P384Sha256,
    #[cfg(feature = "ecdsa-p384")]
    P384Sha384,
    #[cfg(feature = "ed25519")]
    Ed25519,
    #[cfg(feature = "rsa")]
    Rsa(SignatureScheme),
    #[cfg(feature = "ml-dsa")]
    MlDsa(SignatureScheme),
    #[cfg(feature = "mldsa65-ed25519")]
    MlDsa65Ed25519,
    #[cfg(feature = "mldsa65-ecdsa-p256")]
    MlDsa65EcdsaP256,
  }

  #[derive(Clone, Copy, Debug)]
  struct Algorithm {
    public_key: AlgorithmIdentifier,
    signature: AlgorithmIdentifier,
    operation: Operation,
  }

  impl SignatureVerificationAlgorithm for Algorithm {
    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
      self.public_key
    }

    fn signature_alg_id(&self) -> AlgorithmIdentifier {
      self.signature
    }

    fn verify_signature(&self, key: &[u8], message: &[u8], signature: &[u8]) -> Result<(), InvalidSignature> {
      verify(self.operation, None, key, message, signature)
    }
  }

  /// Verify with the key prepared from exactly `key`'s bytes when `anchors`
  /// holds one; otherwise import `key` for this signature. Both paths reach the
  /// same decision. Each family verifies in its own function, never inlined
  /// here, so the stack holds only one family's key and signature: an inlined
  /// family would keep its slots in this frame below every other family.
  fn verify(
    operation: Operation,
    anchors: Option<&Anchors>,
    key: &[u8],
    message: &[u8],
    signature: &[u8],
  ) -> Result<(), InvalidSignature> {
    let _ = anchors;
    match operation {
      #[cfg(feature = "ecdsa-p256")]
      Operation::P256Sha256 | Operation::P256Sha384 => verify_p256(operation, anchors, key, message, signature),
      #[cfg(feature = "ecdsa-p384")]
      Operation::P384Sha256 | Operation::P384Sha384 => verify_p384(operation, anchors, key, message, signature),
      #[cfg(feature = "ed25519")]
      Operation::Ed25519 => verify_ed25519(key, message, signature),
      #[cfg(feature = "ml-dsa")]
      Operation::MlDsa(SignatureScheme::ML_DSA_44) => verify_ml_dsa_44(anchors, key, message, signature),
      #[cfg(feature = "ml-dsa")]
      Operation::MlDsa(SignatureScheme::ML_DSA_65) => verify_ml_dsa_65(anchors, key, message, signature),
      #[cfg(feature = "ml-dsa")]
      Operation::MlDsa(_) => verify_ml_dsa_87(anchors, key, message, signature),
      #[cfg(feature = "mldsa65-ed25519")]
      Operation::MlDsa65Ed25519 => verify_mldsa65_ed25519(key, message, signature),
      #[cfg(feature = "mldsa65-ecdsa-p256")]
      Operation::MlDsa65EcdsaP256 => verify_mldsa65_ecdsa_p256(key, message, signature),
      #[cfg(feature = "rsa")]
      Operation::Rsa(scheme) => verify_rsa(scheme, key, message, signature),
    }
  }

  #[cfg(feature = "ecdsa-p256")]
  #[inline(never)]
  fn verify_p256(
    operation: Operation,
    anchors: Option<&Anchors>,
    key: &[u8],
    message: &[u8],
    signature: &[u8],
  ) -> Result<(), InvalidSignature> {
    let signature = EcdsaP256Signature::from_der(signature).map_err(|_| InvalidSignature)?;
    match (anchors.and_then(|anchors| anchors.p256.get(key)), operation) {
      (Some(prepared), Operation::P256Sha256) => prepared.verify(message, &signature),
      (Some(prepared), _) => prepared.verify_sha384(message, &signature),
      // A key that is not a prepared anchor verifies once, so it builds no table.
      (None, operation) => {
        let key = EcdsaP256PublicKey::from_sec1_bytes(key).map_err(|_| InvalidSignature)?;
        if matches!(operation, Operation::P256Sha256) {
          key.verify(message, &signature)
        } else {
          key.verify_sha384(message, &signature)
        }
      }
    }
    .map_err(|_| InvalidSignature)
  }

  #[cfg(feature = "ecdsa-p384")]
  #[inline(never)]
  fn verify_p384(
    operation: Operation,
    anchors: Option<&Anchors>,
    key: &[u8],
    message: &[u8],
    signature: &[u8],
  ) -> Result<(), InvalidSignature> {
    let signature = EcdsaP384Signature::from_der(signature).map_err(|_| InvalidSignature)?;
    match (anchors.and_then(|anchors| anchors.p384.get(key)), operation) {
      (Some(prepared), Operation::P384Sha384) => prepared.verify(message, &signature),
      (Some(prepared), _) => prepared.verify_sha256(message, &signature),
      // A key that is not a prepared anchor verifies once, so it builds no table.
      (None, operation) => {
        let key = EcdsaP384PublicKey::from_sec1_bytes(key).map_err(|_| InvalidSignature)?;
        if matches!(operation, Operation::P384Sha384) {
          key.verify(message, &signature)
        } else {
          key.verify_sha256(message, &signature)
        }
      }
    }
    .map_err(|_| InvalidSignature)
  }

  #[cfg(feature = "ed25519")]
  #[inline(never)]
  fn verify_ed25519(key: &[u8], message: &[u8], signature: &[u8]) -> Result<(), InvalidSignature> {
    let signature = Ed25519Signature::from_bytes(signature.try_into().map_err(|_| InvalidSignature)?);
    let key = Ed25519PublicKey::from_bytes(key.try_into().map_err(|_| InvalidSignature)?);
    key.verify(message, &signature).map_err(|_| InvalidSignature)
  }

  /// One function per ML-DSA parameter set, for the same reason as [`verify`].
  #[cfg(feature = "ml-dsa")]
  macro_rules! verify_ml_dsa {
    ($name:ident, $public:ident, $signature:ident, $prepared:ident) => {
      #[inline(never)]
      fn $name(
        anchors: Option<&Anchors>,
        key: &[u8],
        message: &[u8],
        signature: &[u8],
      ) -> Result<(), InvalidSignature> {
        let signature = rscrypto::$signature::try_from_slice(signature).map_err(|_| InvalidSignature)?;
        match anchors.and_then(|anchors| anchors.$prepared.get(key)) {
          Some(prepared) => prepared.verify(message, &signature),
          None => rscrypto::$public::try_from_slice(key)
            .map_err(|_| InvalidSignature)?
            .verify(message, &signature),
        }
        .map_err(|_| InvalidSignature)
      }
    };
  }

  #[cfg(feature = "ml-dsa")]
  verify_ml_dsa!(verify_ml_dsa_44, MlDsa44PublicKey, MlDsa44Signature, ml_dsa_44);
  #[cfg(feature = "ml-dsa")]
  verify_ml_dsa!(verify_ml_dsa_65, MlDsa65PublicKey, MlDsa65Signature, ml_dsa_65);
  #[cfg(feature = "ml-dsa")]
  verify_ml_dsa!(verify_ml_dsa_87, MlDsa87PublicKey, MlDsa87Signature, ml_dsa_87);

  // Composite ML-DSA uses the empty context in TLS. Peer and anchor keys
  // import per signature; both components must verify.
  #[cfg(feature = "mldsa65-ed25519")]
  #[inline(never)]
  fn verify_mldsa65_ed25519(key: &[u8], message: &[u8], signature: &[u8]) -> Result<(), InvalidSignature> {
    let signature = MlDsa65Ed25519Signature::try_from_slice(signature).map_err(|_| InvalidSignature)?;
    MlDsa65Ed25519PublicKey::try_from_slice(key)
      .map_err(|_| InvalidSignature)?
      .verify(message, &signature)
      .map_err(|_| InvalidSignature)
  }

  #[cfg(feature = "mldsa65-ecdsa-p256")]
  #[inline(never)]
  fn verify_mldsa65_ecdsa_p256(key: &[u8], message: &[u8], signature: &[u8]) -> Result<(), InvalidSignature> {
    let signature = MlDsa65EcdsaP256Signature::try_from_slice(signature).map_err(|_| InvalidSignature)?;
    MlDsa65EcdsaP256PublicKey::try_from_slice(key)
      .map_err(|_| InvalidSignature)?
      .verify(message, &signature)
      .map_err(|_| InvalidSignature)
  }

  #[cfg(feature = "rsa")]
  #[inline(never)]
  fn verify_rsa(scheme: SignatureScheme, key: &[u8], message: &[u8], signature: &[u8]) -> Result<(), InvalidSignature> {
    // Preserve the deployed WebPKI policy, independently of the stricter
    // policy for new TLS signing keys. Bound the public exponent's work.
    let policy = RsaPublicKeyPolicy::modulus_2048_to_8192().allow_legacy_odd_exponents();
    let signature_lengths = policy.min_modulus_bits().div_ceil(8)..=policy.max_modulus_bits().div_ceil(8);
    if !signature_lengths.contains(&signature.len()) {
      return Err(InvalidSignature);
    }
    let key = RsaPublicKey::from_pkcs1_der_with_policy(key, &policy).map_err(|_| InvalidSignature)?;
    if key.public_exponent().as_u64() >= 1u64 << 33 {
      return Err(InvalidSignature);
    }
    let profile = RsaSignatureProfile::from_tls_certificate_signature_scheme(u16::from_be_bytes(scheme.to_array()))
      .map_err(|_| InvalidSignature)?;
    key
      .verify_signature(profile, message, signature)
      .map_err(|_| InvalidSignature)
  }

  /// Verification keys prepared once from operator-configured trust anchors.
  ///
  /// Each map is keyed by the anchor's exact subjectPublicKey bytes, which
  /// webpki passes back unchanged when that anchor issues a certificate.
  /// Peer-supplied keys are never inserted. ECDSA preparation builds a per-key
  /// table, and ML-DSA preparation expands the matrix and transformed key;
  /// RSA and Ed25519 anchors keep the import path.
  #[derive(Debug, Default)]
  pub(super) struct Anchors {
    #[cfg(feature = "ecdsa-p256")]
    p256: HashMap<Box<[u8]>, EcdsaP256PreparedPublicKey>,
    #[cfg(feature = "ecdsa-p384")]
    p384: HashMap<Box<[u8]>, EcdsaP384PreparedPublicKey>,
    #[cfg(feature = "ml-dsa")]
    ml_dsa_44: HashMap<Box<[u8]>, MlDsa44PreparedPublicKey<Box<MlDsa44PreparedPublicKeyStorage>>>,
    #[cfg(feature = "ml-dsa")]
    ml_dsa_65: HashMap<Box<[u8]>, MlDsa65PreparedPublicKey<Box<MlDsa65PreparedPublicKeyStorage>>>,
    #[cfg(feature = "ml-dsa")]
    ml_dsa_87: HashMap<Box<[u8]>, MlDsa87PreparedPublicKey<Box<MlDsa87PreparedPublicKeyStorage>>>,
    retained: usize,
  }

  impl Anchors {
    pub(super) fn new(roots: &RootCertStore) -> Self {
      let mut anchors = Self::default();
      for anchor in &roots.roots {
        // Anchors that do not parse or import stay on the import path, where
        // webpki and the algorithm accept or reject them.
        if let Some((algorithm, key)) = spki_parts(anchor.subject_public_key_info.as_ref()) {
          anchors.insert(algorithm, key);
        }
      }
      anchors
    }

    fn insert(&mut self, algorithm: &[u8], key: &[u8]) {
      let _ = (algorithm, key);
      #[cfg(feature = "ecdsa-p256")]
      if algorithm == alg_id::ECDSA_P256.as_ref()
        && let Ok(public) = EcdsaP256PublicKey::from_sec1_bytes(key)
        && self.p256.insert(key.into(), public.prepare()).is_none()
      {
        self.retained = self
          .retained
          .strict_add(key.len())
          .strict_add(size_of::<EcdsaP256PreparedPublicKey>());
      }
      #[cfg(feature = "ecdsa-p384")]
      if algorithm == alg_id::ECDSA_P384.as_ref()
        && let Ok(public) = EcdsaP384PublicKey::from_sec1_bytes(key)
        && self.p384.insert(key.into(), public.prepare()).is_none()
      {
        self.retained = self
          .retained
          .strict_add(key.len())
          .strict_add(size_of::<EcdsaP384PreparedPublicKey>());
      }
      #[cfg(feature = "ml-dsa")]
      {
        macro_rules! prepare {
          ($algorithm:ident, $map:ident, $public:ident, $storage:ident) => {
            if algorithm == alg_id::$algorithm.as_ref()
              && let Ok(public) = rscrypto::$public::try_from_slice(key)
              && let Ok(prepared) = public.prepare_in(Global)
              && self.$map.insert(key.into(), prepared).is_none()
            {
              self.retained = self
                .retained
                .strict_add(key.len())
                .strict_add(size_of::<Box<$storage>>())
                .strict_add(size_of::<$storage>());
            }
          };
        }
        prepare!(ML_DSA_44, ml_dsa_44, MlDsa44PublicKey, MlDsa44PreparedPublicKeyStorage);
        prepare!(ML_DSA_65, ml_dsa_65, MlDsa65PublicKey, MlDsa65PreparedPublicKeyStorage);
        prepare!(ML_DSA_87, ml_dsa_87, MlDsa87PublicKey, MlDsa87PreparedPublicKeyStorage);
      }
    }

    /// Bytes retained by prepared keys and their lookup keys, excluding map overhead.
    pub(super) const fn retained_bytes(&self) -> usize {
      self.retained
    }
  }

  /// Split DER SubjectPublicKeyInfo contents into the AlgorithmIdentifier
  /// contents and the BIT STRING key bytes, as webpki does for trust anchors.
  fn spki_parts(spki: &[u8]) -> Option<(&[u8], &[u8])> {
    fn element(input: &[u8], tag: u8) -> Option<(&[u8], &[u8])> {
      let (&found, rest) = input.split_first()?;
      let (&first, rest) = rest.split_first()?;
      let (length, rest) = match first {
        0x00..=0x7f => (usize::from(first), rest),
        0x81 => {
          let (&length, rest) = rest.split_first()?;
          (length >= 0x80).then_some((usize::from(length), rest))?
        }
        0x82 => {
          let (length, rest) = rest.split_first_chunk::<2>()?;
          let length = usize::from(u16::from_be_bytes(*length));
          (length >= 0x100).then_some((length, rest))?
        }
        _ => return None,
      };
      (found == tag && rest.len() >= length).then(|| rest.split_at(length))
    }
    let (algorithm, rest) = element(spki, 0x30)?;
    let (key, rest) = element(rest, 0x03)?;
    let (&unused_bits, key) = key.split_first()?;
    (rest.is_empty() && unused_bits == 0).then_some((algorithm, key))
  }

  /// One of this crate's algorithms, consulting prepared anchors before import.
  #[derive(Debug)]
  pub(super) struct PreparedAlgorithm<'a> {
    algorithm: &'static Algorithm,
    anchors: &'a Anchors,
  }

  impl SignatureVerificationAlgorithm for PreparedAlgorithm<'_> {
    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
      self.algorithm.public_key
    }

    fn signature_alg_id(&self) -> AlgorithmIdentifier {
      self.algorithm.signature
    }

    fn verify_signature(&self, key: &[u8], message: &[u8], signature: &[u8]) -> Result<(), InvalidSignature> {
      verify(self.algorithm.operation, Some(self.anchors), key, message, signature)
    }
  }

  /// This crate's certificate algorithms, in [`ALL`]'s order, over `anchors`.
  pub(super) fn prepared_algorithms(anchors: &Anchors) -> [PreparedAlgorithm<'_>; ALL.len()] {
    CONCRETE.map(|algorithm| PreparedAlgorithm { algorithm, anchors })
  }

  #[cfg(feature = "ecdsa-p256")]
  static P256_SHA256: Algorithm = Algorithm {
    public_key: alg_id::ECDSA_P256,
    signature: alg_id::ECDSA_SHA256,
    operation: Operation::P256Sha256,
  };
  #[cfg(feature = "ecdsa-p256")]
  static P256_SHA384: Algorithm = Algorithm {
    public_key: alg_id::ECDSA_P256,
    signature: alg_id::ECDSA_SHA384,
    operation: Operation::P256Sha384,
  };
  #[cfg(feature = "ecdsa-p384")]
  static P384_SHA256: Algorithm = Algorithm {
    public_key: alg_id::ECDSA_P384,
    signature: alg_id::ECDSA_SHA256,
    operation: Operation::P384Sha256,
  };
  #[cfg(feature = "ecdsa-p384")]
  static P384_SHA384: Algorithm = Algorithm {
    public_key: alg_id::ECDSA_P384,
    signature: alg_id::ECDSA_SHA384,
    operation: Operation::P384Sha384,
  };
  #[cfg(feature = "ed25519")]
  static ED25519: Algorithm = Algorithm {
    public_key: alg_id::ED25519,
    signature: alg_id::ED25519,
    operation: Operation::Ed25519,
  };
  #[cfg(feature = "rsa")]
  static RSA_PSS_SHA256: Algorithm = Algorithm {
    public_key: alg_id::RSA_ENCRYPTION,
    signature: alg_id::RSA_PSS_SHA256,
    operation: Operation::Rsa(SignatureScheme::RSA_PSS_SHA256),
  };
  #[cfg(feature = "rsa")]
  static RSA_PSS_SHA384: Algorithm = Algorithm {
    public_key: alg_id::RSA_ENCRYPTION,
    signature: alg_id::RSA_PSS_SHA384,
    operation: Operation::Rsa(SignatureScheme::RSA_PSS_SHA384),
  };
  #[cfg(feature = "rsa")]
  static RSA_PSS_SHA512: Algorithm = Algorithm {
    public_key: alg_id::RSA_ENCRYPTION,
    signature: alg_id::RSA_PSS_SHA512,
    operation: Operation::Rsa(SignatureScheme::RSA_PSS_SHA512),
  };
  #[cfg(feature = "rsa")]
  static RSA_PKCS1_SHA256: Algorithm = Algorithm {
    public_key: alg_id::RSA_ENCRYPTION,
    signature: alg_id::RSA_PKCS1_SHA256,
    operation: Operation::Rsa(SignatureScheme::RSA_PKCS1_SHA256),
  };
  #[cfg(feature = "rsa")]
  static RSA_PKCS1_SHA384: Algorithm = Algorithm {
    public_key: alg_id::RSA_ENCRYPTION,
    signature: alg_id::RSA_PKCS1_SHA384,
    operation: Operation::Rsa(SignatureScheme::RSA_PKCS1_SHA384),
  };
  #[cfg(feature = "rsa")]
  static RSA_PKCS1_SHA512: Algorithm = Algorithm {
    public_key: alg_id::RSA_ENCRYPTION,
    signature: alg_id::RSA_PKCS1_SHA512,
    operation: Operation::Rsa(SignatureScheme::RSA_PKCS1_SHA512),
  };

  // RFC 4055 requires verifiers to also accept absent PKCS#1 signature parameters.
  #[cfg(feature = "rsa")]
  static RSA_PKCS1_SHA256_ABSENT_PARAMS: Algorithm = Algorithm {
    signature: AlgorithmIdentifier::from_slice(&[0x06, 0x09, 0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x0b]),
    ..RSA_PKCS1_SHA256
  };
  #[cfg(feature = "rsa")]
  static RSA_PKCS1_SHA384_ABSENT_PARAMS: Algorithm = Algorithm {
    signature: AlgorithmIdentifier::from_slice(&[0x06, 0x09, 0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x0c]),
    ..RSA_PKCS1_SHA384
  };
  #[cfg(feature = "rsa")]
  static RSA_PKCS1_SHA512_ABSENT_PARAMS: Algorithm = Algorithm {
    signature: AlgorithmIdentifier::from_slice(&[0x06, 0x09, 0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x0d]),
    ..RSA_PKCS1_SHA512
  };

  #[cfg(feature = "ml-dsa")]
  static ML_DSA_44: Algorithm = Algorithm {
    public_key: alg_id::ML_DSA_44,
    signature: alg_id::ML_DSA_44,
    operation: Operation::MlDsa(SignatureScheme::ML_DSA_44),
  };
  #[cfg(feature = "ml-dsa")]
  static ML_DSA_65: Algorithm = Algorithm {
    public_key: alg_id::ML_DSA_65,
    signature: alg_id::ML_DSA_65,
    operation: Operation::MlDsa(SignatureScheme::ML_DSA_65),
  };
  #[cfg(feature = "ml-dsa")]
  static ML_DSA_87: Algorithm = Algorithm {
    public_key: alg_id::ML_DSA_87,
    signature: alg_id::ML_DSA_87,
    operation: Operation::MlDsa(SignatureScheme::ML_DSA_87),
  };

  /// AlgorithmIdentifier contents for 1.3.6.1.5.5.7.6.48 with absent parameters.
  #[cfg(feature = "mldsa65-ed25519")]
  const MLDSA65_ED25519_ID: AlgorithmIdentifier =
    AlgorithmIdentifier::from_slice(&[0x06, 0x08, 0x2b, 0x06, 0x01, 0x05, 0x05, 0x07, 0x06, 0x30]);
  /// AlgorithmIdentifier contents for 1.3.6.1.5.5.7.6.45 with absent parameters.
  #[cfg(feature = "mldsa65-ecdsa-p256")]
  const MLDSA65_ECDSA_P256_ID: AlgorithmIdentifier =
    AlgorithmIdentifier::from_slice(&[0x06, 0x08, 0x2b, 0x06, 0x01, 0x05, 0x05, 0x07, 0x06, 0x2d]);

  #[cfg(feature = "mldsa65-ed25519")]
  static MLDSA65_ED25519: Algorithm = Algorithm {
    public_key: MLDSA65_ED25519_ID,
    signature: MLDSA65_ED25519_ID,
    operation: Operation::MlDsa65Ed25519,
  };
  #[cfg(feature = "mldsa65-ecdsa-p256")]
  static MLDSA65_ECDSA_P256: Algorithm = Algorithm {
    public_key: MLDSA65_ECDSA_P256_ID,
    signature: MLDSA65_ECDSA_P256_ID,
    operation: Operation::MlDsa65EcdsaP256,
  };

  // One list defines both the certificate algorithms and their concrete
  // operations, so the prepared verifiers cover exactly the same set.
  macro_rules! algorithms {
    ($($(#[$cfg:meta])* $name:ident,)*) => {
      pub(super) const ALL: &[&dyn SignatureVerificationAlgorithm] = &[$($(#[$cfg])* &$name,)*];
      const CONCRETE: [&Algorithm; ALL.len()] = [$($(#[$cfg])* &$name,)*];
    };
  }
  algorithms!(
    #[cfg(feature = "mldsa65-ed25519")]
    MLDSA65_ED25519,
    #[cfg(feature = "mldsa65-ecdsa-p256")]
    MLDSA65_ECDSA_P256,
    #[cfg(feature = "ml-dsa")]
    ML_DSA_44,
    #[cfg(feature = "ml-dsa")]
    ML_DSA_65,
    #[cfg(feature = "ml-dsa")]
    ML_DSA_87,
    #[cfg(feature = "ecdsa-p256")]
    P256_SHA256,
    #[cfg(feature = "ecdsa-p256")]
    P256_SHA384,
    #[cfg(feature = "ecdsa-p384")]
    P384_SHA256,
    #[cfg(feature = "ecdsa-p384")]
    P384_SHA384,
    #[cfg(feature = "ed25519")]
    ED25519,
    #[cfg(feature = "rsa")]
    RSA_PSS_SHA256,
    #[cfg(feature = "rsa")]
    RSA_PSS_SHA384,
    #[cfg(feature = "rsa")]
    RSA_PSS_SHA512,
    #[cfg(feature = "rsa")]
    RSA_PKCS1_SHA256,
    #[cfg(feature = "rsa")]
    RSA_PKCS1_SHA384,
    #[cfg(feature = "rsa")]
    RSA_PKCS1_SHA512,
    #[cfg(feature = "rsa")]
    RSA_PKCS1_SHA256_ABSENT_PARAMS,
    #[cfg(feature = "rsa")]
    RSA_PKCS1_SHA384_ABSENT_PARAMS,
    #[cfg(feature = "rsa")]
    RSA_PKCS1_SHA512_ABSENT_PARAMS,
  );
  pub(super) const ALGORITHMS: WebPkiSupportedAlgorithms = {
    const MAPPING: &[(SignatureScheme, &[&dyn SignatureVerificationAlgorithm])] = &[
      #[cfg(feature = "mldsa65-ed25519")]
      (super::MLDSA65_ED25519_SHA512, &[&MLDSA65_ED25519]),
      #[cfg(feature = "mldsa65-ecdsa-p256")]
      (super::MLDSA65_ECDSA_SECP256R1_SHA512, &[&MLDSA65_ECDSA_P256]),
      #[cfg(feature = "ml-dsa")]
      (SignatureScheme::ML_DSA_87, &[&ML_DSA_87]),
      #[cfg(feature = "ml-dsa")]
      (SignatureScheme::ML_DSA_65, &[&ML_DSA_65]),
      #[cfg(feature = "ml-dsa")]
      (SignatureScheme::ML_DSA_44, &[&ML_DSA_44]),
      // TLS 1.3 verifies with a scheme's first algorithm only, which binds the
      // curve to the hash. TLS 1.2 binds no curve (RFC 5246 §7.4.1.4.1) and
      // tries each algorithm: a TLS 1.2 server may sign with any offered ECDSA
      // hash, as Go's does. Certificate paths use `all`, including the
      // cross-hash combinations, independently of this mapping.
      #[cfg(feature = "ecdsa-p384")]
      (
        SignatureScheme::ECDSA_NISTP384_SHA384,
        &[
          &P384_SHA384,
          #[cfg(feature = "ecdsa-p256")]
          &P256_SHA384,
        ],
      ),
      #[cfg(feature = "ecdsa-p256")]
      (
        SignatureScheme::ECDSA_NISTP256_SHA256,
        &[
          &P256_SHA256,
          #[cfg(feature = "ecdsa-p384")]
          &P384_SHA256,
        ],
      ),
      #[cfg(feature = "ed25519")]
      (SignatureScheme::ED25519, &[&ED25519]),
      #[cfg(feature = "rsa")]
      (SignatureScheme::RSA_PSS_SHA512, &[&RSA_PSS_SHA512]),
      #[cfg(feature = "rsa")]
      (SignatureScheme::RSA_PSS_SHA384, &[&RSA_PSS_SHA384]),
      #[cfg(feature = "rsa")]
      (SignatureScheme::RSA_PSS_SHA256, &[&RSA_PSS_SHA256]),
      #[cfg(feature = "rsa")]
      (SignatureScheme::RSA_PKCS1_SHA512, &[&RSA_PKCS1_SHA512]),
      #[cfg(feature = "rsa")]
      (SignatureScheme::RSA_PKCS1_SHA384, &[&RSA_PKCS1_SHA384]),
      #[cfg(feature = "rsa")]
      (SignatureScheme::RSA_PKCS1_SHA256, &[&RSA_PKCS1_SHA256]),
    ];
    match WebPkiSupportedAlgorithms::new(ALL, MAPPING) {
      Ok(algorithms) => algorithms,
      Err(_) => panic!("enabled signature mappings are nonempty"),
    }
  };

  #[cfg(all(
    feature = "os-entropy",
    feature = "hkdf",
    feature = "aes-gcm",
    feature = "ml-kem",
    feature = "ml-dsa"
  ))]
  pub(super) const CNSA2: WebPkiSupportedAlgorithms = {
    const ALL: &[&dyn SignatureVerificationAlgorithm] = &[&ML_DSA_87];
    const MAPPING: &[(SignatureScheme, &[&dyn SignatureVerificationAlgorithm])] =
      &[(SignatureScheme::ML_DSA_87, &[&ML_DSA_87])];
    match WebPkiSupportedAlgorithms::new(ALL, MAPPING) {
      Ok(algorithms) => algorithms,
      Err(_) => panic!("the ML-DSA-87 mapping is nonempty"),
    }
  };

  #[cfg(any(feature = "mldsa65-ed25519", feature = "mldsa65-ecdsa-p256"))]
  pub(super) const COMPOSITE: WebPkiSupportedAlgorithms = {
    const ALL: &[&dyn SignatureVerificationAlgorithm] = &[
      #[cfg(feature = "mldsa65-ed25519")]
      &MLDSA65_ED25519,
      #[cfg(feature = "mldsa65-ecdsa-p256")]
      &MLDSA65_ECDSA_P256,
    ];
    const MAPPING: &[(SignatureScheme, &[&dyn SignatureVerificationAlgorithm])] = &[
      #[cfg(feature = "mldsa65-ed25519")]
      (super::MLDSA65_ED25519_SHA512, &[&MLDSA65_ED25519]),
      #[cfg(feature = "mldsa65-ecdsa-p256")]
      (super::MLDSA65_ECDSA_SECP256R1_SHA512, &[&MLDSA65_ECDSA_P256]),
    ];
    match WebPkiSupportedAlgorithms::new(ALL, MAPPING) {
      Ok(algorithms) => algorithms,
      Err(_) => panic!("enabled composite mappings are nonempty"),
    }
  };
}
