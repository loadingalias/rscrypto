//! TLS provider integration for rustls, backed by rscrypto.
//!
//! The provider implements TLS 1.3 cryptography, including hybrid key exchange,
//! and opt-in TLS 1.2 ECDHE suites (`cipher_suite::ALL_TLS12_CIPHER_SUITES`).
//! Every provider constructor is TLS 1.3 only.
//! The crate requires `std`; its algorithm features forward to rscrypto's leaf features.

#![forbid(unsafe_code)]

extern crate alloc;

#[cfg(any(feature = "aes-gcm", feature = "chacha20poly1305"))]
pub mod aead;
pub mod cipher_suite;
#[cfg(any(
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "rsa",
  feature = "ml-dsa",
  feature = "mldsa65-ed25519",
  feature = "mldsa65-ecdsa-p256"
))]
mod client;
#[cfg(any(feature = "sha2", feature = "hmac", feature = "hkdf"))]
pub mod hash;
#[cfg(feature = "ech")]
pub mod hpke;
pub mod kx_group;
#[cfg(any(feature = "aes-gcm", feature = "chacha20poly1305"))]
pub mod quic;
#[cfg(feature = "os-entropy")]
pub mod random;
#[cfg(feature = "chacha20-rng")]
pub mod replay;
mod scrub;
pub mod sign;
#[cfg(feature = "aes-gcm")]
pub mod ticket;
pub mod verify;

#[cfg(any(
  feature = "ecdsa-p256",
  feature = "ecdsa-p384",
  feature = "ed25519",
  feature = "rsa",
  feature = "ml-dsa",
  feature = "mldsa65-ed25519",
  feature = "mldsa65-ecdsa-p256"
))]
pub use client::ClientProvider;

/// Default TLS 1.3 cryptography, available by reference without construction.
///
/// The enabled features determine the supported algorithms. Use this constant
/// when a builder accepts a provider reference. Use [`default_provider`] for an
/// owned provider that can be customized through its copy-on-write algorithm
/// lists; it documents the key exchange preference of a client and of a server.
/// Requires `os-entropy` and at least one signature-verification feature.
#[cfg(all(
  feature = "os-entropy",
  any(
    feature = "ecdsa-p256",
    feature = "ecdsa-p384",
    feature = "ed25519",
    feature = "rsa",
    feature = "ml-dsa",
    feature = "mldsa65-ed25519",
    feature = "mldsa65-ecdsa-p256"
  )
))]
pub const DEFAULT_PROVIDER: rustls::crypto::CryptoProvider = rustls::crypto::CryptoProvider {
  tls12_cipher_suites: alloc::borrow::Cow::Borrowed(&[]),
  tls13_cipher_suites: alloc::borrow::Cow::Borrowed(cipher_suite::ALL_CIPHER_SUITES),
  kx_groups: alloc::borrow::Cow::Borrowed(kx_group::ALL_KX_GROUPS),
  signature_verification_algorithms: verify::SUPPORTED_ALGORITHMS,
  secure_random: random::SECURE_RANDOM,
  key_provider: sign::KEY_PROVIDER,
  ticketer_factory: &TicketerFactory,
};

/// TLS 1.3 cryptography with post-quantum key exchange and classical fallback.
///
/// The enabled Cargo features determine the suite, group, and signature lists.
/// A client prefers the groups in the order of [`kx_group::ALL_KX_GROUPS`], where
/// the post-quantum groups come first. A server follows the order of its client.
/// To apply the order of the server, set [`rustls::ServerConfig::kx_selector`] to
/// `&`[`rustls::server::PreferServerOrder`].
///
/// Pass this provider explicitly to rustls's configuration builder. This
/// constructor requires `os-entropy` and at least one signature-verification
/// feature; rustls rejects an empty signature-verification catalog. For a client
/// over caller entropy, without `os-entropy`, use [`ClientProvider`].
///
/// ```
/// # #[cfg(feature = "default")]
/// # {
/// use std::sync::Arc;
/// let provider = Arc::new(rscrypto_rustls::default_provider());
/// let config = rustls::ClientConfig::builder(provider)
///     .with_root_certificates(rustls::RootCertStore::empty())
///     .with_no_client_auth()?;
/// // Populate the trust store before connecting to a peer.
/// # let _ = config;
/// # }
/// # Ok::<(), rustls::Error>(())
/// ```
#[cfg(all(
  feature = "os-entropy",
  any(
    feature = "ecdsa-p256",
    feature = "ecdsa-p384",
    feature = "ed25519",
    feature = "rsa",
    feature = "ml-dsa",
    feature = "mldsa65-ed25519",
    feature = "mldsa65-ecdsa-p256"
  )
))]
#[must_use]
pub fn default_provider() -> rustls::crypto::CryptoProvider {
  DEFAULT_PROVIDER
}

/// TLS 1.3 cryptography that requires hybrid key exchange.
///
/// The provider offers and accepts only the enabled hybrids of `X25519MLKEM768`
/// and `SecP384r1MLKEM1024`. A peer without one of them fails negotiation: there
/// is no fallback to a classical group or to pure ML-KEM. This selects key
/// exchange; it does not require a post-quantum certificate chain or add fresh
/// entropy at KeyUpdate.
#[cfg(all(
  feature = "os-entropy",
  feature = "ml-kem",
  any(feature = "x25519", feature = "p384-ecdh"),
  any(
    feature = "ecdsa-p256",
    feature = "ecdsa-p384",
    feature = "ed25519",
    feature = "rsa",
    feature = "ml-dsa",
    feature = "mldsa65-ed25519",
    feature = "mldsa65-ecdsa-p256"
  )
))]
#[must_use]
pub fn post_quantum_required_provider() -> rustls::crypto::CryptoProvider {
  static KX_GROUPS: &[&dyn rustls::crypto::kx::SupportedKxGroup] = &[
    #[cfg(feature = "x25519")]
    kx_group::X25519MLKEM768,
    #[cfg(feature = "p384-ecdh")]
    kx_group::SECP384R1MLKEM1024,
  ];
  rustls::crypto::CryptoProvider {
    kx_groups: alloc::borrow::Cow::Borrowed(KX_GROUPS),
    ..DEFAULT_PROVIDER
  }
}

/// TLS 1.3 cryptography restricted to the CNSA 2.0 profile for TLS 1.3
/// (draft-becker-cnsa2-tls-profile-07).
///
/// The provider offers and accepts only `TLS_AES_256_GCM_SHA384`, ML-KEM-1024 key establishment,
/// including for resumption, and ML-DSA-87 signatures, in CertificateVerify and in certificate
/// paths. It loads only ML-DSA-87 signing keys, and its session tickets use AES-256-GCM. A peer
/// without these algorithms fails the handshake, and any other key fails to load.
/// Rustls rejects this provider for QUIC because Initial packets require AES-128-GCM.
///
/// The caller completes the profile: install ML-DSA-87 trust anchors and certificates that follow
/// the CNSA certificate profile, check revocation status, and leave early data disabled, as rustls
/// does by default.
#[cfg(all(
  feature = "os-entropy",
  feature = "hkdf",
  feature = "aes-gcm",
  feature = "ml-kem",
  feature = "ml-dsa"
))]
#[must_use]
pub fn cnsa2_provider() -> rustls::crypto::CryptoProvider {
  rustls::crypto::CryptoProvider {
    tls12_cipher_suites: alloc::borrow::Cow::Borrowed(&[]),
    tls13_cipher_suites: alloc::borrow::Cow::Borrowed(CNSA2_CIPHER_SUITES),
    kx_groups: alloc::borrow::Cow::Borrowed(CNSA2_KX_GROUPS),
    signature_verification_algorithms: verify::CNSA2_ALGORITHMS,
    secure_random: random::SECURE_RANDOM,
    key_provider: sign::CNSA2_KEY_PROVIDER,
    ticketer_factory: &TicketerFactory,
  }
}

#[cfg(all(
  feature = "os-entropy",
  feature = "hkdf",
  feature = "aes-gcm",
  feature = "ml-kem",
  feature = "ml-dsa"
))]
static CNSA2_CIPHER_SUITES: &[&rustls::Tls13CipherSuite] = &[cipher_suite::TLS13_AES_256_GCM_SHA384];

#[cfg(all(
  feature = "os-entropy",
  feature = "hkdf",
  feature = "aes-gcm",
  feature = "ml-kem",
  feature = "ml-dsa"
))]
static CNSA2_KX_GROUPS: &[&dyn rustls::crypto::kx::SupportedKxGroup] = &[kx_group::MLKEM1024];

#[cfg(all(
  feature = "os-entropy",
  any(
    feature = "ecdsa-p256",
    feature = "ecdsa-p384",
    feature = "ed25519",
    feature = "rsa",
    feature = "ml-dsa",
    feature = "mldsa65-ed25519",
    feature = "mldsa65-ecdsa-p256"
  )
))]
#[derive(Debug)]
struct TicketerFactory;

#[cfg(all(
  feature = "os-entropy",
  any(
    feature = "ecdsa-p256",
    feature = "ecdsa-p384",
    feature = "ed25519",
    feature = "rsa",
    feature = "ml-dsa",
    feature = "mldsa65-ed25519",
    feature = "mldsa65-ecdsa-p256"
  )
))]
impl rustls::crypto::TicketerFactory for TicketerFactory {
  fn ticketer(&self) -> Result<alloc::sync::Arc<dyn rustls::crypto::TicketProducer>, rustls::Error> {
    #[cfg(feature = "aes-gcm")]
    {
      ticket::ticketer()
    }
    #[cfg(not(feature = "aes-gcm"))]
    {
      Err(rustls::Error::General(
        "stateless tickets require the aes-gcm feature".into(),
      ))
    }
  }
}

/// Fill `output` from `random` for a value that many connections share, such
/// as a ticketer or an RSA key's blinding pair.
///
/// `replay::ScopedRandom` refuses this draw, because its innermost scope
/// belongs to one connection.
#[cfg(any(feature = "aes-gcm", feature = "rsa", feature = "ech"))]
pub(crate) fn owner_fill(
  random: &dyn rustls::crypto::SecureRandom,
  output: &mut [u8],
) -> Result<(), rustls::crypto::GetRandomFailed> {
  #[cfg(feature = "chacha20-rng")]
  {
    replay::owner_fill(random, output)
  }
  #[cfg(not(feature = "chacha20-rng"))]
  {
    random.fill(output)
  }
}

#[cfg(all(doctest, feature = "default"))]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

#[cfg(test)]
mod tests;
