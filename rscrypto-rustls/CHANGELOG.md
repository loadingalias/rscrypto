# Changelog

## [0.4.1] - 2026-12-28
- TLS works on x86-64 processors with the SHA-512 instructions, for example Intel Arrow Lake-S and Lunar Lake. Before, rscrypto gave wrong SHA-384 and SHA-512 digests there. So the provider refused valid certificates that use these hashes or Ed25519, and a handshake with a SHA-384 cipher suite failed against a correct peer.

- The TLS 1.2 PRF takes 18% to 49% less time on Intel and AMD Zen 5. The provider keeps the keyed HMAC state of a secret, not the secret, and runs its key schedule once.

### 📦 Dependencies

- updated rscrypto to 0.16.1
## [0.4.0] - 2026-12-27
- A prepared verifier rejects each certificate chain with the same error as the rustls verifier, and verifies a rejected chain only once. Before, a chain that a revocation list refused could give `CertificateError::Other`, or the error of its server name, when the chain had a second path.

- Compile checks now cover Arm64 iOS, Arm64 Android, and `wasm32-unknown-unknown`. On this WebAssembly target, disable default features and supply entropy and time.

- Short TLS records take less time, because the nonce and the tag no longer wait for the stores before them. On Intel and AMD, a 64-byte AES-128-GCM record seals in 8% to 27% less time and opens in 21% to 47% less time. A ChaCha20-Poly1305 record of that size takes 6% to 14% less time.

### 📦 Dependencies

- updated rscrypto to 0.16.0
## [0.3.0] - 2026-12-15
- Use a static group list in `post_quantum_required_provider()` to avoid allocating and filtering the default list. The provider still requires `X25519MLKEM768` and uses rustls `=0.24.0-dev.3`.

### 📦 Dependencies

- updated rscrypto to 0.15.0
## [0.2.0] - 2026-12-10
- Add cnsa2_provider(), which follows the CNSA 2.0 profile for TLS 1.3 (draft-becker-cnsa2-tls-profile-07): TLS_AES_256_GCM_SHA384, ML-KEM-1024 key establishment, ML-DSA-87 signatures and certificate paths, and ML-DSA-87 signing keys only. Peers and keys outside the profile fail closed.

- AddressTokenKey::seal seals in place in a caller slice: the plaintext followed by OVERHEAD spare bytes. It takes the same buffer form as open and replaces the Vec form. A token seal or open allocates only what constructing its one-use AES-256-GCM key allocates: nothing with AES hardware, and the fallback key schedule without it, as in a `portable-only` build.

- Prepared verifiers check certificate revocation lists. `PreparedServerVerifier::builder` and `PreparedClientVerifier::builder` take rustls's options: `with_crls`, `only_check_end_entity_revocation`, `allow_unknown_revocation_status`, and `enforce_revocation_expiration`. The client builder also takes `allow_unauthenticated`, `clear_root_hint_subjects`, and `add_root_hint_subjects`. A prepared verifier parses each list once. `with_algorithms` and `with_tls_signature_mapping` move from the verifiers to their builders.

- The `getrandom` feature is now `os-entropy`. The provider takes operating-system entropy from rscrypto, so no entropy crate enters its dependencies.

- QUIC version 2 (RFC 9369) gets Initial keys and Retry integrity tags. `quic::initial_keys`, `quic::retry_integrity_tag`, and `quic::is_valid_retry` now take the connection's `rustls::quic::Version` as their first argument.

- Add a runnable TLS migration example for required hybrid key exchange and ML-DSA server authentication.

- TLS 1.3 clients can use Encrypted Client Hello with the RFC 9849 X25519, HKDF-SHA256, and AES-128-GCM suite.
  Pass the server configuration list and `hpke::ALL_SUPPORTED_SUITES` to rustls.

- Signature verification runs each algorithm family in its own function. The stack of one verification holds only that family's key and signature, which makes a debug build use less stack.

- Add a runnable HTTPS client that requires ECH and retries once after an authenticated key rotation.

- Prepared client and server verifiers now enforce the certificate and handshake algorithms passed to `with_algorithms`. Rustls validates these chains directly. Use `new` for prepared roots with the default catalog. Use `with_tls_signature_mapping` to keep prepared roots and restrict only handshake signatures.

- Publish RFC 10073 certificate chains and verify both composite profiles against Bouncy Castle 1.87.

- QUIC header-protection keys no longer leave an uncleared array copy of the key in the constructor's frame.

- Reduce TLS 1.3 record protection time by using the fixed 12-byte nonce width.

- Remove temporary allocations from prepared certificate verification and streamline QUIC token and Retry processing.

### 📦 Dependencies

- updated rscrypto to 0.14.0
## [0.1.0] - 2026-11-23
- Publish `rscrypto-rustls` on crates.io: a rustls cryptographic provider for TLS 1.3, opt-in TLS 1.2,
  and QUIC v1 endpoint keys, backed by rscrypto. It pins rustls `=0.24.0-dev.3`, the crates.io
  development release, with rustls-webpki `=0.104.0-alpha.8` and rustls-pki-types `=1.16.0`. A later
  release moves the pin to rustls 0.24.0. Depend on the same rustls version, so that your configuration
  types match the provider's types.

### 📦 Dependencies

- updated rscrypto to 0.13.0
