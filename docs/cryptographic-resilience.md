# Choosing cryptography under changing assumptions

Choose a protocol profile by the property it must protect, the assumptions it relies on,
and the evidence available for the implementation you will deploy.
Evaluate authentication and confidentiality separately.
Faster execution, larger parameters, and additional algorithms answer different questions.

The [primitive inventory](../README.md#primitives-and-features) and
[feature graph](../Cargo.toml) identify implemented capabilities.
The [threat model](../THREAT_MODEL.md) separates library and caller responsibilities.
This guide does not establish a new security or qualification claim.

## Identify the assumption you need to change

| Family | Role and assumption | Consequence for selection |
| --- | --- | --- |
| ECDSA, Ed25519, and elliptic-curve key agreement | Signatures or key agreement based on elliptic-curve problems. | Changing curves or increasing their size does not remove dependence on this family of problems. |
| RSA | Signatures and encryption whose security relies on RSA-related number-theoretic assumptions. | Larger keys preserve those assumptions. |
| ML-KEM and ML-DSA | Key establishment and signatures based on module-lattice problems. | They offer post-quantum alternatives to classical public-key schemes, with implementation and protocol requirements of their own. |
| Composite ML-DSA and X-Wing | Hybrids of a lattice and an elliptic-curve component. A composite ML-DSA-65 signature verifies only if its ML-DSA-65 and its Ed25519 or ECDSA P-256 component verify. X-Wing derives one shared secret from ML-KEM-768 and X25519 with a SHA3-256 combiner. | Composite ML-DSA follows [RFC 10073](https://www.rfc-editor.org/rfc/rfc10073). X-Wing follows an IETF draft, so a later revision can change its encoding and identifiers. HPKE can use X-Wing as its KEM. |
| SLH-DSA | Signatures based on hash-function properties. | It offers a different foundation from curves and lattices. The `slh-dsa` feature implements all 12 FIPS 205 parameter sets. |
| Symmetric encryption, MACs, and cryptographic hashes | Protect data using their construction-specific assumptions, keys, and usage bounds. | They remain necessary after public-key migration; they do not by themselves replace public-key authentication or key establishment. |

[FIPS 203](https://csrc.nist.gov/pubs/fips/203/final),
[FIPS 204](https://csrc.nist.gov/pubs/fips/204/final), and
[FIPS 205](https://csrc.nist.gov/pubs/fips/205/final) define ML-KEM, ML-DSA, and SLH-DSA respectively.
SLH-DSA supports signatures, not general-purpose encryption or key exchange.
The `slh-dsa` feature supplies SLH-DSA; enabling `sha2` or `sha3` alone does not.

Select parameters and prehashes together with the protocol's security target.
For example, the prehash can limit the collision strength of an
[ML-DSA profile](mldsa.md#prehash-mode).
An algorithm's post-quantum analysis does not establish resistance to every future mathematical
advance. No current rscrypto evidence supports an unconditional "AI-proof" claim.

## Algorithm status

This table gives the NIST status of the algorithms in rscrypto.
It comes from the [NIST transition timelines](https://csrc.nist.gov/projects/crypto-transitions/timelines) of 2026-12-30, read on 2026-12-31.
NIST can change a status or a date. Read that page before you plan a migration.

- **Acceptable:** NIST approves the use.
- **Deprecated:** NIST permits the use, but you must assess its risk.
- **Disallowed:** NIST does not permit the use.
- **Legacy use:** you can only process data that was protected while the algorithm was acceptable or deprecated.
- **CNSA:** the NSA suite for US national security systems that contains the algorithm.
  [RFC 9151](https://www.rfc-editor.org/rfc/rfc9151) describes CNSA 1.0 for TLS, and a
  [draft profile](https://datatracker.ietf.org/doc/draft-becker-cnsa2-tls-profile/07/) describes CNSA 2.0.

| Algorithm | New use | Existing data | Replacement | CNSA |
| --- | --- | --- | --- | --- |
| RSAES-PKCS1-v1_5 encryption | Disallowed | Legacy use, if the FIPS 140 guidance allowed the original use | RSA-OAEP now, then ML-KEM | 1.0, for [S/MIME](https://www.rfc-editor.org/rfc/rfc8755) |
| X25519 | Disallowed outside a hybrid | Legacy use, if the FIPS 140 guidance allowed the original use | ML-KEM-768 or ML-KEM-1024. In TLS: X25519MLKEM768 or SecP384r1MLKEM1024 | No |
| HMAC and KMAC with a key strength below 112 bits | Disallowed | HMAC: legacy use. KMAC: disallowed | A key strength of 128 bits or more | No |
| P-256 ECDH | Deprecated. Disallowed after 2027 | Deprecated. Legacy use after 2027 | ML-KEM-768 or ML-KEM-1024. In TLS: X25519MLKEM768 or SecP384r1MLKEM1024 | No |
| ECDSA P-256 and Ed25519 | Deprecated. Disallowed after 2027 | Deprecated. Legacy use after 2027 | ML-DSA-65 or ML-DSA-87 | No |
| SHA-224, SHA3-224, HMAC-SHA3-224, and 224-bit ML-DSA prehashes | Deprecated. Disallowed after 2030 | Acceptable. Legacy use after 2030 | SHA-256 or SHA3-256 | No |
| HMAC and KMAC with a key strength of 112 to 127 bits | Acceptable. Disallowed after 2030 | Acceptable. Legacy use after 2030 | A key strength of 128 bits or more | No |
| P-384 ECDH and ECDSA P-384 | Acceptable. Deprecated after 2028. Disallowed after 2032 | Acceptable. Deprecated after 2028. Legacy use after 2032 | ML-KEM-1024 and ML-DSA-87 | 1.0 |
| RSA-OAEP and RSA signatures from 2,048 bits | The same dates as P-384 | The same dates as P-384 | ML-KEM and ML-DSA | 1.0, from 3,072 bits |
| ML-KEM, ML-DSA, and SLH-DSA | Acceptable | Acceptable | Not necessary. NIST recommends ML-KEM-768 and ML-DSA-65 by default | 2.0: ML-KEM-1024 and ML-DSA-87 |
| AES-GCM, Ascon, SHA-256 and longer, SHA3-256 and longer, SHAKE, cSHAKE, HKDF, PBKDF2, and HMAC and KMAC from 128 bits | Acceptable | Acceptable | Not necessary | 1.0: AES-256-GCM and SHA-384. 2.0: also SHA-512 |
| X-Wing, AES-GCM-SIV, AES-SIV-CMAC, ChaCha20-Poly1305, XChaCha20-Poly1305, AEGIS-256, Poly1305, SipHash, BLAKE2, BLAKE3, Argon2, scrypt, and `ChaCha20Rng` | Not named | Not named | — | No |

For the curves below 384 bits, NIST recommends migration now.
The default groups of the [TLS provider](../rscrypto-rustls/README.md#what-it-supports) end with X25519 and P-256, for older peers.
Some approvals have conditions. Examples are the nonce rules of AES-GCM, the salt length of PBKDF2, and HKDF only as in SP 800-56C.

The NIST page does not name X25519. The
[FIPS 140-3 Implementation Guidance](https://csrc.nist.gov/csrc/media/Projects/cryptographic-module-validation-program/documents/fips%20140-3/FIPS%20140-3%20IG.pdf)
of 2026-12-03 says in C.K that X25519 does not comply with SP 800-56A.
The NIST page disallows each elliptic-curve scheme that does not comply.

A hybrid can keep a disallowed algorithm if another part is approved.
Key establishment also needs an approved combiner. Thus X25519MLKEM768 and composite ML-DSA can continue after the end dates of their curves.
The guidance says in D.S that X-Wing cannot meet the requirements for an approved hybrid yet.

For new data with HPKE, use the suite with X-Wing and ChaCha20-Poly1305.
Its shared key stays secret while ML-KEM-768 or X25519 is secure.
Use the X25519 suite only for peers that need it, such as servers with Encrypted Client Hello.
NIST approves neither suite.

`websocket-sha1` contains SHA-1 only for the WebSocket handshake.
[RFC 6455](https://www.rfc-editor.org/rfc/rfc6455#section-10.8) says that this handshake does not depend on a security property of SHA-1.

To find or refuse an algorithm in a product, [list its features](features.md#list-the-algorithms-of-a-product).
A status is not a compliance claim. rscrypto is not a FIPS 140-3 validated module, and an acceptable algorithm
does not make a product compliant. See [Compliance](compliance.md).

## Plan the migration at the protocol boundary

Record the algorithms, parameter sets, specification revisions, credential formats, trust
anchors, and required versus optional capabilities before migrating.
Distribute replacement trust anchors through a channel that still provides the required
authentication. Document how existing keys, signatures, and encrypted data remain usable.
Replacing an algorithm does not retroactively protect already exposed secrets.

Use the composition specified for the protocol. For a dual-signature profile that requires
both components, require both verifications and the specified binding of keys, algorithm
identifiers, contexts, and messages. Accepting either component does not provide that property.
For hybrid key establishment, use its specified combiner, validation, and authenticated
negotiation. A signature combiner and a KEM combiner solve different problems.
Review drafts against the exact revision selected for the integration; see the
[IETF hybrid-signature work](https://www.ietf.org/archive/id/draft-prabel-cfrg-suf-hybrid-sigs-02.html)
for an example of explicit key and context binding, not an rscrypto API contract.

Keep required capabilities fail-closed under negotiation and credential processing.
Test rotation, rollback, old records, malformed inputs, entropy failure, and incompatible peers.
Key custody, nonce policy, certificate validation, and recovery remain caller responsibilities.
The [TLS migration example](../rscrypto-rustls/README.md#require-post-quantum-key-exchange-and-authentication)
shows how to apply separate policies for key exchange and server authentication.

## Compare the work you will deploy

Measure the complete operation, including applicable import, validation, randomness,
preparation, output handling, and cleanup. Separate compact and prepared keys.
Report latency distributions, throughput, stack, heap, allocations, artifact size, and bytes
transmitted or stored. Match parameters and security properties between comparison rows.
Use the [benchmarking guide](benchmarking.md) for the measurement contract.
See the [retained post-quantum measurements](../benchmark_results/OVERVIEW.md#post-quantum-operations)
for results by operation, parameter set, and platform.

Hash-based signatures make short hash inputs, independent chains, tree traversal, and signature
size important. Bulk hash throughput alone does not measure those operations.
For a proof-system integration, also measure proving time, verifier cost, proof size, and memory
through the actual integration. Native hash speed does not determine proof-system cost.

SLH-DSA is stateless. Other hash-based signatures, including LMS and XMSS, require careful
persistent-state management. Backups, concurrent signers, and rollback can violate their
one-time-key requirements; see [NIST's stateful-signature guidance](https://www.nist.gov/news-events/news/2020/10/recommendation-stateful-hash-based-signature-schemes-nist-sp-800-208).

## Inspect the assurance boundary

For the selected operation, record the source revision, compiler, features, target, backend,
and retained evidence. Review [test coverage](test-vector-coverage.md),
[constant-time boundaries](constant-time.md), [secret lifecycle](secret-lifecycle.md),
and [platform qualification](platforms.md) separately. Configured checks are requirements;
only the corresponding retained results establish what passed.

| Migration path | Interoperability and correctness | Timing and resource evidence |
| --- | --- | --- |
| ML-KEM-768 and hybrid TLS | [ML-KEM vectors and key exchange](test-vector-coverage.md#ml-kem-evidence) | [Native timing results](constant-time.md#ml-kem-x-wing-and-hpke-timing), [Linux whole-call stack bounds](provider-resource-evidence.md#whole-call-bounds) |
| ML-DSA server authentication | [ML-DSA vectors and encoding tests](mldsa.md#standard-and-provenance) | [Signing timing limits](constant-time.md#ml-dsa), [prepared and compact key storage](provider-resource-evidence.md#ml-dsa-signing-keys) |
| SLH-DSA-SHA2-128s update verification | [Vectors, encoding tests, and independent implementations](slhdsa.md#evidence) | [Timing and stack scope](slhdsa.md#limits) |

The [AWS-LC interoperability tests](https://github.com/loadingalias/rscrypto/blob/ab5552fd6d778dadc3f8aa9862f0385931ca2906/rscrypto-rustls/src/tests/profiles.rs)
cover hybrid TLS and ML-DSA authentication in both roles, with full and resumed handshakes.

Formal verification establishes specified properties under its model and assumptions.
Functional correctness, source-level secret independence, compiled timing, and cleanup are
different properties. A proof of one does not establish the others or prove that the underlying
cryptographic assumption will withstand future attacks.

rscrypto has not had a third-party security audit and does not claim whole-crate formal
verification. Read the [assurance statement](../README.md#assurance) and
[compliance boundary](compliance.md) when evaluating an integration.
