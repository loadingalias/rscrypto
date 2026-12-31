# rscrypto

[![Crates.io](https://img.shields.io/crates/v/rscrypto.svg)](https://crates.io/crates/rscrypto)
[![Docs.rs](https://docs.rs/rscrypto/badge.svg)](https://docs.rs/rscrypto)
[![MSRV 1.100.0](https://img.shields.io/badge/MSRV-1.100.0-blue)](Cargo.toml)
[![License: Apache-2.0 AND ISC](https://img.shields.io/crates/l/rscrypto)](#license)

`rscrypto` is a Rust library for cryptography, hashing, and checksums.
It includes ML-KEM, ML-DSA, and SLH-DSA alongside classical algorithms.
The companion [`rscrypto-rustls`](#tls-and-quic-provider) supplies TLS and QUIC cryptography.

Portable Rust defines the output of each primitive.
On supported CPUs, `rscrypto` can select SIMD or assembly implementations.
Neither shipped crate compiles C or C++.

[Quick start](#quick-start) · [Feature guide](docs/features.md) · [Post-quantum migration](docs/cryptographic-resilience.md) · [Assurance](#assurance) · [Performance](#performance)

## Install

Use Rust 1.100 or later. On POWER, IBM Z, and RISC-V, the `nightly` feature adds the vector backends, which [need nightly Rust](docs/platforms.md#toolchain).

Use version 0.16.1 or later. On some Intel CPUs, earlier versions give [wrong SHA-384 and SHA-512 values](docs/api-compatibility.md#sha-384-and-sha-512-values-before-v0161).

The default feature, `std`, enables `alloc` but no cryptographic primitives, hashes, or checksums.

- Choose a single feature such as `sha2` or a [family](#primitives-and-features) such as `crypto-hashes`.
- For `no_std`, set `default-features = false`. Some primitives still require `alloc`.
- To enable every family below, choose `full`. Add `os-entropy` for APIs that get randomness from the operating system.

## Quick start

Choose one example. Add its dependency to `Cargo.toml` and copy the Rust code into `src/main.rs`.
Run `cargo run` in your binary crate. Each program exits silently on success.

### Hash a message

Use SHA-256 for a complete message or feed it one chunk at a time.

```toml
[dependencies]
rscrypto = { version = "0.16.1", default-features = false, features = ["sha2"] }
```

```rust
use rscrypto::Sha256;

fn main() {
  let digest = Sha256::digest(b"hello world");
  let mut hasher = Sha256::new();
  hasher.update(b"hello ");
  hasher.update(b"world");
  assert_eq!(hasher.finalize(), digest);
}
```

### Hash independent messages with BLAKE2b

`digest_batch` hashes each message separately and keeps the input order.
Messages can have different lengths. The operation needs neither `alloc` nor `std`.

```toml
[dependencies]
rscrypto = { version = "0.16.1", default-features = false, features = ["blake2b"] }
```

```rust
use rscrypto::{Blake2Error, Blake2b256};

fn main() -> Result<(), Blake2Error> {
  let messages: [&[u8]; 3] = [b"one", b"", b"three"];
  let mut digests = [[0; 32]; 3];
  Blake2b256::digest_batch(&messages, &mut digests)?;
  assert_eq!(digests[2], Blake2b256::digest(b"three"));
  Ok(())
}
```

Use `Blake2b512` with 64 bytes per digest for BLAKE2b-512.
If the input and output counts differ, both methods return `Blake2Error::OutputLengthMismatch` and leave the outputs unchanged.

### Encrypt a message and read it back

XChaCha20-Poly1305 authenticates the associated data (`aad`) without encrypting it.
This example uses the operating system to generate a key and a random nonce.

```toml
[dependencies]
rscrypto = { version = "0.16.1", features = ["xchacha20poly1305", "os-entropy"] }
```

```rust
use rscrypto::{Aead, XChaCha20Poly1305, XChaCha20Poly1305Key};

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let key = XChaCha20Poly1305Key::try_random()?;
  let cipher = XChaCha20Poly1305::new(&key);
  let aad = b"record 42";
  let message = b"meet at noon";
  let (nonce, ciphertext) = cipher.seal_random_to_vec(aad, message)?;
  let plaintext = cipher.decrypt_to_vec(&nonce, aad, &ciphertext)?;
  assert_eq!(plaintext.as_slice(), message);
  Ok(())
}
```

Keep the key secret. Store the returned nonce with the ciphertext.
Use the same key and associated data to decrypt later.

See the [runnable examples](examples/README.md#workflows) for signatures, key exchange, password hashing, and more.

## Primitives and features

| Family | Primitives | Family feature |
| --- | --- | --- |
| Checksums | CRC-16, CRC-24, CRC-32, CRC-32C, CRC-32/BZIP2, CRC-64/XZ, CRC-64/NVMe, Adler-32, Internet checksum (IPv4, UDP) | `checksums` |
| Cryptographic hashes | SHA-2, SHA-3, SHAKE, cSHAKE, BLAKE2b, BLAKE2s, BLAKE3, Ascon-Hash/XOF/CXOF | `crypto-hashes` |
| Fast hashes | XXH3-64/128, XXH32, XXH64, RapidHash V3-64 | `fast-hashes` |
| MACs | HMAC-SHA-2/SHA-3, KMAC128/256, Poly1305, SipHash-1-3/2-4 for flood-resistant hash tables | `macs` |
| Key derivation | HKDF-SHA-2, PBKDF2-HMAC-SHA-2 | `kdfs` |
| Password hashing | Argon2d/i/id, scrypt, bounded PHC password records | `password-hashing` |
| Signatures and RSA | [ML-DSA-44/65/87](docs/mldsa.md), [SLH-DSA](docs/slhdsa.md) (all 12 FIPS 205 sets, pure and HashSLH-DSA), composite ML-DSA-65 with Ed25519 or ECDSA P-256 (RFC 10073), ECDSA P-384/P-256, Ed25519, RSA signing, verification, encryption, and key generation | `signatures` |
| Key exchange and KEMs | ML-KEM-512/768/1024, X-Wing (ML-KEM-768 + X25519, draft-connolly-cfrg-xwing-kem-11), HPKE Base mode (RFC 9180) with the X-Wing + ChaCha20Poly1305 and DHKEM(X25519) + AES-128-GCM suites, P-384 ECDH, P-256 ECDH, X25519 | `key-exchange` |
| AEADs | AES-GCM, AES-GCM-SIV, AES-SIV-CMAC, ChaCha20-Poly1305, XChaCha20-Poly1305, AEGIS-256, Ascon-AEAD128 | `aead` |
| Random generation | `ChaCha20Rng` | `chacha20-rng` |

NIST ends its approval of P-256, P-384, Ed25519, RSA, SHA-224, and SHA3-224 between 2027 and 2032.
The [algorithm status](docs/cryptographic-resilience.md#algorithm-status) gives each date and replacement.

`ChaCha20Rng` accepts a caller-supplied seed and works without `std` or `alloc`.
`rand_core` adds generator traits. With `os-entropy`, the operating system can supply the seed.

Signature and KEM keys import and export standard DER (PKCS #8 and SubjectPublicKeyInfo)
for ECDSA, Ed25519, RSA, ML-DSA, composite ML-DSA, ML-KEM, and SLH-DSA.

AEGIS-256 and XChaCha20-Poly1305 can read an immutable input and write directly to a separate buffer.
Use `AeadDirect` to open a message and `aead::expert::AeadWithNonce` to seal it with a unique protocol nonce.
`AeadGather` encrypts multiple plaintext slices into one ciphertext, and decrypts one ciphertext in place across
ordered segments, for AES-GCM and ChaCha20-Poly1305.
With `aes-gcm`, `aead::expert::quic_lb` encrypts QUIC-LB connection IDs (draft-ietf-quic-load-balancers-22).
BLAKE3 supports reader, file, and batch hashing, and an expert decoder verifies sequential unkeyed Bao combined streams.
`hashes::expert::BLAKE3_PORTABLE_SOURCE` holds the source text of the portable BLAKE3 compression function.
The [feature guide](docs/features.md#capability-features) describes these APIs and their allocation and `std` requirements.

The WebSocket accept digest exists only for protocol compatibility.
It needs the `websocket-sha1` feature.
No umbrella feature, including `full`, enables it.

See [docs.rs](https://docs.rs/rscrypto) for exact types and methods.
The [API compatibility notes](docs/api-compatibility.md) cover the migrations from v0.13 and v0.15, output types, collection seeds, and retained method names.

## TLS and QUIC provider

Use [`rscrypto-rustls` 0.4.1](rscrypto-rustls/README.md#install) with `rscrypto` 0.16.1 and `std`.
For a direct rustls dependency, use the provider's version, so that the configuration types match.
The [provider quick start](rscrypto-rustls/README.md#quick-start) shows how to prefer or require hybrid key exchange.

| Capability | Coverage |
| --- | --- |
| TLS | TLS 1.3 and opt-in TLS 1.2 ECDHE suites |
| Client privacy | [Encrypted Client Hello](rscrypto-rustls/README.md#connect-with-encrypted-client-hello) with X25519, HKDF-SHA256, and AES-128-GCM |
| Key exchange | In this order: X25519MLKEM768, SecP384r1MLKEM1024, MLKEM1024, P-384, X25519, P-256. SecP256r1MLKEM768 and MLKEM768 are optional. |
| Authentication | [ML-DSA-44/65/87](rscrypto-rustls/README.md#require-post-quantum-key-exchange-and-authentication), ECDSA P-256/P-384, Ed25519, RSA. The composite features `mldsa65-ed25519` and `mldsa65-ecdsa-p256` use provisional code points. |
| QUIC | Packet and header protection for QUIC v1 and v2 through rustls. Any transport can use Initial keys, Retry tags, connection IDs, and reset and address tokens. |

The provider supports mutual authentication and caller-supplied entropy.
Use [stateless tickets](rscrypto-rustls/README.md#share-session-tickets) for session resumption.
`rustls` implements TLS.
`rustls-webpki` validates certificate paths.
Your application supplies the QUIC transport.

## Platforms and dispatch

The build target determines which backends can run.
With `std`, `rscrypto` also detects CPU features at run time.
If no accelerated backend applies, it uses portable Rust.

The [platform guide](docs/platforms.md) lists supported targets, `no_std` behavior, and the limits of `portable-only`.
Run the [introspection example](docs/platforms.md#inspect-one-build) to see which kernel handles a given input length.

## Assurance

**`rscrypto` has not had a third-party security audit.**
The project makes no claim of FIPS 140-3 validation, formal verification, or constant time for the whole crate.
[Report a vulnerability privately](https://github.com/loadingalias/rscrypto/security/policy).

A security claim applies only while its evidence passes. Missing or stale evidence removes the claim.

- **Correctness.**
  Tests use NIST, RFC, upstream, and Wycheproof vectors.
  They also use independent implementations, property tests, and negative tests.
  [Miri](docs/test-vector-coverage.md#miri) checks selected portable paths.
- **Fuzzing.** Fuzz targets compare each result and each rejection with an independent implementation where one exists.
  Tests replay minimized inputs. A separate job runs them with sanitizers.
- **Backends.** Differential tests compare accelerated backends with portable Rust on native targets.
  They cover lengths, alignments, tails, state transitions, dispatch, and fallback.
  CI emulates the CPU features that its hosts do not have, such as the
  [x86-64 SHA-512 instructions](docs/platforms.md#notes-by-primitive).
- **TLS and QUIC.** Provider tests compare results with ring and AWS-LC.
  [Interoperability tests](scripts/README.md#test-entry-points) use OpenSSL, Go TLS, quic-go, and a defined BoGo TLS 1.2/1.3 profile.
- **Constant time.** [`ct.toml`](ct.toml) lists the operations under test.
  Checks include linked binary inspection, BINSEC proofs for fixed-shape kernels, DudeCT timing tests, and Valgrind Memcheck on Linux.
  Each claim covers only the tested operation, target, features, compiler, and profile.
  Branchless source alone cannot establish constant-time execution.
- **Secrets.**
  `SecretBytes`, `SecretVec` and `SecretString` redact `Debug` output and clear initialized storage on drop.
  [Selected operations](docs/secret-lifecycle.md#dead-stack-scrub) also overwrite temporary stack storage.
  [Residue checks](docs/secret-lifecycle.md#limits-of-the-residue-results) cover specific builds and exclude registers.
  [Copy rules](docs/secret-ownership.md) vary by type.
  For example, keyed BLAKE2 and BLAKE3 states support `Clone`.
- **Failures.** Verification errors hide the reason for failure. A failed AEAD open clears unauthenticated plaintext.

See the [threat model](THREAT_MODEL.md), [test evidence](docs/test-vector-coverage.md),
[constant-time model](docs/constant-time.md), and [secret lifecycle](docs/secret-lifecycle.md).

## Performance

The [v0.16.1 survey](benchmark_results/OVERVIEW.md#v0161-release-measurements) covers Intel and AMD on Linux and Windows, and Arm64 on Linux.
Across 5,160 [primary comparisons](benchmark_results/OVERVIEW.md#primary-operations), `rscrypto` was faster in 3,785, tied in 1,090 and slower in 285.
The ratio divides the fastest external median time by the `rscrypto` median for [equivalent work](docs/benchmarking.md#comparison-rules).
Ratios from 0.95 through 1.05 count as ties.

Three groups of operations take [less time than in v0.16.0](benchmark_results/OVERVIEW.md#faster-operations-in-v0161) on x86-64 Linux:

| Operation | Intel | AMD Zen 5 |
| --- | ---: | ---: |
| BLAKE3 on one thread, up to 4 KiB | 8% less | 32% less |
| SHA-384 and SHA-512, from 256 B | 29% less | 28% less |
| First TLS 1.3 flight with X25519MLKEM768 | 18% less | 26% less |

Across 11,316 comparisons, 748 medians missed the [3% time target](docs/benchmarking.md#scorecard).
The [operation tables](benchmark_results/OVERVIEW.md#ratios-by-operation) show 728 losses.
In the other 20 cases, the interval still reached the target.

## Project

The guides and examples describe the source in this repository.
For a published version, use the matching [API documentation](https://docs.rs/rscrypto).
The [user promises](docs/specs/promises.md) state what each release keeps and which check measures each promise.

[`CHANGELOG.md`](CHANGELOG.md) lists published changes.

## License

Licensed under [Apache-2.0](LICENSE). Six ChaCha20-Poly1305 assembly files adapted from AWS-LC and
BoringSSL keep their [ISC](LICENSE-ISC) license, so the package license is `Apache-2.0 AND ISC`.
