# API compatibility choices

## Upgrade to 0.16.2

In 0.16.0 and 0.16.1, some calls could leave parts of a key or keyed state on the stack.
Version 0.16.2 extends the [stack cleanup](secret-lifecycle.md#dead-stack-scrub) for the [affected calls and targets](../CHANGELOG.md#0162---2027-01-01).

- On POWER, IBM Z, and RV64, enable [`nightly`](platforms.md#toolchain) in the application to keep the vector backends.
  Stable Rust uses the other available backends.
- For TLS and QUIC, update [`rscrypto-rustls` to 0.5.0](../rscrypto-rustls/README.md#install).
  Set any direct rustls dependency to `=0.24.0-dev.4`.

## SHA-384 and SHA-512 values before v0.16.1

Releases 0.1.0 to 0.16.0 give wrong SHA-384, SHA-512, and SHA-512/256 digests on x86-64 CPUs with the SHA-512 instructions.
Examples are Intel Arrow Lake-S, Lunar Lake, Panther Lake, and Clearwater Forest.
Other CPUs gave correct digests, and SHA-224 and SHA-256 were correct on every CPU.
Enable `sha2` and call `hashes::introspect::kernel_for::<Sha512>(128)` after the upgrade.
The result `x86-sha512` identifies the affected backend.

Each operation that uses one of these hashes was wrong there too:

- HMAC, HKDF, and PBKDF2 with SHA-384 or SHA-512
- Ed25519, and ECDSA and RSA with one of these hashes
- SLH-DSA with a SHA2-192 or SHA2-256 parameter set, and composite ML-DSA-65
- TLS cipher suites with SHA-384, and the verification of certificates signed with one of these hashes

After the update, make each value again that an affected CPU made with an earlier release:
digests, tags, derived keys, password verifiers, signatures, Ed25519 public keys, and key pairs of these SLH-DSA sets.
An Ed25519 secret key stays valid, but its public key changes. A PKCS #8 file that holds the old public key fails to import with `InvalidSecretKey`.
An SLH-DSA private key holds its public root. v0.16.1 computes another root and refuses the old key with `InvalidSecretKey`, so generate a new key pair.
If such a derived key encrypts data, first decrypt the data on an affected CPU with the earlier release. Then encrypt it again with a new key.
[SHA-512 backends](platforms.md#notes-by-primitive)

## Checksum dispatch changes since v0.13

Remove `diag` from Cargo feature lists. Enable the primitive you inspect, such as `crc32` or `adler32`.
Replace `checksum::diag` with `checksum::introspect`. Use `kernel_for::<T>(len)` to read the production selector for an input length in bytes.
The detailed CRC-32 and CRC-64 reports retain the polynomial, length, architecture, and selected kernel.
For Argon2, enable `argon2` and call `auth::argon2::active_kernel()` to read the selected compression kernel.

Remove uses of `CrcForce`, `CrcConfig`, `Adler32Force`, `Adler32Config`, and their `config()` accessors.
The CRC reports dropped `SelectionReason`, `reason`, and `effective_force`.
The library no longer reads `RSCRYPTO_CRC*_FORCE` or `RSCRYPTO_ADLER32_FORCE`.
To exercise a subset of the host's capabilities, set the mask before detection in a fresh process.
[Platform selection](platforms.md#backend-selection) · [Checksum reports](../src/checksum/introspect.rs)

## Operating-system entropy since v0.13

Rename the `getrandom` Cargo feature to `os-entropy`. The `rscrypto-rustls` feature has the same new name.
rscrypto now reads operating-system entropy itself, with no dependency.
Each helper that returned `getrandom::Error` now returns `EntropyError`. A failed read zeroes the output.
`entropy::fill` fills a caller buffer from the operating system.
Linux and Android need glibc 2.25, musl 1.1.20, or Android API 28.
A target with no operating-system source does not compile with `os-entropy`. Use the `*_with` constructors there.
[Capability features](features.md#capability-features)

## ChaCha20-Poly1305 random nonces since v0.13

`ChaCha20Poly1305` no longer has the `seal_random*` methods, so these calls fail to compile.
To keep 12-byte nonces, move a fresh key into `ChaCha20Poly1305SealingKey::new(key)`.
Keep one sealing key for each sender. Each of its `seal` methods returns a unique nonce with the ciphertext.
Existing receivers open these messages with `ChaCha20Poly1305`.
For random nonces, use XChaCha20-Poly1305 on both peers. Its nonce has 24 bytes.
Generic code that calls `seal_random*` needs the `RandomNonceAead` bound.

## RSA key-generation errors since v0.15

`RsaKeyGenerationError` is generic over the error of the random source. Match `Random(_)` in place of `EntropyUnavailable`.
`RsaPrivateKey::generate` and `generate_with_policy` return `RsaKeyGenerationError<EntropyError>`.
To supply the random bytes, call `RsaPrivateKey::try_generate_with`. It does not need `os-entropy`.

## Gather encryption output since v0.15

`AeadGather` encryption can write plaintext to the output and encrypt it there.
Do not give it memory that another party can read before the call returns. A failed call leaves no plaintext there.

## Data-independent timing of AEAD calls since v0.15

Gather encryption, segmented decryption, and the AEAD calls into uninitialized output no longer set Arm data-independent timing (DIT) for each call.
To keep DIT on AArch64, hold one `traits::ct::with_data_independent_timing` scope around these calls.
[Arm data-independent timing](constant-time.md#arm-data-independent-timing)

## Hash outputs and collection seeds

`Blake3::digest` and `Blake3::digest_const` return `[u8; 32]`, like the other fixed-size digests.
Keyed output has its own type, `Blake3KeyedHash`, with `ct_eq`.

`Xxh3BuildHasher::default()` and `new()` use the fixed seed zero. `with_seed` selects another fixed seed.
Use it only for trusted keys. When an attacker can choose the keys, use `SipRandomState`.

## AEAD aliases

`Aead::decrypt_in_place_detached` and `AeadWithNonce::encrypt_in_place_detached` are aliases of the
`*_in_place` methods. They have the same bounds, errors, and state after a failure.

## Parameter and platform names

`Argon2Params` and `ScryptParams` have `get_*` accessors.
`platform::get()` returns the architecture and the capabilities.
`platform::caps()` and `platform::arch()` return one of them.
