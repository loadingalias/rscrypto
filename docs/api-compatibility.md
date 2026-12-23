# API compatibility choices

This guide covers the migration from v0.13 and existing caller contracts.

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

## Hash outputs and collection seeds

`Blake3::digest` and `Blake3::digest_const` return `[u8; 32]`, consistent with the
fixed-size digest APIs. Keep that output type without adding a second unkeyed
`Blake3Hash` wrapper. Keyed output already has the distinct `Blake3KeyedHash` type
and its `ct_eq` operation.

`Xxh3BuildHasher::default()` and `new()` keep the deterministic zero seed.
`with_seed` lets a caller select another deterministic seed.
The type's Rustdoc restricts it to trusted collection keys and directs callers
with attacker-controlled keys to a randomized collision-resistant builder.
Changing `Default` to obtain randomness would change reproducibility and introduce
an entropy requirement into this allocation-free API.

## AEAD aliases

Keep `Aead::decrypt_in_place_detached` and
`AeadWithNonce::encrypt_in_place_detached` as aliases of their respective
`*_in_place` methods. Existing callers retain the explicit detached-tag spelling.
The aliases delegate to the same implementation, with the same bounds, errors,
and post-failure state. Caller-supplied nonce encryption remains on the expert trait.
The AEAD foundation and API consistency tests cover the aliases.

## Parameter and platform names

Keep the published `get_*` accessors on `Argon2Params` and `ScryptParams`.
Their immutable values, units, and validation rules are documented at the methods.
Renaming them or adding parallel getters would add migration work or duplicate API
without changing those contracts.

Keep `platform::get()` for the `Detected` value containing architecture and capabilities.
Use `platform::caps()` or `platform::arch()` for one field.
The existing names and initialization rules remain the caller contract.
