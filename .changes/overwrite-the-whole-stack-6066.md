---
"rscrypto" = "patch"
---

Calls with a secret now overwrite all of the stack that they use, also with Cargo's default release profile. In 0.16.0 and 0.16.1, the overwrite was too short in the calls below, so parts of a key or of a keyed state could stay on the stack. In the release profile of this repository:
- On x86-64 and Arm64: `decrypt_in_place_segments` of ChaCha20-Poly1305, and `encrypt_into` and `decrypt_into` of XChaCha20-Poly1305. On POWER: only the first one.
- On x86-64 Windows, also: ML-DSA signing and key generation, RSA key generation, `ChaCha20Rng`, HMAC, HKDF, and PBKDF2 with SHA-2, keyed BLAKE2b and BLAKE3, and XChaCha20-Poly1305 in place.
- On Arm64 Windows, also: Poly1305 and HMAC with SHA-3.
- On 32-bit Arm: AEGIS-256, Ed25519, X25519, SLH-DSA-SHA2-192f, and HMAC with SHA-2.

With Cargo's default release profile, the overwrite was too short in more calls. Examples are Argon2 on each system, RSA key generation on x86-64 and Arm64, and SLH-DSA with SHA-2 on Arm64. Some constructors also left a second copy of the key that they return. The new sizes leave room for other compiler versions, and they fit the code of Rust 1.100, 1.101, and the 1.103 nightly.

On each system, AEGIS-256 `decrypt_into` no longer leaves the valid tag of a rejected message on the stack.

On x86-64 Linux with AVX2, the ChaCha20-Poly1305 kernels returned with a product of the one-time Poly1305 key in a register, and the next function could save it on the stack. They now clear this register. With AVX-512, `encrypt_gather` could leave one byte of the plaintext there in the same way.

On x86-64 Windows, AES-GCM, AES-GCM-SIV, AES header protection, ChaCha20-Poly1305, and keyed BLAKE3 left keys or hash states on the stack outside the overwritten part. The Windows calling convention passes vectors there, and a stack probe saves registers there. These functions now pass the vectors in registers, and the BLAKE3 kernel for Zen 5 clears the registers that a probe saves.

On Arm64, `with_data_independent_timing` no longer leaves a copy of the result of your closure on the stack.

To limit the cost, `ChaCha20Rng` now overwrites its stack once for each read, not once for each 480 bytes. The `try_generate_with` functions of the P-256 and P-384 ECDH keys overwrite 512 bytes, not 4 KiB or 8.5 KiB.

On Linux, ML-KEM encapsulation and decapsulation need 3 to 14 KiB less stack. ML-KEM key generation and ML-DSA signing need up to 3 KiB more.
