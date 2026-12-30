---
"rscrypto" = "patch"
---

Calls with a secret now overwrite all of the stack that they use in the release profile of this repository. In 0.16.0 and 0.16.1, the overwrite was too short in the calls below, so parts of a key or of a keyed state could stay on the stack:
- On x86-64 and Arm64: `decrypt_in_place_segments` of ChaCha20-Poly1305, and `encrypt_into` and `decrypt_into` of XChaCha20-Poly1305. On POWER: only the first one.
- On x86-64 Windows, also: ML-DSA signing and key generation, RSA key generation, `ChaCha20Rng`, HMAC, HKDF, and PBKDF2 with SHA-2, keyed BLAKE2b and BLAKE3, and XChaCha20-Poly1305 in place.
- On Arm64 Windows, also: Poly1305 and HMAC with SHA-3.
- On 32-bit Arm: AEGIS-256, Ed25519, X25519, SLH-DSA-SHA2-192f, and HMAC with SHA-2.

On each system, AEGIS-256 `decrypt_into` no longer leaves the valid tag of a rejected message on the stack.

On x86-64 Windows, AES-GCM, AES-GCM-SIV, AES header protection, ChaCha20-Poly1305, and keyed BLAKE3 left keys or hash states on the stack outside the overwritten part. The Windows calling convention passes vectors there, and a stack probe saves registers there. These functions now pass the vectors in registers, and the BLAKE3 kernel for Zen 5 clears the registers that a probe saves.
