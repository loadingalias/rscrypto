---
"rscrypto" = "patch"
---

Remove secret-dependent branches that Valgrind Memcheck found. P-384 field inversion, the ML-DSA field arithmetic, the portable ML-KEM base-case multiplication, and the Poly1305 block functions no longer use checked arithmetic on secret values. RSA private operations range-check and reduce secret representatives without branches, including the RSA-2048 AArch64 Montgomery reduction. P-256 and P-384 key generation checks each candidate scalar without an early exit. The Ed25519 and X25519 base-point multiplication and the portable P-256 and P-384 ECDH multiplication recode the secret scalar without checked arithmetic. The portable X25519 public-key derivation maps the Edwards point to its Montgomery coordinate without a branch. On AArch64, ECDSA secret-key import and key generation check the scalar range with data-independent timing set. Results are unchanged.
