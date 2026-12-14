---
"rscrypto" = "patch"
---

Remove secret-dependent branches that Valgrind Memcheck found. P-384 field inversion, the ML-DSA field arithmetic, and the Poly1305 block functions no longer use checked arithmetic on secret values. RSA private operations range-check and reduce secret representatives without branches, including the RSA-2048 AArch64 Montgomery reduction. P-256 and P-384 key generation checks each candidate scalar without an early exit. The Ed25519 and X25519 base-point multiplication recodes the secret scalar without checked arithmetic. On AArch64, ECDSA secret-key import and key generation check the scalar range with data-independent timing set. Results are unchanged.
