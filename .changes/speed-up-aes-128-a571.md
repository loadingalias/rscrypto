---
"rscrypto" = "patch"
---

Speed up AES-128-GCM and AES-256-GCM key construction. A new key computes only the GHASH powers that short messages use: 16 with AVX-512 on x86-64, four on other x86-64 CPUs, and eight on AArch64 macOS and Linux. The first message that reaches a wider batch kernel computes the powers of its window. The context is built in the caller's storage on every target. Ciphertexts and tags are unchanged.
