---
"rscrypto" = "patch"
---

AES-GCM, AES-GCM-SIV, and QUIC header-protection keys need less work to set up on x86-64 and Arm64. On Arm64, an AES-GCM message below 256 bytes, and the end of a longer one, takes one pass over its blocks. On Arm64, and on x86-64 with AVX-512, AES-GCM-SIV derives the keys of each message in registers. Ciphertexts, tags, and the public API stay the same.
