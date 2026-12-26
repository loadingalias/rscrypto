---
"rscrypto" = "patch"
---

Short AEGIS-256 messages take 4% to 19% less time, and the check of an HMAC-SHA-256 tag a fifth less. Poly1305 takes 4% to 39% less time up to 256 bytes on x86-64, and BLAKE3 4% to 11% less up to 1 KiB on Arm64. On AMD, AEGIS-256 takes 7% longer to encrypt 16 KiB. Tags, digests, and ciphertexts stay the same.
