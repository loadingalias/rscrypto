---
"rscrypto" = "patch"
---

Correct SHA-384, SHA-512, and SHA-512/256 on x86-64 processors that use the SHA-512 instructions. An incorrect word order produced wrong digests and caused verification to reject valid certificate signatures.
