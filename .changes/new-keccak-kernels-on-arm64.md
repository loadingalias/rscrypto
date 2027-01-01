---
"rscrypto" = "patch"
---

SHA-3, SHAKE, cSHAKE, KMAC, and HMAC with SHA-3 take less time on Arm64 Linux. On Graviton4, one SHA3-256 or SHAKE128 message takes 5% to 6% less time, and `digest_pair` takes 42% less. ML-KEM-768 key generation takes 21% less time there, and ML-DSA-65 key generation 16% less. On Graviton5, one SHA3-256 or SHAKE128 message takes about 10% less time, and ML-KEM-768 key generation 10% less. SLH-DSA with SHAKE also gains. Outputs stay the same.
