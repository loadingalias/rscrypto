---
"rscrypto" = "patch"
---

SHA-3, SHAKE, cSHAKE, KMAC, and HMAC with SHA-3 take less time on Arm64 Linux. ML-KEM, ML-DSA, and SLH-DSA with SHAKE also gain, because they use the same permutation. Outputs stay the same.
