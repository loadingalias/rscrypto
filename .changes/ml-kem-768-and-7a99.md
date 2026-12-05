---
"rscrypto" = "patch"
---

ML-KEM-768 and ML-KEM-1024 encapsulation and decapsulation with an encoded key draw their encryption noise in batched SHAKE256 streams, as prepared keys already did.
