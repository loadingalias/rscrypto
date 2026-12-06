---
"rscrypto-rustls" = "minor"
---

Add cnsa2_provider(), which follows the CNSA 2.0 profile for TLS 1.3 (draft-becker-cnsa2-tls-profile-07): TLS_AES_256_GCM_SHA384, ML-KEM-1024 key establishment, ML-DSA-87 signatures and certificate paths, and ML-DSA-87 signing keys only. Peers and keys outside the profile fail closed.
