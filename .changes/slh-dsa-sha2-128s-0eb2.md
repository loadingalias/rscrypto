---
"rscrypto" = "patch"
---

SLH-DSA-SHA2-128s key generation, PKCS #8 import into a caller allocation, and deterministic and hedged signing now carry the ct-intended constant-time claim. See docs/constant-time.md for the evidence.
