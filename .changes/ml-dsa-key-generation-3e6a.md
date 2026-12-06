---
"rscrypto" = "patch"
---

ML-DSA key generation compacts its secret noise without bit-by-bit memory updates, samples two noise streams at a time, and expands matrix rows in pairs, as signing and expanded-key import now also do.
