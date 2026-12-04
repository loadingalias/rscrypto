---
"rscrypto-rustls" = "patch"
---

QUIC header-protection keys no longer leave an uncleared array copy of the key in the constructor's frame.
