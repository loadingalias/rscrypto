---
"rscrypto" = "patch"
---

Standalone Poly1305 and SipHash (SipHash13, SipHash24, and SipRandomState) now carry the ct-intended constant-time claim for the key and the keyed state. See docs/constant-time.md for the evidence.
