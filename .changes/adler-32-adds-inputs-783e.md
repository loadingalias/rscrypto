---
"rscrypto" = "patch"
---

Adler-32 adds inputs shorter than 16 bytes inline, four bytes per step, without a kernel call.
