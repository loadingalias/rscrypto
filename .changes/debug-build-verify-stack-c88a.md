---
"rscrypto-rustls" = "patch"
---

Signature verification runs each algorithm family in its own function. The stack of one verification holds only that family's key and signature, which makes a debug build use less stack.
