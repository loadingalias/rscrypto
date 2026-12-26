---
"rscrypto" = "patch"
---

On IBM Z, `Argon2Block` is aligned to 8 bytes, not to 64, and an Argon2 call takes less stack.
