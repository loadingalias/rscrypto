---
"rscrypto" = "patch"
---

On Arm64, data-independent timing (DIT) covers each RSA private-key call from start to end, and each thread of a parallel Argon2 fill. Before, RSA key import and export, the removal of padding, and the added Argon2 threads ran without it.
