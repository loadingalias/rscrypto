---
"rscrypto" = "patch"
---

BLAKE3 streaming updates compress the complete blocks of a chunk in one kernel call. On AArch64, short updates no longer make one call for each block.
