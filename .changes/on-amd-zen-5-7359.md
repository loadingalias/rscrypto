---
"rscrypto" = "patch"
---

On AMD Zen 5, BLAKE3 now aligns the loop for 17 to 32 chunks to 64 bytes.
On Windows, one thread hashed 64 KiB in 3% less time than a rebuild of 0.16.1 (median of 12 runs per build).
The rebuild did not reproduce the slowdown in the 0.16.1 release benchmarks.
