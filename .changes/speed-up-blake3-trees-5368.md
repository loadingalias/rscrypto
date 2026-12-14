---
"rscrypto" = "patch"
---

Speed up BLAKE3 one-shot hashing, keyed hashing, key derivation, and XOF absorption of inputs longer than one chunk. Each tree level now compresses its parent nodes in full-width batches, and only the levels next to the root use narrow batches. On AArch64 Linux and macOS, the assembly and SVE2 kernels now accept input at any address, so an input that does not start on an 8-byte boundary no longer falls back to a slower per-block path. Outputs are unchanged.
