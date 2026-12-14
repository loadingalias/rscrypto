---
"rscrypto" = "patch"
---

Speed up BLAKE3 one-shot hashing, keyed hashing, key derivation, and XOF absorption of inputs longer than one chunk. Each tree level now compresses its parent nodes in full-width batches, and only the levels next to the root use narrow batches. On AArch64 Linux and macOS, the assembly and SVE2 kernels now accept input at any address, so an input that does not start on an 8-byte boundary no longer falls back to a slower per-block path. When a one-shot input or a streaming update ends in a partial chunk, its last complete chunks and the partial chunk share one SIMD pass where that costs less: four, eight, or sixteen lanes with AVX-512, and four lanes with NEON. `Blake3Tree::merge_level` no longer fills and clears 1,536 bytes of scratch on each call. Keyed and derive-key trees clear only the slots that a call uses. The Bao decoder hashes each chunk directly instead of through a streaming subtree. Outputs are unchanged.
