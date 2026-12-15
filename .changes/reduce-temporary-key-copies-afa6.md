---
"rscrypto" = "patch"
---

Reduce temporary key copies in BLAKE3 hashing and batches.
Use the eight-word compression result for portable chunk chaining.
Avoid streaming hasher construction when Bao checks subtree ranges.
Validate a single pair once in `Blake3Tree::merge_level`.
Hashes and verification results stay the same.
