---
"rscrypto" = "patch"
---

BLAKE3 clears its working copies of the last input block and of the output each time that keyed hashing or key derivation produces extendable output. Hash outputs and the public API stay the same.
