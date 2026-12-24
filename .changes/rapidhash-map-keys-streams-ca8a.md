---
"rscrypto" = "patch"
---

RapidHash takes less time for the keys of hash maps, for inputs above 16 bytes on x86-64, and for long writes to `RapidStreamHasher` on x86-64. Hash outputs and the public API stay the same.
