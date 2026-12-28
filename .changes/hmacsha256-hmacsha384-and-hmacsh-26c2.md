---
"rscrypto" = "patch"
---

`HmacSha256`, `HmacSha384`, and `HmacSha512` have `compute_into`. It writes the tag of a message in parts and does not change the keyed value. So one key schedule serves many messages, also from more than one thread at a time.
