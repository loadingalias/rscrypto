---
"rscrypto-rustls" = "patch"
---

Install session ticket keys in their final slots and clear temporary stack storage after each draw.
Rotate keys without moving the previous key. Clear the generator argument when a replay stream takes ownership.
