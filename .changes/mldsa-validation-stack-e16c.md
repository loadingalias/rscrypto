---
"rscrypto" = "patch"
---

Importing an expanded ML-DSA secret key (`try_from_slice`, `from_pkcs8_der`, and their `_in` forms) now needs about half the stack: its validation holds s1 and one row of s2 and t0, not the whole signing state. On POWER, the ML-DSA-87 import frame fell from 28,096 to 13,792 bytes. The validation also skips 3K polynomial transforms (24 for ML-DSA-87), and it accepts and rejects the same keys with the same errors.
