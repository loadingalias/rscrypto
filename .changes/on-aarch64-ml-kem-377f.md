---
"rscrypto" = "patch"
---

On AArch64, `with_data_independent_timing` clears the stack slot of its result before it restores DIT, so a scope that returns a secret by value, such as HPKE `setup`, leaves no extra copy of it. ML-KEM key generation, preparation, encapsulation, and decapsulation, X-Wing encapsulation, and the HPKE `*_in`, single-shot `seal`, and single-shot `open` forms build their secret results in place. The HPKE key schedule builds its context without a moved copy on every target. On AArch64, stack use falls by up to 9.0 KB for ML-KEM key generation, 6.8 KB for HPKE X-Wing seal, and 4.4 KB for X-Wing encapsulation.
