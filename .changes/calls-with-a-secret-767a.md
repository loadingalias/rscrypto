---
"rscrypto" = "patch"
---

Calls with a secret leave no key material on the stack. Each AEAD, MAC, key derivation, password hash, random generator, key-exchange, and private-key operation now overwrites the stack that it used. Before, many calls left round keys, hash states, parts of a private scalar, secret polynomials, or the correct tag of a rejected message there. A constructor that returns a key by value leaves no second copy. A caller that moves a returned secret still leaves a copy in its own frame.
The overwrite costs 2 ns to 41 ns for most calls on Intel, AMD, and Graviton4. An ephemeral P-256 or P-384 key takes 33 ns to 146 ns longer, and a fill of 4 KiB from `ChaCha20Rng` 7% to 14% longer. The preparation of an ML-KEM decapsulation key takes 3% longer on Graviton4 and up to 7% longer on Intel. The other ML-KEM, ML-DSA, X-Wing, and HPKE calls change by about 2% or less on both.
ML-KEM, ML-DSA, and X-Wing calls with a secret can use up to 16 KiB more stack. The overwrite has the same size on every target, also on microcontrollers.
