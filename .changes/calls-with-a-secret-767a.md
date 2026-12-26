---
"rscrypto" = "patch"
---

Calls with a secret leave no key material on the stack. Each AEAD, MAC, key derivation, password hash, random generator, and private-key operation now overwrites the stack that it used. Before, many calls left round keys, hash states, parts of a private scalar, or the correct tag of a rejected message there. ML-KEM and ML-DSA overwrite only the stack of their secret SHA-3 calls. A caller that moves a returned secret still leaves a copy in its own frame.
The overwrite costs 2 ns to 41 ns for most calls on Intel, AMD, and Graviton4. An ephemeral P-256 or P-384 key takes 33 ns to 146 ns longer, and a fill of 4 KiB from `ChaCha20Rng` 7% to 14% longer.
