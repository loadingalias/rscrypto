---
"rscrypto" = "patch"
---

RSA keys of each even length from 2048 through 8192 bits work. Before, key generation and import refused about half of these lengths, such as 2112, 3074, and 3136 bits. Signing and decryption failed at random when the length is not a multiple of 8, for example in 40% of the calls at 3138 bits. Keys of 2048, 3072, and 4096 bits had none of these failures.
A signature with a caller-supplied random source ignores the bits above the modulus length in each blinding value. Before, it refused a value with one of these bits.
