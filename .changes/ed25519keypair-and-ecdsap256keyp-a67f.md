---
"rscrypto" = "patch"
---

`Ed25519Keypair` and `EcdsaP256Keypair` have `try_generate_with_in` and `from_pkcs8_der_in`. They write the secret key directly into a box from the allocator of the caller, such as an allocator of locked memory.
