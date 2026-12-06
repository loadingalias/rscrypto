---
"rscrypto" = "patch"
---

On IBM Z, ECDSA P-256 and P-384 signing and public-key derivation compute the fixed-base product with the PCC instruction when the CPU offers it, as ECDH does.
