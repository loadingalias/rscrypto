---
"rscrypto" = "patch"
---

ECDSA P-384 on targets without its field assembly (POWER, IBM Z, RISC-V, Windows on Arm, WASM, and `portable-only` builds) now uses the owned P-384 field arithmetic of P-384 ECDH, in place of code derived from Fiat-Crypto.
