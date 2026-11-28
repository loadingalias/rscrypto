---
"rscrypto" = "patch"
---

Speed up portable X25519 on POWER, IBM Z, RISC-V, WASM, and other targets without the X25519 assembly: one carry pass per field multiplication, a one-product multiplication by the ladder constant, and carry-free ladder subtractions cut each ladder step by 9% to 24% of its instructions. Ed25519 and the X25519 public key gain from the same multiplication. `X25519PublicKey::from_bytes` and `X25519PublicKey::basepoint` are now `const fn`.
