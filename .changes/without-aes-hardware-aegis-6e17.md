---
"rscrypto" = "patch"
---

Without AES hardware, AEGIS-256 runs the bitsliced fixslice AES round on every target, as RISC-V already did. It replaces the per-byte GF(2^8) inversion, so AEGIS-256 on WebAssembly, x86-64 without AES-NI, AArch64 without AES, and `portable-only` builds is faster.
