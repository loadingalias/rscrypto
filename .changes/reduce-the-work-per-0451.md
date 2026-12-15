---
"rscrypto" = "patch"
---

Reduce the work per SHA-256 round on AArch64. Use three-input XOR instructions for AEGIS-256 on x86-64 with AVX-512VL. Keep AEGIS-256 block operations inline on RISC-V and in vector registers on POWER.
