---
"rscrypto" = "patch"
---

On RISC-V, the scalar AES kernels (Zkne and Zknd) use stable `asm!`: the RV64 AES backends no longer need the unstable `riscv_ext_intrinsics` feature. They still need nightly Rust for `portable_simd` and `riscv_target_feature`.
