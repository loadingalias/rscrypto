---
"rscrypto" = "patch"
---

Every feature now compiles on stable Rust for `powerpc64le-unknown-linux-gnu`, `s390x-unknown-linux-gnu`, and `riscv64gc-unknown-linux-gnu`. Before, features such as `aes-gcm`, `chacha20-rng`, and `ml-kem` stopped with error `E0554` there, unless the build used `portable-only`.

**On these three targets, enable the new `nightly` feature to keep the vector backends.** They need nightly Rust. Without `nightly`, the affected features run portable Rust, or the CPACF and scalar RISC-V instructions that stable Rust can use. The results are the same, but the speed is lower. The constant-time evidence for these targets covers only builds with `nightly`. On all other targets, `nightly` changes nothing.
