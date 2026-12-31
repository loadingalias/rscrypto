---
"rscrypto-rustls" = "patch"
---

The provider now compiles on stable Rust for POWER, IBM Z, and RV64 Linux. The new `nightly` feature enables the `nightly` feature of rscrypto. On these targets, it keeps the vector backends, which need nightly Rust.
