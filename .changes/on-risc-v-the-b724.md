---
"rscrypto" = "patch"
---

On RISC-V, the Zknh SHA-2 kernels build on stable Rust 1.100: `sha2` and the features that need it no longer need nightly Rust on `riscv64gc-unknown-linux-gnu` or `riscv32imac-unknown-none-elf`.
