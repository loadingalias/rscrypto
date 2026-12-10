---
"rscrypto" = "major"
---

The `getrandom` feature is now `os-entropy`, and rscrypto reads operating-system entropy itself, with no dependency. `entropy::fill` reads it: `getrandom` on Linux and Android, `getentropy` on Apple targets, `ProcessPrng` on Windows, and `random_get` on WASI preview 1. Each helper that returned `getrandom::Error` now returns `EntropyError`. A failed read zeroes the output. Linux and Android need glibc 2.25, musl 1.1.20, or Android API 28. A target with no operating-system source fails to compile with the feature; use the `*_with` constructors there.
