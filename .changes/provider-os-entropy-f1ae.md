---
"rscrypto-rustls" = "minor"
---

The `getrandom` feature is now `os-entropy`. The provider takes operating-system entropy from rscrypto, so no entropy crate enters its dependencies.
