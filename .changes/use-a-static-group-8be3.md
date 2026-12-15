---
"rscrypto-rustls" = "patch"
---

Use a static group list in `post_quantum_required_provider()` to avoid allocating and filtering the default list. The provider still requires `X25519MLKEM768` and uses rustls `=0.24.0-dev.3`.
