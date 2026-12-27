---
"rscrypto-rustls" = "patch"
---

Compile checks now cover Arm64 iOS, Arm64 Android, and `wasm32-unknown-unknown`. On this WebAssembly target, disable default features and supply entropy and time.
