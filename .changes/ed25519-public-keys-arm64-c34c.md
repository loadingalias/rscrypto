---
"rscrypto" = "patch"
---

Ed25519 public keys derive faster on Arm64 Linux and macOS, because they use the assembly that signatures already use. The keys and the public API stay the same.
