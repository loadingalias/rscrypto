---
"rscrypto" = "patch"
---

Secret masks and selections pass through one register barrier on every target with stable `asm!`, in place of per-target `black_box` calls. ECDSA, ECDH, RSA, Ed25519, X25519, ML-KEM, and ML-DSA keep these values in registers, so LLVM cannot turn them into branches or early exits. On WASM the barrier is `black_box`. ML-KEM byte comparisons, including the PKCS #8 pairwise check, now use the barrier too.
