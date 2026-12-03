---
"rscrypto" = "patch"
---

The portable AES cipher and the SHA-1 of `WebSocketAcceptDigest` are now rscrypto's own code, in place of code adapted from RustCrypto `aes` and `sha1`. This covers the bitsliced AES, the RISC-V AEGIS-256 state update, and the portable, x86-64 SHA-NI, and AArch64 SHA-1 kernels. Results are unchanged.
