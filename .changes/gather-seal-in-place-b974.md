---
"rscrypto" = "patch"
---

Gather encryption copies short slices into the output and seals them there with the in-place kernels. A long AES-GCM slice still goes straight to the kernel.
On x86-64 with AVX-512, an AES-GCM record with more than one payload slice stays on the wide kernels. On Linux x86-64 without AVX-512, ChaCha20-Poly1305 records above 1 KiB seal in one pass.
On x86-64 with AVX-512 and on AArch64, short AES-GCM messages start sooner: no load waits for the stores before it.
The output can hold plaintext until the call returns. A failed seal leaves none of it there.
