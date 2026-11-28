---
"rscrypto" = "patch"
---

The NEON, RVV, and AVX2 Poly1305 kernels of ChaCha20-Poly1305 and XChaCha20-Poly1305 clear their derived key powers when a message completes, as the AVX-512 IFMA kernel already does.
