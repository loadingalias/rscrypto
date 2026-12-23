---
"rscrypto-rustls" = "patch"
---

Short TLS records take less time, because the nonce and the tag no longer wait for the stores before them. On Intel and AMD, a 64-byte AES-128-GCM record seals in 8% to 27% less time and opens in 21% to 47% less time. A ChaCha20-Poly1305 record of that size takes 6% to 14% less time.
