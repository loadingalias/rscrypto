---
"rscrypto-rustls" = "patch"
---

The TLS 1.2 PRF takes 18% to 49% less time on Intel and AMD Zen 5. The provider keeps the keyed HMAC state of a secret, not the secret, and runs its key schedule once.
