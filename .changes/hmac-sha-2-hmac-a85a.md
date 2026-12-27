---
"rscrypto" = "patch"
---

HMAC-SHA-2, HMAC-SHA-3 and standalone Poly1305 verification now clear the temporary tag on both success and failure. The verification result and error type stay the same.
