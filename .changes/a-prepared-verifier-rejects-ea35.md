---
"rscrypto-rustls" = "patch"
---

A prepared verifier rejects each certificate chain with the same error as the rustls verifier, and verifies a rejected chain only once. Before, a chain that a revocation list refused could give `CertificateError::Other`, or the error of its server name, when the chain had a second path.
