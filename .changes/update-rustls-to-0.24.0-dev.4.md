---
"rscrypto-rustls" = "minor"
---

The provider now needs rustls `=0.24.0-dev.4` and rustls-webpki `=0.104.0-alpha.9`. Use the same rustls version in your crate. This rustls release has these security fixes:
- A client without a certificate can no longer resume a session on a server that requires one.
- A resumed session can no longer outlive the certificates that verified it. The prepared verifiers give rustls this limit.
- Path building examines a limited number of intermediates.

`enforce_revocation_expiration` now also rejects a list before its issue time.
By default, a rustls client now sends a post-quantum key share and a classical one.
