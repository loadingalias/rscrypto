---
"rscrypto-rustls" = "minor"
---

The default key exchange groups are now X25519MLKEM768, SecP384r1MLKEM1024, MLKEM1024, P-384, X25519, and P-256, in this order. Before, they were X25519MLKEM768, X25519, P-256, and P-384. The new order also applies to `ClientProvider` and to opt-in TLS 1.2. ML-DSA authentication is now a default feature.
- P-384 is the first classical group. On the first connection to a server, a client makes a P-384 key in addition to its X25519MLKEM768 key. A server with X25519, but with neither X25519MLKEM768 nor P-384, needs one more round trip. rustls then remembers the group of that server. On 31 December 2026, `github.com`, `api.github.com`, and `ghcr.io` are such servers.
- The first ClientHello to a server is 75 bytes larger: 1,504 bytes for `localhost`. It can need a second TCP segment.
- ML-DSA makes a stripped client about 130 KiB larger on Arm64 macOS. To leave it out, set `default-features = false` and select the other features.
- `default_provider()` can now connect to `cnsa2_provider()` if each certificate uses ML-DSA-87.
- `post_quantum_required_provider()` also accepts SecP384r1MLKEM1024.
- X25519 and P-256 will leave the default groups before 2028. NIST disallows new use of P-256 after 2027, and it does not approve X25519 outside a hybrid. Both groups stay in the crate.

To keep the old list, set `provider.kx_groups = vec![X25519MLKEM768, X25519, SECP256R1, SECP384R1].into()` with the constants of `kx_group`.
