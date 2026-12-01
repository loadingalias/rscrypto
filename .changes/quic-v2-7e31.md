---
"rscrypto-rustls" = "minor"
---

QUIC version 2 (RFC 9369) gets Initial keys and Retry integrity tags. `quic::initial_keys`, `quic::retry_integrity_tag`, and `quic::is_valid_retry` now take the connection's `rustls::quic::Version` as their first argument.
