---
"rscrypto-rustls" = "patch"
---

The provider now overwrites the stack after each call that moves a secret, also with Cargo's default release profile. Before, it did this only for record, packet, ticket, and HMAC keys, and on Arm64 Linux for address tokens. Now it also covers HKDF states, HPKE keys, each key exchange, the load of a signing key, and each QUIC key.

A completed key exchange no longer leaves its private key in the heap block that it frees.

The construction of a record, packet, or ticket key now overwrites 6 KiB of stack, not 32 KiB. On Intel Xeon 6, the old overwrite took 23% of a resumed TLS 1.2 handshake.
