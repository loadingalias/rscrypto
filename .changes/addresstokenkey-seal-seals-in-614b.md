---
"rscrypto-rustls" = "minor"
---

AddressTokenKey::seal seals in place in a caller slice: the plaintext followed by OVERHEAD spare bytes. It takes the same buffer form as open and replaces the Vec form. A token seal or open allocates only what constructing its one-use AES-256-GCM key allocates: nothing with AES hardware, and the fallback key schedule without it, as in a `portable-only` build.
