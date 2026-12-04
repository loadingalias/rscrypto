---
"rscrypto-rustls" = "minor"
---

AddressTokenKey::seal seals in place in a caller slice: the plaintext followed by OVERHEAD spare bytes. It takes the same buffer form as open and replaces the Vec form. A token seal or open makes no heap allocation.
