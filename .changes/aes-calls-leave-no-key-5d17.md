---
"rscrypto" = "patch"
---

AES-GCM, AES-GCM-SIV, AES-SIV, AES header protection, and QUIC-LB leave no key material on the stack after a message. Before, some calls left round keys, hash-key powers, or CMAC subkeys in dead stack memory: AES-SIV and software AES on each target, AES-GCM-SIV on Arm64, and AES-GCM and AES-GCM-SIV on x86-64 without AVX-512. On POWER, the key schedule of an AES-GCM-SIV message was not cleared. A constructor still returns its context by value, so one moved copy can stay in the caller's frame.
