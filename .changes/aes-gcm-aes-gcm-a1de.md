---
"rscrypto" = "patch"
---

AES modes take less time on x86-64 and Arm64, above all for short messages and new keys. Measured on Intel, AMD, and Graviton4 against v0.15.0:
AES-GCM seals and opens 64 bytes in about half the time. AES-GCM-SIV takes 14% to 58% less time, depending on the size. AES-SIV takes a third of the time for 16 bytes and half for 64 bytes. An AES header-protection mask takes 16% to 45% less time, and a four-pass QUIC-LB block 6% to 19% less.
On x86-64 without AVX-512, AES-GCM takes 14% to 85% less time, and AES-GCM-SIV takes a third of the time or less.
Ciphertexts, tags, and the public API stay the same.
