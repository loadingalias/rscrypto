---
"rscrypto" = "patch"
---

On RISC-V with Zvkned or Zkne, AES-128 and AES-256 key setup uses the vector (`vaeskf1`, `vaeskf2`) or scalar (`aes64ks1i`, `aes64ks2`) key schedule instructions in place of a per-byte GF(2^8) S-box, so AES-GCM, AES-GCM-SIV, AES-SIV, and QUIC key construction is faster.
