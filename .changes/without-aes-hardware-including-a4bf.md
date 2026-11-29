---
"rscrypto" = "patch"
---

Without AES hardware, including WebAssembly, x86-64 without AES-NI, and `portable-only` builds, AES-GCM, AES-GCM-SIV, AES-SIV, QUIC header protection, and QUIC-LB run the bitsliced fixslice AES on every target. It encrypts four blocks in each call and replaces the per-byte GF(2^8) inversion of the previous portable cipher. On a target with an AES hardware backend and `alloc`, a key that this fallback serves allocates its schedule once at construction, as on RISC-V before, so a key that hardware serves stays small. Construction with AES hardware, on WebAssembly, or without `alloc` does not allocate. Sealing, opening, and mask generation never allocate.
