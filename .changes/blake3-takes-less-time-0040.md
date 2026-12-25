---
"rscrypto" = "patch"
---

BLAKE3 takes less time on AArch64: about half for extendable output of 256 bytes or more, and 20% to 40% less for inputs of 2.3 to 3 KiB. IBM Z, POWER, RISC-V, and WebAssembly SIMD128 now also write extendable output in four vector lanes. Each CPU has one BLAKE3 kernel, and `hashes::introspect` reports it for every input length. Hash outputs stay the same.
