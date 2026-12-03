---
"rscrypto" = "patch"
---

On x86-64 CPUs with AVX-512, CRC-32 and the other CRCs that fold with VPCLMULQDQ, and Adler-32 with AVX-512 VNNI, align their 64-byte loads to the cache line for inputs longer than 32 KiB. A load across two cache lines reads both, which costs about a fifth of the throughput on data from L2; glibc places large allocations 16 bytes past a page boundary. From 2 KiB, the Adler-32 VNNI kernel also takes two blocks per step with eight accumulators. On Xeon 6975P-C, CRC-32 of 1 MiB now runs at 123.1 GB/s, up from 93.4, and Adler-32 at 131.3 GB/s, up from 86.0; libdeflate 1.26.1 runs at 123.3 and 125.5. From 4 KiB, Adler-32 is up to 45% faster on Zen 4 and up to 41% on Zen 5.
