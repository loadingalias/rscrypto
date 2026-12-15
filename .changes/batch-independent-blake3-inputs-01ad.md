---
"rscrypto" = "patch"
---

Batch independent BLAKE3 inputs of different lengths on AVX-512. Reduce single-pair merge and XOF overhead. Start serial BLAKE3 reader batches at 64 KiB on native AMD x86-64. The first read stays at 1 KiB. A reader panic can leave the current batch unabsorbed.
