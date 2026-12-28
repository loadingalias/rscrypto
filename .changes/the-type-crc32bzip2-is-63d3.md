---
"rscrypto" = "patch"
---

The feature `crc32` has the new type `Crc32Bzip2`. It computes CRC-32/BZIP2, the checksum of each bzip2 block, with the carry-less multiply kernels of the other CRCs. The other checksums stay the same.
