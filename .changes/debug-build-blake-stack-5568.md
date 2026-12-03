---
"rscrypto" = "patch"
---

A debug build (Cargo `dev` profile) of BLAKE3 and BLAKE2b now needs little stack. No function of the library needs a frame above 64 KiB on x86-64, AArch64, POWER, IBM Z, or RISC-V Linux, down from 750 KB for the BLAKE3 AVX-512 kernel and 81 KB for BLAKE2b. The one exception is the BLAKE3 reader (`Blake3::update_reader` and `update_file`), which holds its 64 KiB stack buffer by design and now needs at most 68 KB, down from 199 KB. Builds without debug assertions compile the same machine code for the BLAKE3 and BLAKE2b kernels.
