---
"rscrypto" = "patch"
---

BLAKE3 takes less time on x86-64 CPUs with AVX-512. On AMD Zen 5, one thread takes 15% to 44% less time for up to 4 KiB, 2% less for 16 KiB, and 28% less from 64 KiB. On Intel, one thread takes up to 28% less time for up to 4 KiB, and the same time for longer inputs.
`Blake3::update_reader` on one thread takes 22% to 26% less time on Zen 5. It uses a stack buffer of at most 64 KiB and does not allocate.
Hash outputs and the public API stay the same.
