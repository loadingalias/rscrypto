---
"rscrypto" = "patch"
---

In keyed hashing and key derivation, each BLAKE3 kernel clears its working copies of the input, the key, the chaining values, and the extendable output before it returns. Before, most kernels left them on the stack. The AVX2 assembly also clears its stack frame. `Blake3::new_keyed` and `Blake3::reset` write the key in place. Copies that the compiler spills from registers stay outside this change. Hash outputs and the public API stay the same.
