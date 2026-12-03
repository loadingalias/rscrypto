---
"rscrypto" = "patch"
---

A debug build (Cargo `dev` profile) of the TLS 1.3 path of `rscrypto-rustls` now needs little stack. No rscrypto function on that path needs a frame above 64 KiB, and the deepest handshake of the provider's stack worker uses at most 138 KB on x86-64 Linux, AArch64 Linux, and x86-64 Windows, down from 1.3 MB. Builds without debug assertions compile the same machine code for the changed arithmetic and kernels. The constructors of boxed ML-DSA, ML-KEM, and X-Wing keys (the `*_in` functions) now get zeroed memory from the allocator (`Allocator::allocate_zeroed`) and fill it in place, so a by-value copy of the key no longer passes through the stack.
