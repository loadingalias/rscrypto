---
"rscrypto" = "patch"
---

On x86-64 Linux and Windows, each AES-GCM key is 1,024 bytes smaller, and a program that uses AES-GCM is about 72 KB smaller. rscrypto no longer has the kernel for batches of 128 blocks. In an HTTP/2 server on AMD Zen 5, AES-128-GCM responses of 1 KiB and 1 MiB took 3% more CPU time with this kernel than with the kernel for batches of 64 blocks. That kernel now also processes messages of 4 KiB and more. A loop that only encrypts such messages can be slightly slower. No measurement exists for that case.
