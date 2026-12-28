---
"rscrypto" = "patch"
---

SHA-384 and SHA-512 take 16% to 30% less time on x86-64 CPUs that have AVX-512 but no SHA-512 instructions, measured on Intel and AMD Zen 5. HMAC with these hashes takes 12% to 29% less time. CPUs with AVX2 also have a new kernel. Digests and tags stay the same.
