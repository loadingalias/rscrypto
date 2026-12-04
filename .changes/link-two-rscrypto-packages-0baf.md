---
"rscrypto" = "patch"
---

Link two rscrypto packages into one binary, such as two versions, or a Git and a registry copy of one version. Each assembly routine is now a Rust naked function, so its symbol and labels are unique to its package, also under fat LTO.
