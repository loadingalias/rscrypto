---
"rscrypto" = "patch"
---

Clear sensitive buffers with a zero fill and a compiler read barrier on supported native targets.
Keep volatile stores on other targets and under Miri.
Keep portable BLAKE3 compression inside its block loops.
Give each admitted worker a subtree in parallel BLAKE3 hashing.
