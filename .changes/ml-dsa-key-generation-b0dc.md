---
"rscrypto" = "patch"
---

ML-DSA key generation, verification, and signing with an unprepared key are faster. Signing with an unprepared key expands the public matrix once per signature, not once per rejection attempt, except on bare metal (target_os none or uefi), which keeps its smaller stack bounds. Matrix rejection sampling runs eight candidates at a time with AVX2 on Linux and Windows x86-64. The secret-noise sampler compacts the four bit planes of a block with one fixed-shift network.
