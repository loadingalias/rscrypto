---
"rscrypto" = "patch"
---

P-256 ECDSA signing on x86-64 CPUs without BMI2 uses the portable order reduction. Before, it ran a BMI2 instruction and stopped with an illegal-instruction fault.
