---
"rscrypto" = "patch"
---

Argon2 on POWER8 and IBM Z computes the BlaMka products in vector registers, with vmulouw and vmlof. The POWER kernel now requires POWER8 vector support.
