---
"rscrypto" = "patch"
---

SLH-DSA secret-key import now checks the regenerated PK.root in fixed time, so the time of a rejected import no longer shows how much of the root matched.
