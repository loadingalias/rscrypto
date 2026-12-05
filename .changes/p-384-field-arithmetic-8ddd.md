---
"rscrypto" = "patch"
---

P-384 field arithmetic keeps its Montgomery quotient as a shift and an add on secret limbs. LLVM folded it into a multiply by 2^32 + 1, and IBM Z then multiplied a secret limb in hardware (MSGR) in P-384 ECDH without the PCC instruction. IBM Z P-384 ECDH and ECDSA now keep the fixed-work multiplier for every secret product.
