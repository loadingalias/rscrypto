---
"rscrypto" = "patch"
---

On POWER, ML-DSA now blinds the forward NTT of secret polynomials in every build, including `portable-only`. Before, only the vector backend blinded it. Some POWER10 hosts run scalar multiplies with fewer slow samples on zero operands than on random operands, so repeated small coefficients no longer reach the scalar multiplier. Signatures and keys do not change. On POWER, the zero-operand scalar Montgomery and scalar inverse NTT timing cases are now diagnostics; the dense cases stay required.
