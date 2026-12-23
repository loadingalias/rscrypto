---
"rscrypto" = "patch"
---

RSA key generation runs the Miller-Rabin rounds of FIPS 186-5 Table B.1: 5 for primes below 1536 bits, and 4 from there. It ran 32 before. Import still tests each prime with 32 bases.
The Montgomery setup of a secret prime uses word doublings and six squarings, not one step for each bit. Key generation and key import both use it. An RSA-3072 key takes about a third less time on Graviton4 and Apple Silicon.
