---
"rscrypto" = "patch"
---

RSA key generation takes less than half the time. An RSA-3072 key takes 174 ms on Graviton4. It took 395 ms before.
Each generated prime passes trial division by 1,024 primes and 5 Miller-Rabin rounds, as FIPS 186-5 Table B.1 asks for 1024-bit primes. It ran 32 rounds before. Import still tests each prime with 32 bases.
The rounds run in pairs, and the Montgomery setup of a secret prime uses six squarings, not one step for each bit. Key import uses both.
