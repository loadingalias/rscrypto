# Benchmark overview

This file holds the current benchmark record. A ratio divides the fastest external library's median
time by the `rscrypto` median time for the same work, so a ratio above 1.00x favors `rscrypto`. A
tie is 0.95x through 1.05x. [Benchmarking](../docs/benchmarking.md) gives the method, the comparison
rules, and the commands. Earlier campaigns remain in the
[history of this file](https://github.com/loadingalias/rscrypto/blob/989c1e9f6444dddebac33273c8d0541930003b29/benchmark_results/OVERVIEW.md).

## v0.14 release source

Bench 47548118733 measured every default target on seven lanes, and Bench 47548120975 measured them on
RISC-V. Both runs measured `f2e6c205`. This record has no Apple M1 Pro lane yet.

| Bench run | Revision | Scope | Points |
| --- | --- | --- | ---: |
| [47548118733](https://github.com/loadingalias/rscrypto/actions/runs/47548118733) | `f2e6c205` | Every default target on the x86-64, Graviton5, POWER10, and IBM Z lanes | 15601 |
| [47548120975](https://github.com/loadingalias/rscrypto/actions/runs/47548120975) | `f2e6c205` | Every default target on RISC-V | 2210 |

Only `40acd5b2` changes code after `f2e6c205`. It applies the POWER ML-DSA NTT blinding to `portable-only`
builds too. The POWER10 lane selects the vector backend, which already applied the blinding, so it runs the same
operations.

Toolchain `nightly-2026-10-24` and the default target CPU. Both runs set 10 samples, 50 ms warm-up, and
200 ms measurement in the Bench form, half of each `.config/criterion.json` default. Each row checks its
output before timing. Each point comes from one run on a cloud or partner host with no load or thermal
checks, so a difference of a few percent is not confirmed.

The Intel lanes ran on a Xeon 6975P-C (AWS c8i.2xlarge), and the AMD lanes on an EPYC 9R45 (AWS c8a.2xlarge).
Graviton5 ran on AWS c9g.2xlarge. POWER10 ran on an IBM 9105-22A, and IBM Z on machine type 8562.
RISC-V ran on the four-hart RISE runner.

The headline holds each primitive's primary operations. The other points cover streaming, batch,
construction, parsing, and the TLS and QUIC provider.

| Lane | Points | Faster | Tie | Slower | Headline | Faster | Tie | Slower | Headline median | Headline geomean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Intel Linux | 2244 | 1300 | 594 | 350 | 1032 | 670 | 262 | 100 | 1.10x | 1.37x |
| AMD Linux | 2244 | 1307 | 636 | 301 | 1032 | 678 | 288 | 66 | 1.12x | 1.38x |
| Intel Windows | 2244 | 1443 | 414 | 387 | 1032 | 730 | 201 | 101 | 1.19x | 1.46x |
| AMD Windows | 2244 | 1495 | 404 | 345 | 1032 | 765 | 166 | 101 | 1.15x | 1.47x |
| Graviton5 | 2210 | 1230 | 667 | 313 | 1032 | 626 | 312 | 94 | 1.10x | 1.35x |
| POWER10 | 2210 | 1247 | 610 | 353 | 1032 | 522 | 397 | 113 | 1.05x | 1.46x |
| IBM Z | 2205 | 1668 | 268 | 269 | 1029 | 791 | 168 | 70 | 2.11x | 2.89x |
| RISC-V | 2210 | 1112 | 585 | 513 | 1032 | 595 | 284 | 153 | 1.08x | 1.15x |

Over the eight lanes, `rscrypto` is faster at 5,377 of the 8,253 headline points (65.2%).
It ties at 2,078 (25.2%) and is slower at 798 (9.7%).

Headline geomean by family. The points column gives the headline points on each lane.

| Family | Points | Intel Linux | AMD Linux | Intel Windows | AMD Windows | Graviton5 | POWER10 | IBM Z | RISC-V |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CRC | 77 | 7.44x | 5.94x | 7.19x | 5.86x | 5.62x | 12.92x | 12.30x | 1.60x |
| Adler-32 | 15 | 1.03x | 0.97x | 1.06x | 0.98x | 0.99x | 2.48x | 2.61x | 0.89x |
| XXH3 | 34 | 0.94x | 0.95x | 0.93x | 0.94x | 0.96x | 1.19x | 1.39x | 0.75x |
| XXH32 | 13 | 0.95x | 1.05x | 0.92x | 1.01x | 0.99x | 1.26x | 0.96x | 0.86x |
| XXH64 | 12 | 1.00x | 0.99x | 0.99x | 0.99x | 0.92x | 0.99x | 0.96x | 1.01x |
| RapidHash | 11 | 0.98x | 1.04x | 1.21x | 1.06x | 1.08x | 1.21x | 1.07x | 0.82x |
| SipHash | 45 | 1.05x | 1.12x | 1.04x | 1.09x | 1.08x | 1.16x | 0.95x | 1.10x |
| SHA-2 | 65 | 1.04x | 1.07x | 1.07x | 1.02x | 1.06x | 1.00x | 4.63x | 1.04x |
| SHA-3 | 52 | 1.10x | 1.07x | 1.15x | 1.14x | 1.10x | 1.57x | 6.56x | 1.37x |
| SHAKE | 26 | 1.06x | 1.05x | 1.13x | 1.11x | 1.08x | 0.99x | 3.48x | 1.13x |
| cSHAKE | 22 | 1.17x | 1.18x | 1.21x | 1.19x | 1.22x | 1.03x | 4.08x | 1.19x |
| BLAKE2 | 104 | 1.15x | 1.11x | 1.15x | 1.13x | 1.22x | 0.99x | 1.04x | 1.07x |
| BLAKE3 | 26 | 0.95x | 0.96x | 0.92x | 1.01x | 1.20x | 1.48x | 1.35x | 0.95x |
| Ascon | 22 | 1.06x | 1.02x | 1.06x | 1.06x | 1.04x | 1.01x | 1.01x | 1.02x |
| HMAC-SHA-2 | 33 | 1.02x | 1.08x | 0.97x | 1.07x | 1.03x | 0.97x | 5.01x | 1.03x |
| HMAC-SHA-3 | 44 | 1.05x | 1.02x | 1.23x | 1.21x | 1.06x | 1.34x | 8.93x | 1.17x |
| KMAC | 22 | 1.19x | 1.19x | 1.22x | 1.20x | 1.24x | 1.05x | 3.93x | 1.21x |
| Poly1305 | 7 | 1.75x | 1.77x | 1.88x | 1.80x | 1.22x | 1.47x | 2.04x | 1.51x |
| HKDF | 16 | 1.13x | 1.15x | 1.06x | 1.17x | 1.12x | 1.00x | 2.63x | 1.12x |
| PBKDF2 | 14 | 1.19x | 1.17x | 1.14x | 1.23x | 1.07x | 1.04x | 2.52x | 1.15x |
| Argon2 | 10 | 1.38x | 1.43x | 1.34x | 1.39x | 1.09x | 0.75x | 0.79x | 1.12x |
| scrypt | 5 | 0.97x | 0.99x | 0.93x | 1.00x | 1.14x | 1.16x | 1.42x | 1.55x |
| AEAD | 186 | 1.38x | 1.51x | 1.58x | 1.64x | 1.32x | 1.36x | 5.23x | 1.13x |
| X25519 | 2 | 1.02x | 1.02x | 1.43x | 1.69x | 1.01x | 0.86x | 1.02x | 1.17x |
| ECDH | 6 | 1.30x | 1.30x | 2.62x | 2.79x | 1.16x | 1.41x | 5.54x | 0.73x |
| ML-KEM | 15 | 1.64x | 1.67x | 1.94x | 1.69x | 1.41x | 0.89x | 1.56x | 1.12x |
| X-Wing | 5 | 2.28x | 2.48x | 2.33x | 2.52x | 2.53x | 1.43x | 1.62x | 1.87x |
| HPKE | 14 | 2.04x | 2.17x | 2.96x | 3.48x | 1.97x | 2.20x | 2.59x | 2.09x |
| Ed25519 | 12 | 1.30x | 1.28x | 1.48x | 1.62x | 0.99x | 1.00x | 1.22x | 1.06x |
| ECDSA | 24 | 1.32x | 1.29x | 2.15x | 2.18x | 1.54x | 2.06x | 0.71x | 1.52x |
| RSA | 28 | 1.12x | 1.27x | 1.24x | 1.39x | 1.02x | 0.99x | 1.97x | 0.93x |
| ML-DSA | 12–15 | 1.15x | 1.15x | 1.52x | 1.42x | 1.24x | 1.38x | 1.42x | 0.83x |
| Composite ML-DSA | 7 | 4.03x | 4.95x | 4.27x | 5.10x | 5.95x | 4.42x | 3.03x | 3.02x |
| SLH-DSA | 36 | 1.68x | 1.71x | 1.64x | 1.64x | 1.66x | 1.46x | 1.82x | 1.64x |
| ChaCha20Rng | 7 | 1.42x | 1.49x | 1.26x | 1.34x | 1.19x | 1.28x | 1.83x | 0.66x |

### Changes since v0.13

These comparisons use the same groups as the v0.13 record.

- IBM Z ECDH went from 0.13x to 5.54x. P-256 and P-384 scalar multiplication now uses the PCC instruction.
  [IBM Z ECDH operations](#ibm-z-ecdh-operations).
- Ed25519 on x86-64 went from 0.88x–1.16x to 1.28x–1.62x. `rscrypto` takes 23% to 34% less time there,
  by the geomean of each lane.
- X25519 went from 0.58x to 0.86x on POWER10, from 0.86x to 1.17x on RISC-V, and from 0.87x to 1.02x on IBM Z.
  Each change comes from the faster portable field arithmetic.
- On Graviton5, BLAKE3 went from 1.02x to 1.20x with the SVE2 kernel, and Poly1305 from 0.92x to 1.22x.
- Adler-32 fell from 1.41x–1.64x to 0.97x–1.06x on x86-64, and from 1.52x to 0.99x on Graviton5.
  libdeflate (`libdeflater`) joined the comparison in `5874e26d` and is faster than the earlier peers.
  `rscrypto` itself takes 7% to 9% less time on x86-64. On both AMD lanes, libdeflate leads from 1 KiB
  through 256 KiB (0.78x–0.89x).
- ML-KEM on POWER10 fell from 1.11x to 0.89x. Each of its 15 headline points takes 18% to 30% more time in
  `rscrypto`, and the peers did not change. On RISC-V, ML-KEM fell from 1.20x to 1.12x, with 4% to 10% more time.
  The cause is not known yet.
- On POWER10, short CRC calls take up to 12 ns more than at v0.13.
  CRC-16/IBM of an empty input takes 13.8 ns, up from 2.1 ns.

### Headline losses

Each count gives the headline points below 0.95x. The
[scorecard](https://github.com/loadingalias/rscrypto/actions/runs/47548118733/artifacts/15948133807) and the
[RISC-V scorecard](https://github.com/loadingalias/rscrypto/actions/runs/47548120975/artifacts/15952961943)
give each point with its ratio.

| Family | Slower points | Intel Linux | AMD Linux | Intel Windows | AMD Windows | Graviton5 | POWER10 | IBM Z | RISC-V |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XXH3 | 100 | 16 | 13 | 11 | 13 | 11 | 1 | 7 | 28 |
| AEAD | 84 | 6 | 8 | 7 | 11 | 12 | 22 | 0 | 18 |
| BLAKE3 | 75 | 11 | 8 | 14 | 12 | 3 | 9 | 9 | 9 |
| SHA-2 | 58 | 15 | 0 | 10 | 20 | 11 | 2 | 0 | 0 |
| Adler-32 | 55 | 7 | 9 | 7 | 12 | 8 | 3 | 3 | 6 |
| CRC | 52 | 7 | 8 | 7 | 9 | 6 | 1 | 1 | 13 |
| SipHash | 46 | 6 | 0 | 7 | 8 | 0 | 0 | 18 | 7 |
| RSA | 45 | 3 | 3 | 3 | 2 | 9 | 8 | 0 | 17 |
| ML-DSA | 43 | 6 | 6 | 3 | 3 | 8 | 3 | 4 | 10 |
| ECDSA | 40 | 4 | 4 | 4 | 4 | 0 | 8 | 8 | 8 |
| HMAC-SHA-2 | 33 | 8 | 0 | 14 | 0 | 5 | 6 | 0 | 0 |
| Argon2 | 25 | 0 | 1 | 0 | 1 | 2 | 10 | 10 | 1 |
| XXH32 | 22 | 2 | 1 | 4 | 2 | 3 | 1 | 3 | 6 |
| Ed25519 | 18 | 0 | 0 | 0 | 0 | 4 | 7 | 3 | 4 |
| ChaCha20Rng | 17 | 2 | 1 | 2 | 2 | 1 | 2 | 0 | 7 |
| RapidHash | 16 | 2 | 3 | 2 | 2 | 1 | 1 | 1 | 4 |
| ML-KEM | 16 | 3 | 0 | 0 | 0 | 3 | 6 | 0 | 4 |
| XXH64 | 12 | 1 | 1 | 1 | 0 | 4 | 1 | 3 | 1 |
| SLH-DSA | 11 | 0 | 0 | 0 | 0 | 0 | 7 | 0 | 4 |
| SHAKE | 7 | 0 | 0 | 0 | 0 | 0 | 7 | 0 | 0 |
| ECDH | 6 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 4 |
| scrypt | 5 | 1 | 0 | 4 | 0 | 0 | 0 | 0 | 0 |
| Poly1305 | 4 | 0 | 0 | 0 | 0 | 3 | 1 | 0 | 0 |
| HKDF | 2 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 |
| PBKDF2 | 2 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 |
| X25519 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| BLAKE2 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| Ascon | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| Total | 798 | 100 | 66 | 101 | 101 | 94 | 113 | 70 | 153 |

### Other comparisons

Geomean by family of the points outside the headline. The points column gives the points on each lane.

| Family | Points | Intel Linux | AMD Linux | Intel Windows | AMD Windows | Graviton5 | POWER10 | IBM Z | RISC-V |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CRC | 32 | 61.28x | 29.53x | 66.47x | 29.73x | 39.98x | 65.13x | 79.09x | 8.53x |
| Adler-32 | 5 | 1.29x | 1.46x | 1.30x | 1.45x | 2.21x | 2.19x | 1.59x | 1.10x |
| XXH3 | 12 | 0.96x | 0.89x | 0.84x | 0.67x | 0.90x | 1.20x | 1.36x | 1.09x |
| XXH3 x86-64 baseline build | 34 | 1.09x | 1.31x | 1.08x | 1.32x | 0.96x | 1.19x | 1.39x | 0.75x |
| XXH3 x86-64-v4 build | 34 | 0.90x | 0.97x | 0.91x | 0.98x | — | — | — | — |
| XXH32 | 13 | 0.98x | 1.00x | 0.97x | 1.02x | 0.96x | 0.83x | 0.88x | 0.90x |
| XXH64 | 12 | 1.33x | 1.06x | 1.00x | 1.06x | 1.05x | 0.99x | 0.89x | 0.97x |
| RapidHash | 43 | 0.95x | 0.88x | 0.93x | 0.88x | 0.91x | 0.87x | 0.96x | 0.97x |
| SipHash | 1 | 1.05x | 1.01x | 1.12x | 1.01x | 1.05x | 1.19x | 1.00x | 1.08x |
| SHA-2 | 10 | 1.01x | 1.02x | 1.07x | 1.00x | 1.05x | 0.99x | 5.08x | 1.06x |
| SHA-3 | 8 | 1.08x | 1.04x | 1.16x | 1.14x | 1.05x | 1.53x | 7.04x | 1.42x |
| SHAKE | 6 | 1.02x | 1.01x | 1.12x | 1.14x | 1.00x | 0.93x | 1.16x | 1.18x |
| BLAKE2 | 32 | 1.13x | 1.23x | 1.11x | 1.28x | 1.32x | 0.95x | 1.02x | 1.01x |
| BLAKE3 | 237 | 1.01x | 1.07x | 1.02x | 1.10x | 1.03x | 1.58x | 1.37x | 0.94x |
| BLAKE3 multi-thread | 54 | 0.96x | 0.94x | 0.92x | 1.02x | 1.28x | 1.53x | 1.23x | 0.78x |
| WebSocket SHA-1 | 1 | 1.34x | 1.09x | 1.20x | 1.09x | 1.22x | 0.38x | 0.67x | 0.61x |
| HMAC-SHA-2 | 14 | 1.02x | 1.04x | 0.96x | 1.03x | 1.03x | 0.92x | 3.54x | 1.00x |
| HKDF | 4 | 1.08x | 1.08x | 1.06x | 1.17x | 1.10x | 0.97x | 2.27x | 1.08x |
| PBKDF2 | 2 | 1.27x | 1.27x | 1.27x | 1.36x | 1.07x | 1.28x | 3.38x | 1.37x |
| Argon2 | 2 | 1.23x | 1.25x | 1.29x | 1.26x | 0.88x | 0.64x | 0.77x | 1.06x |
| scrypt | 1 | 0.96x | 0.99x | 0.94x | 1.01x | 1.15x | 1.16x | 1.39x | 1.90x |
| AEAD | 21–23 | 1.05x | 1.11x | 1.11x | 1.16x | 1.26x | 1.46x | 5.95x | 1.12x |
| QUIC header protection | 6 | 0.64x | 0.61x | 0.68x | 0.57x | 0.97x | 0.59x | 5.77x | 0.84x |
| ECDH | 6 | 1.59x | 1.71x | 1.87x | 1.85x | 1.92x | 1.29x | 0.65x | 0.94x |
| ML-KEM | 3 | 1.63x | 1.47x | 1.65x | 1.44x | 1.62x | 1.06x | 1.47x | 1.26x |
| ML-KEM equal key depth | 6 | 1.45x | 1.30x | 1.49x | 1.27x | 1.43x | 1.04x | 1.37x | 1.20x |
| HPKE | 2 | 1.59x | 1.89x | 1.70x | 1.72x | 1.17x | 1.21x | 7.13x | 0.98x |
| Ed25519 | 2 | 1.90x | 2.49x | 1.95x | 2.27x | 1.23x | 1.34x | 1.28x | 1.55x |
| ECDSA | 38 | 1.64x | 1.60x | 2.63x | 2.72x | 1.99x | 3.32x | 2.57x | 2.46x |
| RSA | 19 | 1.65x | 2.00x | 1.91x | 2.19x | 1.54x | 1.74x | 3.91x | 1.44x |
| ML-DSA | 54 | 4.90x | 5.93x | 4.67x | 5.89x | 6.79x | 4.75x | 4.69x | 2.54x |
| ML-DSA equal key depth | 12 | 2.62x | 2.85x | 2.53x | 2.83x | 4.14x | 2.68x | 2.68x | 1.48x |
| SLH-DSA | 24 | 2.00x | 2.09x | 2.05x | 2.11x | 3.22x | 1.90x | 2.03x | 2.08x |
| TLS | 439 | 1.10x | 1.12x | 1.77x | 1.92x | 1.07x | 1.27x | 2.68x | 1.10x |
| QUIC | 21 | 1.17x | 1.21x | 1.04x | 1.17x | 1.15x | 1.21x | 4.42x | 1.34x |

The QUIC header-protection rows build a context from key bytes, or compute one mask with a built context.
Building a ChaCha20 context takes 5.2 ns on Intel Linux, against 1.3 ns for ring.

### TLS and QUIC

CI compares the `rscrypto-rustls` provider with the rustls AWS-LC (`aws-lc-rs`) and ring providers.
OpenSSL does not take part. Each handshake row completes both endpoints with P-256 credentials and
AES-128-GCM. Each ratio divides the faster provider's median by the `rscrypto` median.

| Workload | Intel Linux | AMD Linux | Intel Windows | AMD Windows | Graviton5 | POWER10 | IBM Z | RISC-V |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TLS 1.3 full handshake, X25519MLKEM768 | 1.09x | 1.06x | 2.22x | 2.29x | 1.16x | 1.82x | 0.54x | 1.29x |
| TLS 1.3 resumed handshake, X25519MLKEM768 | 1.02x | 1.10x | 4.08x | 4.01x | 1.04x | 1.21x | 1.78x | 1.32x |
| TLS 1.3 full handshake, X25519 | 1.11x | 1.05x | 1.19x | 1.21x | 1.21x | 2.09x | 0.52x | 1.29x |
| TLS 1.3 record seal, 64 B | 1.84x | 2.12x | 1.57x | 1.82x | 1.39x | 0.82x | 9.92x | 2.14x |
| TLS 1.3 record open, 64 B | 1.62x | 1.99x | 1.52x | 1.82x | 1.49x | 1.00x | 8.43x | 2.07x |
| TLS 1.3 record seal, 16 KiB | 1.07x | 1.24x | 1.56x | 2.27x | 1.03x | 0.41x | 10.60x | 1.20x |
| TLS 1.3 record open, 16 KiB | 1.01x | 1.12x | 1.35x | 2.02x | 0.99x | 1.28x | 11.01x | 1.14x |
| QUIC full handshake, X25519 | 1.04x | 0.97x | 1.20x | 1.23x | 1.11x | 1.89x | 0.57x | 1.28x |
| QUIC packet seal, 1,200 B | 1.14x | 1.43x | 1.15x | 1.42x | 1.00x | 0.90x | 10.20x | 1.19x |
| QUIC packet open, 1,200 B | 1.25x | 1.43x | 1.17x | 1.52x | 1.05x | 0.99x | 10.28x | 1.18x |
| QUIC header protection, AES-128 | 1.16x | 1.10x | 0.64x | 0.61x | 1.65x | 1.48x | 12.85x | 2.68x |

On IBM Z, a full TLS 1.3 handshake with X25519 takes 9.39 ms, against 4.87 ms for AWS-LC.
The IBM Z ECDSA headline is 0.71x.

### QUIC-LB

QUIC-LB has no external implementation in Rust, so it has no ratio. Median time per operation, with
the cipher built once:

| Lane | encrypt, 16 octets | decrypt, 16 octets | encrypt, 12 octets | decrypt, 12 octets | encrypt, 19 octets | decrypt, 19 octets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intel Linux | 7.2 ns | 9.1 ns | 65.2 ns | 57.1 ns | 65.2 ns | 57.3 ns |
| AMD Linux | 3.9 ns | 6.5 ns | 65.1 ns | 55.5 ns | 65.1 ns | 55.2 ns |
| Intel Windows | 6.4 ns | 8.8 ns | 63.8 ns | 55.7 ns | 63.8 ns | 55.9 ns |
| AMD Windows | 4.7 ns | 6.3 ns | 65.3 ns | 55.4 ns | 65.3 ns | 55.1 ns |
| Graviton5 | 13.8 ns | 16.1 ns | 55.2 ns | 49.2 ns | 55.2 ns | 49.4 ns |
| POWER10 | 27.0 ns | 35.0 ns | 243.9 ns | 220.8 ns | 243.8 ns | 221.1 ns |
| IBM Z | 41.1 ns | 52.3 ns | 377.7 ns | 326.3 ns | 371.5 ns | 330.4 ns |
| RISC-V | 1.34 µs | 2.07 µs | 6.01 µs | 4.34 µs | 5.12 µs | 3.99 µs |

### Post-quantum operations

Each cell gives the median in µs for rscrypto and the fastest peer on that host.
The signature rows use 32-byte messages. ML-KEM encapsulation uses caller-supplied randomness.

| Parameter set and operation | Intel Linux | Graviton5 Linux | RISC-V Linux |
| --- | ---: | ---: | ---: |
| ML-KEM-768 encapsulate, reuse key | 5.06 / 16.7 (libcrux) | 6.14 / 18.4 (libcrux) | 173 / 287 (fips203) |
| ML-KEM-768 encapsulate, import key | 12.3 / 17.7 (libcrux) | 12.0 / 19.0 (libcrux) | 250 / 292 (fips203) |
| ML-KEM-768 decapsulate, reuse key | 8.84 / 13.9 (AWS-LC) | 9.75 / 10.5 (AWS-LC) | 259 / 254 (AWS-LC) |
| ML-KEM-768 decapsulate, import key | 15.9 / 14.1 (AWS-LC) | 15.4 / 10.8 (AWS-LC) | 339 / 260 (AWS-LC) |
| ML-DSA-65 randomized sign, reuse key | 112 / 133 (AWS-LC) | 96.9 / 89.9 (AWS-LC) | 3,219 / 2,147 (AWS-LC) |
| ML-DSA-65 verify, reuse key | 13.4 / 39.7 (AWS-LC) | 12.1 / 28.5 (AWS-LC) | 357 / 569 (AWS-LC) |
| ML-DSA-65 verify, import key | 44.5 / 39.9 (AWS-LC) | 37.5 / 28.8 (AWS-LC) | 794 / 563 (AWS-LC) |
| SLH-DSA-SHA2-128s verify | 135 / 186 (RustCrypto) | 120 / 178 (RustCrypto) | 2,913 / 3,049 (RustCrypto) |

Reuse rows start with each library's reusable key. Import rows include decoding and applicable validation.
See the [ML-KEM](../docs/benchmarking.md#ml-kem-and-argon2-comparison-contracts) and [ML-DSA comparison contracts](../docs/benchmarking.md#ml-dsa-comparison-contracts).
The scorecards carry the other parameter sets, operations, and lanes.

### IBM Z ECDH operations

The six headline points cover private-scalar import and agreement with a parsed or encoded peer on each curve.
The public-key row measures derivation from an existing private scalar. It has a separate score.

| Curve and operation | v0.13 rscrypto | rscrypto | Fastest peer | Peer / rscrypto |
| --- | ---: | ---: | ---: | ---: |
| P-256 private-scalar import | 31.3 ns | 25.7 ns | RustCrypto, 56.7 ns | 2.20x |
| P-256 public-key derivation | 1.966 ms | 43.8 µs | crrl, 71.5 µs | 1.63x |
| P-256 agreement, parsed peer | 10.757 ms | 37.9 µs | crrl, 171 µs | 4.52x |
| P-256 agreement, encoded peer | 10.761 ms | 50.9 µs | crrl, 171 µs | 3.35x |
| P-384 private-scalar import | 29.7 ns | 29.3 ns | RustCrypto, 59.2 ns | 2.02x |
| P-384 public-key derivation | 9.856 ms | 87.2 µs | RustCrypto, 432 µs | 4.95x |
| P-384 agreement, parsed peer | 25.507 ms | 72.6 µs | RustCrypto, 1.814 ms | 24.99x |
| P-384 agreement, encoded peer | 25.417 ms | 102 µs | RustCrypto, 1.752 ms | 17.19x |

## Not in this record

- The Apple M1 Pro lane.
- OpenSSL peers. Both runs ran the provider targets with `openssl=false`, and `openssl_primitives` needs OpenSSL 4.0.3.
  The last OpenSSL measurements are in the
  [November 24, 2026 record](https://github.com/loadingalias/rscrypto/blob/989c1e9f6444dddebac33273c8d0541930003b29/benchmark_results/OVERVIEW.md#november-24-2026-performance-measurements).
- The targets outside `all`: `blake3_file`, `mldsa_portable`, `slhdsa_portable`, `storage_record`, and `structural`.
