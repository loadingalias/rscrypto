# Benchmark overview

## v0.15 release measurements

[Bench 49602534486](https://github.com/loadingalias/rscrypto/actions/runs/49602534486) measured
[`b03a2f1b`](https://github.com/loadingalias/rscrypto/commit/b03a2f1bea7a6708efe7cf2f34ae3c3512c89d6c) on December 15, 2026.
The run covered 11,186 comparisons on five platforms, including 2,300 TLS and QUIC provider comparisons.
Across all workloads, 1,165 medians missed the [3% target](../docs/specs/promises.md#the-promises).
In 1,113 cases, the full ratio interval fell below 0.97.
The [operation tables](#ratios-by-operation) give each of the 1,165 ratios.

### Measurement sources

All 25 measurement jobs ran the default targets with `nightly-2026-10-24`.
Each case used 20 samples, 100 ms of warm-up and 400 ms of measurement.
The [scorecard](https://github.com/loadingalias/rscrypto/actions/runs/49602534486/artifacts/16916130457)
compares each rscrypto median with the fastest external median for the [same operation](../docs/benchmarking.md#comparison-rules).
GitHub retains the scorecard for 30 days.

The ratio is the external time divided by the rscrypto time.
At 0.80, rscrypto takes 25% longer. Above 1.00, rscrypto takes less time.
One run on each host gives point estimates. The run did not control host load or temperature.
The survey excludes Apple Silicon, POWER, IBM Z, RISC-V, OpenSSL and targets outside the default set.

### Primary operations

The [benchmark catalog](https://github.com/loadingalias/rscrypto/blob/b03a2f1bea7a6708efe7cf2f34ae3c3512c89d6c/.config/benchmark-matrix.json) selects primary operations for the headline.
The historical headline counts ratios above 1.05 as faster and ratios below 0.95 as slower.
The remaining ratios count as ties. The last column gives the geometric mean of the ratios.

| Platform | Points | Faster | Tie | Slower | Geometric mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intel Linux | 1,032 | 703 | 242 | 87 | 1.36 |
| AMD Linux | 1,032 | 702 | 273 | 57 | 1.40 |
| Intel Windows | 1,032 | 749 | 205 | 78 | 1.48 |
| AMD Windows | 1,032 | 771 | 198 | 63 | 1.49 |
| Graviton5 Linux | 1,032 | 660 | 306 | 66 | 1.37 |
| Total | 5,160 | 3,585 | 1,224 | 351 | 1.42 |

### All operations

The 3% target applies a stricter comparison than the headline.
The tables include streaming, batch, key setup, parsing and provider operations.
The [scorer](../docs/benchmarking.md#scorecard) derives the ratio interval from both medians' confidence intervals.
A loss requires an upper bound below 0.97.
The median-only column counts other cases where rscrypto took more than 1.03 times the external median.

| Platform | Comparisons | Losses | Median only | Lowest ratio |
| --- | ---: | ---: | ---: | ---: |
| Intel Linux | 2,244 | 226 | 9 | 0.143 |
| AMD Linux | 2,244 | 236 | 9 | 0.132 |
| Intel Windows | 2,244 | 258 | 9 | 0.415 |
| AMD Windows | 2,244 | 176 | 11 | 0.151 |
| Graviton5 Linux | 2,210 | 217 | 14 | 0.176 |
| Total | 11,186 | 1,113 | 52 | 0.132 |

### Changes during development

[Bench 49065617735](https://github.com/loadingalias/rscrypto/actions/runs/49065617735) measured `70959e4c` earlier in the v0.15 cycle.
Both surveys covered the same inputs and peers on these five platforms.
The loss count fell from 1,996 to 1,113. The last column gives the lowest ratio in the new survey.

| Selected workload | Comparisons | Earlier losses | Current losses | Lowest ratio |
| --- | ---: | ---: | ---: | ---: |
| BLAKE3, single-thread | 1,315 | 724 | 55 | 0.881 |
| BLAKE3, multi-thread | 270 | 101 | 20 | 0.740 |
| AEGIS-256 | 120 | 56 | 22 | 0.857 |
| AES-GCM | 250 | 29 | 17 | 0.358 |
| SHA-256 and HMAC-SHA-256 | 160 | 27 | 7 | 0.508 |
| ML-DSA | 405 | 16 | 15 | 0.642 |
| TLS and QUIC | 2,300 | 283 | 230 | 0.621 |

- BLAKE3 losses fell from 825 to 75. The 8 MiB single-thread reader still trailed on Intel Windows at 0.881.
- On AMD Linux, AES-128-GCM key setup with one 64-byte seal fell from 353 ns to 130 ns. RustCrypto took 115 ns.
- On Graviton5, SHA-256 on 1 MiB fell from 580 µs to 509 µs. `ring` took 499 µs.
- Intel Linux CRC-24/OPENPGP on one byte rose from 1.16 ns to 14.47 ns.
  AMD Linux RapidHash with a random state on eight bytes rose from 1.71 ns to 6.77 ns.
  Neither implementation changed between surveys. The measurements do not identify a cause.

### TLS and QUIC provider

The survey compared providers in the same rustls build. TLS 1.2 requires explicit configuration.
This summary excludes standalone QUIC header protection primitives. The operation tables include them.
TLS 1.2 handshake losses fell from 218 to 149. TLS 1.3 handshake losses rose from 39 to 55.
AMD Linux accounted for 26 of those 55 losses, up from 10. Graviton5 accounted for 29 in both runs.
On AMD Linux, one stateful TLS 1.3 resumption took 115 µs, up from 93 µs.
It used a P-256 credential, P-256 key exchange and ChaCha20-Poly1305. The `ring` provider took 94 µs in both runs.
These measurements do not isolate the cost of constructing `post_quantum_required_provider()`.

| Workload | Comparisons | Losses | Median only | Lowest ratio |
| --- | ---: | ---: | ---: | ---: |
| TLS 1.3 handshakes | 1,140 | 55 | 0 | 0.817 |
| TLS 1.2 handshakes | 450 | 149 | 3 | 0.880 |
| TLS traffic | 360 | 1 | 0 | 0.959 |
| TLS verification, record operations and TLS 1.2 PRF | 245 | 13 | 2 | 0.770 |
| QUIC handshakes and packets | 75 | 0 | 0 | 1.000 |
| QUIC header protection | 30 | 12 | 0 | 0.621 |
| Total | 2,300 | 230 | 5 | 0.621 |

### Ratios by operation

Each row names the catalog comparison, variant and input. The name omits empty fields.
The table includes each median where rscrypto took more than 1.03 times the fastest external time.
A dagger (†) marks a median outside that target with an upper ratio bound of at least 0.97.
A dash means the median met the target or the comparison does not apply on that platform.
The table rounds ratios to three decimals after classification.

<details>
<summary>TLS and QUIC (258 ratios)</summary>

| Comparison | Intel Linux | AMD Linux | Intel Windows | AMD Windows | Graviton5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `header-protection-construct/aes128` | 0.730 | 0.688 | 0.655 | 0.577 | — |
| `header-protection-construct/aes256` | 0.581 | 0.806 | 0.540 | 0.670 | 0.936 |
| `header-protection-construct/chacha20` | — | 0.671 | 0.714 | 0.612 | 0.697 |
| `header-protection-mask/aes128` | 0.723 | 0.683 | 0.817 | 0.616 | — |
| `header-protection-mask/aes256` | 0.862 | 0.694 | 0.805 | 0.649 | 0.412 |
| `header-protection-mask/chacha20` | — | — | 0.916 | — | — |
| `quic-headers/header-protect/AES128-GCM-SHA256/short-pn4` | — | — | 0.638 | 0.621 | — |
| `quic-headers/header-protect/AES256-GCM-SHA384/short-pn4` | — | — | 0.672 | 0.707 | — |
| `quic-headers/header-protect/CHACHA20-POLY1305-SHA256/short-pn4` | 0.937 | — | 0.911 | — | — |
| `quic-headers/header-unprotect/AES128-GCM-SHA256/short-pn4` | — | — | 0.659 | 0.649 | — |
| `quic-headers/header-unprotect/AES256-GCM-SHA384/short-pn4` | — | — | 0.681 | 0.733 | — |
| `quic-headers/header-unprotect/CHACHA20-POLY1305-SHA256/short-pn4` | 0.939 | — | 0.914 | — | — |
| `tls-handshakes/handshake/ed25519/secp256r1/AES128-GCM-SHA256/resumed` | — | 0.828 | — | — | — |
| `tls-handshakes/handshake/ed25519/secp256r1/AES256-GCM-SHA384/resumed` | — | 0.868 | — | — | — |
| `tls-handshakes/handshake/ed25519/secp256r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.821 | — | — | — |
| `tls-handshakes/handshake/mldsa44/secp256r1/AES128-GCM-SHA256/resumed` | — | 0.941 | — | — | — |
| `tls-handshakes/handshake/mldsa44/secp256r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.946 | — | — | — |
| `tls-handshakes/handshake/mldsa65/secp256r1/AES128-GCM-SHA256/resumed` | — | 0.947 | — | — | — |
| `tls-handshakes/handshake/mldsa65/secp256r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.961 | — | — | — |
| `tls-handshakes/handshake/mldsa87/secp256r1/AES128-GCM-SHA256/resumed` | — | 0.968 | — | — | — |
| `tls-handshakes/handshake/p256/secp256r1/AES128-GCM-SHA256/full` | — | 0.956 | — | — | — |
| `tls-handshakes/handshake/p256/secp256r1/AES128-GCM-SHA256/resumed` | — | 0.828 | — | — | — |
| `tls-handshakes/handshake/p256/secp256r1/AES256-GCM-SHA384/full` | — | 0.961 | — | — | — |
| `tls-handshakes/handshake/p256/secp256r1/AES256-GCM-SHA384/resumed` | — | 0.877 | — | — | — |
| `tls-handshakes/handshake/p256/secp256r1/CHACHA20-POLY1305-SHA256/full` | — | 0.950 | — | — | — |
| `tls-handshakes/handshake/p256/secp256r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.831 | — | — | — |
| `tls-handshakes/handshake/p256/secp256r1MLKEM768/AES128-GCM-SHA256/resumed` | — | 0.963 | — | — | — |
| `tls-handshakes/handshake/p256/secp256r1MLKEM768/CHACHA20-POLY1305-SHA256/resumed` | — | 0.965 | — | — | — |
| `tls-handshakes/handshake/p384/secp256r1/AES128-GCM-SHA256/resumed` | — | 0.821 | — | — | — |
| `tls-handshakes/handshake/p384/secp256r1/AES256-GCM-SHA384/resumed` | — | 0.868 | — | — | — |
| `tls-handshakes/handshake/p384/secp256r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.827 | — | — | — |
| `tls-handshakes/handshake/rsa3072/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.944 |
| `tls-handshakes/handshake/rsa3072/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.943 |
| `tls-handshakes/handshake/rsa3072/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.942 |
| `tls-handshakes/handshake/rsa3072/X25519MLKEM768/AES128-GCM-SHA256/full` | — | — | — | — | 0.941 |
| `tls-handshakes/handshake/rsa3072/X25519MLKEM768/AES256-GCM-SHA384/full` | — | — | — | — | 0.943 |
| `tls-handshakes/handshake/rsa3072/X25519MLKEM768/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.938 |
| `tls-handshakes/handshake/rsa3072/secp256r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.942 |
| `tls-handshakes/handshake/rsa3072/secp256r1/AES128-GCM-SHA256/resumed` | — | 0.827 | — | — | — |
| `tls-handshakes/handshake/rsa3072/secp256r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.945 |
| `tls-handshakes/handshake/rsa3072/secp256r1/AES256-GCM-SHA384/resumed` | — | 0.877 | — | — | — |
| `tls-handshakes/handshake/rsa3072/secp256r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.941 |
| `tls-handshakes/handshake/rsa3072/secp256r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.838 | — | — | — |
| `tls-handshakes/handshake/rsa3072/secp384r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.949 |
| `tls-handshakes/handshake/rsa3072/secp384r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.950 |
| `tls-handshakes/handshake/rsa3072/secp384r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.947 |
| `tls-handshakes/hrr/p256/secp256r1/AES128-GCM-SHA256/full` | — | 0.954 | — | — | — |
| `tls-handshakes/intermediate/rsa3072/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.946 |
| `tls-handshakes/rsa/rsa3072-sha384/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.941 |
| `tls-handshakes/rsa/rsa3072-sha384/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.943 |
| `tls-handshakes/rsa/rsa3072-sha384/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.941 |
| `tls-handshakes/rsa/rsa3072-sha512/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.941 |
| `tls-handshakes/rsa/rsa3072-sha512/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.944 |
| `tls-handshakes/rsa/rsa3072-sha512/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.941 |
| `tls-handshakes/rsa/rsa4096-sha384/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.934 |
| `tls-handshakes/rsa/rsa4096-sha384/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.936 |
| `tls-handshakes/rsa/rsa4096-sha384/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.934 |
| `tls-handshakes/rsa/rsa4096-sha512/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.934 |
| `tls-handshakes/rsa/rsa4096-sha512/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.935 |
| `tls-handshakes/rsa/rsa4096-sha512/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.935 |
| `tls-handshakes/rsa/rsa4096/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.934 |
| `tls-handshakes/rsa/rsa4096/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.935 |
| `tls-handshakes/rsa/rsa4096/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.935 |
| `tls-handshakes/server-auth/rsa3072/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.950 |
| `tls-handshakes/stateful/p256/secp256r1/AES128-GCM-SHA256/resumed` | — | 0.819 | — | — | — |
| `tls-handshakes/stateful/p256/secp256r1/AES256-GCM-SHA384/resumed` | — | 0.856 | — | — | — |
| `tls-handshakes/stateful/p256/secp256r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.817 | — | — | — |
| `tls-record-gather/record-gather/AES128-GCM-SHA256/16384B/64-chunks` | 0.969† | — | — | — | — |
| `tls-record-gather/record-gather/AES256-GCM-SHA384/16384B/64-chunks` | — | 0.969† | — | — | — |
| `tls-record/record-open/CHACHA20-POLY1305-SHA256/1024` | — | 0.964 | — | 0.951 | — |
| `tls-record/record-seal/CHACHA20-POLY1305-SHA256/256` | — | — | — | — | 0.964 |
| `tls-record/record-seal/CHACHA20-POLY1305-SHA256/64` | — | — | — | — | 0.956 |
| `tls-server-verifier/verify/github.com/debian` | — | 0.961 | — | — | — |
| `tls-server-verifier/verify/github.com/fedora` | — | 0.962 | — | — | — |
| `tls12-handshakes/handshake/ed25519/X25519/AES128-GCM-SHA256/resumed` | 0.951 | 0.933 | 0.938 | — | — |
| `tls12-handshakes/handshake/ed25519/X25519/AES256-GCM-SHA384/resumed` | 0.892 | 0.937 | 0.891 | — | — |
| `tls12-handshakes/handshake/ed25519/X25519/CHACHA20-POLY1305-SHA256/resumed` | — | 0.957 | 0.949 | — | — |
| `tls12-handshakes/handshake/ed25519/secp256r1/AES128-GCM-SHA256/resumed` | 0.949 | 0.937 | 0.931 | — | — |
| `tls12-handshakes/handshake/ed25519/secp256r1/AES256-GCM-SHA384/resumed` | 0.887 | 0.945 | 0.892 | — | 0.961 |
| `tls12-handshakes/handshake/ed25519/secp256r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.958 | 0.947 | — | — |
| `tls12-handshakes/handshake/ed25519/secp384r1/AES128-GCM-SHA256/resumed` | 0.932 | 0.917 | 0.934 | — | — |
| `tls12-handshakes/handshake/ed25519/secp384r1/AES256-GCM-SHA384/resumed` | 0.887 | 0.933 | 0.886 | — | — |
| `tls12-handshakes/handshake/ed25519/secp384r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.963 | 0.954 | — | — |
| `tls12-handshakes/handshake/p256/X25519/AES128-GCM-SHA256/resumed` | 0.964 | 0.922 | 0.937 | — | — |
| `tls12-handshakes/handshake/p256/X25519/AES256-GCM-SHA384/resumed` | 0.897 | 0.935 | 0.889 | — | 0.966 |
| `tls12-handshakes/handshake/p256/X25519/CHACHA20-POLY1305-SHA256/resumed` | — | 0.948 | 0.960 | — | — |
| `tls12-handshakes/handshake/p256/secp256r1/AES128-GCM-SHA256/full` | — | 0.930 | — | — | — |
| `tls12-handshakes/handshake/p256/secp256r1/AES128-GCM-SHA256/resumed` | 0.961 | 0.927 | 0.933 | — | — |
| `tls12-handshakes/handshake/p256/secp256r1/AES256-GCM-SHA384/full` | — | 0.943 | — | — | — |
| `tls12-handshakes/handshake/p256/secp256r1/AES256-GCM-SHA384/resumed` | 0.897 | 0.943 | 0.885 | — | — |
| `tls12-handshakes/handshake/p256/secp256r1/CHACHA20-POLY1305-SHA256/full` | — | 0.939 | — | — | — |
| `tls12-handshakes/handshake/p256/secp256r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.951 | 0.962 | — | — |
| `tls12-handshakes/handshake/p256/secp384r1/AES128-GCM-SHA256/resumed` | 0.962 | 0.928 | 0.930 | — | — |
| `tls12-handshakes/handshake/p256/secp384r1/AES256-GCM-SHA384/resumed` | 0.906 | 0.932 | 0.890 | — | — |
| `tls12-handshakes/handshake/p256/secp384r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.952 | 0.958 | — | — |
| `tls12-handshakes/handshake/p384/X25519/AES128-GCM-SHA256/resumed` | 0.943 | 0.933 | 0.933 | — | — |
| `tls12-handshakes/handshake/p384/X25519/AES256-GCM-SHA384/resumed` | 0.898 | 0.935 | 0.883 | — | 0.969† |
| `tls12-handshakes/handshake/p384/X25519/CHACHA20-POLY1305-SHA256/resumed` | — | 0.958 | 0.958 | — | — |
| `tls12-handshakes/handshake/p384/secp256r1/AES128-GCM-SHA256/resumed` | 0.947 | 0.919 | 0.935 | — | — |
| `tls12-handshakes/handshake/p384/secp256r1/AES256-GCM-SHA384/resumed` | 0.892 | 0.944 | 0.886 | — | 0.964 |
| `tls12-handshakes/handshake/p384/secp256r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.957 | 0.955 | — | — |
| `tls12-handshakes/handshake/p384/secp384r1/AES128-GCM-SHA256/resumed` | 0.955 | 0.940 | 0.933 | — | — |
| `tls12-handshakes/handshake/p384/secp384r1/AES256-GCM-SHA384/resumed` | 0.889 | 0.944 | 0.886 | — | — |
| `tls12-handshakes/handshake/p384/secp384r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.956 | 0.957 | — | — |
| `tls12-handshakes/handshake/rsa2048/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.946 |
| `tls12-handshakes/handshake/rsa2048/X25519/AES128-GCM-SHA256/resumed` | 0.944 | 0.937 | 0.933 | — | — |
| `tls12-handshakes/handshake/rsa2048/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.946 |
| `tls12-handshakes/handshake/rsa2048/X25519/AES256-GCM-SHA384/resumed` | 0.889 | 0.933 | 0.880 | — | 0.962 |
| `tls12-handshakes/handshake/rsa2048/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.945 |
| `tls12-handshakes/handshake/rsa2048/X25519/CHACHA20-POLY1305-SHA256/resumed` | 0.967 | 0.954 | 0.950 | — | — |
| `tls12-handshakes/handshake/rsa2048/secp256r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.948 |
| `tls12-handshakes/handshake/rsa2048/secp256r1/AES128-GCM-SHA256/resumed` | 0.950 | 0.923 | 0.944 | — | — |
| `tls12-handshakes/handshake/rsa2048/secp256r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.947 |
| `tls12-handshakes/handshake/rsa2048/secp256r1/AES256-GCM-SHA384/resumed` | 0.886 | 0.932 | 0.889 | — | 0.962 |
| `tls12-handshakes/handshake/rsa2048/secp256r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.947 |
| `tls12-handshakes/handshake/rsa2048/secp256r1/CHACHA20-POLY1305-SHA256/resumed` | 0.962 | 0.940 | 0.954 | — | — |
| `tls12-handshakes/handshake/rsa2048/secp384r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.962 |
| `tls12-handshakes/handshake/rsa2048/secp384r1/AES128-GCM-SHA256/resumed` | 0.942 | 0.932 | 0.932 | — | — |
| `tls12-handshakes/handshake/rsa2048/secp384r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.964 |
| `tls12-handshakes/handshake/rsa2048/secp384r1/AES256-GCM-SHA384/resumed` | 0.890 | 0.946 | 0.889 | — | 0.965 |
| `tls12-handshakes/handshake/rsa2048/secp384r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.963 |
| `tls12-handshakes/handshake/rsa2048/secp384r1/CHACHA20-POLY1305-SHA256/resumed` | 0.967 | 0.953 | 0.959 | — | — |
| `tls12-handshakes/handshake/rsa3072/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.939 |
| `tls12-handshakes/handshake/rsa3072/X25519/AES128-GCM-SHA256/resumed` | 0.956 | 0.926 | 0.941 | — | — |
| `tls12-handshakes/handshake/rsa3072/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.939 |
| `tls12-handshakes/handshake/rsa3072/X25519/AES256-GCM-SHA384/resumed` | 0.897 | 0.934 | 0.894 | — | — |
| `tls12-handshakes/handshake/rsa3072/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.939 |
| `tls12-handshakes/handshake/rsa3072/X25519/CHACHA20-POLY1305-SHA256/resumed` | — | 0.955 | 0.968† | — | — |
| `tls12-handshakes/handshake/rsa3072/secp256r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.939 |
| `tls12-handshakes/handshake/rsa3072/secp256r1/AES128-GCM-SHA256/resumed` | 0.951 | 0.928 | 0.944 | — | — |
| `tls12-handshakes/handshake/rsa3072/secp256r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.940 |
| `tls12-handshakes/handshake/rsa3072/secp256r1/AES256-GCM-SHA384/resumed` | 0.896 | 0.937 | 0.894 | — | — |
| `tls12-handshakes/handshake/rsa3072/secp256r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.939 |
| `tls12-handshakes/handshake/rsa3072/secp256r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.956 | 0.963 | — | — |
| `tls12-handshakes/handshake/rsa3072/secp384r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.946 |
| `tls12-handshakes/handshake/rsa3072/secp384r1/AES128-GCM-SHA256/resumed` | 0.949 | 0.919 | 0.940 | — | — |
| `tls12-handshakes/handshake/rsa3072/secp384r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.947 |
| `tls12-handshakes/handshake/rsa3072/secp384r1/AES256-GCM-SHA384/resumed` | 0.895 | 0.937 | 0.894 | — | 0.968 |
| `tls12-handshakes/handshake/rsa3072/secp384r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.947 |
| `tls12-handshakes/handshake/rsa3072/secp384r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.952 | 0.969† | — | — |
| `tls12-prf/prf/AES256-GCM-SHA384/finished` | 0.779 | 0.872 | 0.770 | 0.871 | 0.813 |
| `tls12-prf/prf/AES256-GCM-SHA384/key-expansion` | 0.947 | — | 0.939 | — | — |
| `tls12-traffic/traffic/AES128-GCM-SHA256/1048576` | — | — | — | — | 0.959 |

</details>

<details>
<summary>BLAKE3 (90 ratios)</summary>

| Comparison | Intel Linux | AMD Linux | Intel Windows | AMD Windows | Graviton5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `blake3-hash/65` | — | — | — | 0.964 | — |
| `blake3-keyed/1025` | — | — | 0.962 | — | — |
| `blake3-keyed/65` | — | — | 0.967 | 0.927 | — |
| `blake3-merge-level/1` | 0.940 | — | 0.953 | 0.946 | 0.945 |
| `blake3-ordered-alignment/derive-context/oneshot/bulk-4052-suffix-60/in-1` | — | — | 0.959 | — | — |
| `blake3-ordered-alignment/derive-context/oneshot/bulk-4096-suffix-60/in-0` | — | — | 0.965 | — | — |
| `blake3-ordered-alignment/derive-context/oneshot/bulk-4096-suffix-60/in-1` | — | — | 0.966 | — | — |
| `blake3-ordered-alignment/plain/oneshot/prefix-70-bulk-4096/in-0` | — | 0.966† | 0.963 | — | — |
| `blake3-ordered-alignment/plain/oneshot/prefix-70-bulk-4096/in-1` | — | — | 0.963 | — | — |
| `blake3-ordered/derive-context/oneshot/bulk-1000-suffix-60` | — | — | 0.965 | — | — |
| `blake3-ordered/derive-context/oneshot/bulk-4052-suffix-60` | — | — | 0.961 | — | — |
| `blake3-ordered/derive-context/oneshot/bulk-4095-suffix-60` | — | — | 0.968 | — | — |
| `blake3-ordered/derive-context/oneshot/bulk-4096-suffix-60` | — | — | 0.969 | — | — |
| `blake3-ordered/derive-context/oneshot/bulk-980-suffix-60` | 0.970† | — | 0.954 | — | — |
| `blake3-ordered/derive-context/two-update/bulk-1000-suffix-60` | — | — | — | — | 0.963 |
| `blake3-ordered/derive-context/two-update/bulk-980-suffix-60` | — | — | 0.967 | — | 0.964 |
| `blake3-ordered/plain/oneshot/chunks-4-tail-70` | — | 0.965 | 0.964 | 0.968 | — |
| `blake3-ordered/plain/oneshot/prefix-1023-bulk-16384` | 0.967 | 0.963 | 0.957 | 0.959 | — |
| `blake3-ordered/plain/oneshot/prefix-1023-bulk-32768` | — | 0.969 | — | 0.966 | — |
| `blake3-ordered/plain/oneshot/prefix-1023-bulk-4096` | 0.930 | — | 0.923 | — | — |
| `blake3-ordered/plain/oneshot/prefix-1023-bulk-8192` | 0.955 | — | 0.949 | — | — |
| `blake3-ordered/plain/oneshot/prefix-70-bulk-1024` | 0.968 | — | 0.956 | 0.959 | — |
| `blake3-ordered/plain/oneshot/prefix-70-bulk-2048` | 0.971† | 0.967 | 0.956 | 0.964 | — |
| `blake3-ordered/plain/oneshot/prefix-70-bulk-4096` | — | 0.969† | 0.964 | 0.968† | — |
| `blake3-ordered/plain/single-update/chunks-4-tail-70` | — | 0.959 | — | — | — |
| `blake3-ordered/plain/single-update/single-chunk-64` | — | — | — | 0.969† | — |
| `blake3-ordered/plain/two-update/prefix-1-bulk-1024` | — | — | — | — | 0.965 |
| `blake3-ordered/plain/two-update/prefix-1023-bulk-1024` | — | — | — | — | 0.960 |
| `blake3-ordered/plain/two-update/prefix-24-bulk-1024` | — | — | — | — | 0.965 |
| `blake3-ordered/plain/two-update/prefix-70-bulk-1024` | — | 0.968† | — | — | 0.961 |
| `blake3-parallel-derive-key/1048576` | — | — | 0.942 | — | — |
| `blake3-parallel-derive-key/262144` | — | — | 0.890 | — | — |
| `blake3-parallel-derive-key/65536` | — | — | — | 0.742† | — |
| `blake3-parallel-hash/1048576` | — | — | 0.956 | — | — |
| `blake3-parallel-hash/262144` | — | — | 0.917 | — | — |
| `blake3-parallel-hash/65` | — | — | — | 0.964 | — |
| `blake3-parallel-hash/65536` | — | — | — | 0.743† | — |
| `blake3-parallel-keyed/1` | — | — | 0.970† | — | — |
| `blake3-parallel-keyed/1025` | 0.965 | — | 0.967 | — | — |
| `blake3-parallel-keyed/1048576` | — | — | 0.950 | — | — |
| `blake3-parallel-keyed/262144` | — | — | 0.889 | — | — |
| `blake3-parallel-keyed/65` | — | — | 0.968 | 0.963 | — |
| `blake3-parallel-keyed/65536` | — | — | — | 0.740† | — |
| `blake3-parallel-update-reader/65536` | — | 0.947 | — | 0.962 | — |
| `blake3-parallel-update-reader/65537` | — | 0.945 | — | 0.961 | — |
| `blake3-parallel-update-reader/8388608` | — | — | 0.875 | 0.910 | — |
| `blake3-parallel-xof/1024` | — | — | — | — | 0.959 |
| `blake3-parallel-xof/1048576` | — | — | 0.969† | — | — |
| `blake3-parallel-xof/262144` | — | — | 0.923 | — | — |
| `blake3-parallel-xof/64` | — | 0.940 | — | — | — |
| `blake3-parallel-xof/65536` | — | 0.962† | — | 0.933† | — |
| `blake3-subtree-update-reader/65536` | — | 0.946 | — | 0.962 | — |
| `blake3-update-reader/131072` | — | 0.969† | — | — | — |
| `blake3-update-reader/65536` | — | 0.947 | — | 0.967 | — |
| `blake3-update-reader/65537` | — | 0.945 | — | 0.964 | — |
| `blake3-update-reader/8388608` | — | — | 0.881 | 0.916 | — |
| `blake3-xof/1024` | — | — | — | — | 0.960 |

</details>

<details>
<summary>Checksums and fast hashes (486 ratios)</summary>

| Comparison | Intel Linux | AMD Linux | Intel Windows | AMD Windows | Graviton5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `adler32/0` | — | — | 0.841 | — | — |
| `adler32/1024` | 0.877 | 0.857 | 0.811 | 0.900 | 0.768 |
| `adler32/1048576` | — | 0.958 | — | 0.937 | — |
| `adler32/128` | — | 0.747 | 0.882 | 0.753 | 0.644 |
| `adler32/15` | — | 0.573 | — | 0.893 | 0.763 |
| `adler32/16` | — | — | — | 0.960 | 0.777 |
| `adler32/16384` | — | 0.825 | — | 0.808 | — |
| `adler32/256` | — | — | 0.894 | 0.919 | 0.774 |
| `adler32/262144` | — | 0.825 | — | 0.850 | — |
| `adler32/32` | 0.815 | 0.814 | 0.716 | 0.828 | — |
| `adler32/4096` | 0.884 | 0.821 | 0.918 | 0.805 | 0.967 |
| `adler32/512` | 0.879 | — | 0.930 | — | 0.785 |
| `adler32/64` | — | 0.830 | — | 0.920 | 0.594 |
| `adler32/65536` | — | 0.830 | — | 0.818 | — |
| `crc-streaming/crc32/64B` | — | — | — | — | 0.597 |
| `crc-streaming/crc32c/4096B` | — | — | — | 0.970† | — |
| `crc-streaming/crc32c/64B` | — | — | — | — | 0.745 |
| `crc/crc16-ccitt/0` | 0.187 | — | — | — | — |
| `crc/crc16-ccitt/1` | 0.174 | — | — | — | — |
| `crc/crc16-ibm/0` | 0.187 | — | — | — | — |
| `crc/crc16-ibm/1` | 0.177 | — | — | — | — |
| `crc/crc24-openpgp/0` | 0.177 | — | — | — | — |
| `crc/crc24-openpgp/1` | 0.143 | — | — | — | — |
| `crc/crc32/1024` | 0.933 | 0.889 | 0.932 | 0.877 | 0.856 |
| `crc/crc32/256` | — | 0.756 | 0.909 | 0.832 | 0.749 |
| `crc/crc32/32` | 0.755 | 0.591 | 0.727 | 0.592 | 0.954 |
| `crc/crc32/4096` | — | 0.964† | — | 0.965 | 0.852 |
| `crc/crc32/64` | 0.845 | 0.534 | 0.692 | 0.540 | 0.653 |
| `crc/crc32c/1024` | 0.623 | 0.769 | — | 0.750 | — |
| `crc/crc32c/1048576` | 0.744 | — | — | — | — |
| `crc/crc32c/256` | — | 0.876 | — | 0.685 | — |
| `crc/crc32c/262144` | 0.721 | — | — | — | — |
| `crc/crc32c/32` | — | — | 0.948† | 0.819 | — |
| `crc/crc32c/4096` | — | 0.875 | — | 0.857 | — |
| `crc/crc32c/64` | — | 0.904 | 0.685 | 0.671 | 0.831 |
| `crc/crc32c/65536` | 0.753 | — | — | — | — |
| `crc/crc64-nvme/1048576` | — | — | — | — | 0.967† |
| `rapidhash-buildhasher/1` | 0.709 | 0.712 | 0.714 | 0.566 | 0.378 |
| `rapidhash-buildhasher/1048576` | — | — | 0.864 | — | — |
| `rapidhash-buildhasher/16384` | — | — | 0.905 | — | — |
| `rapidhash-buildhasher/256` | 0.721 | 0.806 | 0.754 | 0.743 | 0.941 |
| `rapidhash-buildhasher/262144` | 0.950 | — | 0.888 | — | — |
| `rapidhash-buildhasher/32` | 0.907 | — | — | — | 0.327 |
| `rapidhash-buildhasher/4096` | — | — | 0.926 | — | 0.970† |
| `rapidhash-buildhasher/64` | — | — | — | — | 0.395 |
| `rapidhash-buildhasher/65536` | 0.962† | — | 0.881 | — | — |
| `rapidhash-hash-one/array-32` | — | — | — | — | 0.944 |
| `rapidhash-hash-one/str-14` | 0.836 | 0.663 | 0.572 | 0.601 | 0.647 |
| `rapidhash-hash-one/u64` | 0.808 | 0.896 | — | 0.966 | 0.176 |
| `rapidhash-hashmap/hit-32` | 0.866 | 0.931 | 0.936 | — | — |
| `rapidhash-hashmap/insert-32` | 0.755 | 0.674 | 0.808 | 0.552 | 0.953† |
| `rapidhash-hashmap/miss-32` | 0.941 | 0.950 | — | — | — |
| `rapidhash-random-state/16` | 0.441 | 0.133 | 0.415 | 0.364 | 0.603 |
| `rapidhash-random-state/32` | 0.673 | 0.260 | 0.818 | 0.910 | — |
| `rapidhash-random-state/64` | — | 0.334 | — | 0.844 | 0.958 |
| `rapidhash-random-state/8` | 0.450 | 0.132 | 0.420 | 0.363 | 0.603 |
| `rapidhash-stream/chunk-64/1024` | — | 0.689 | 0.962 | 0.819 | 0.955 |
| `rapidhash-stream/chunk-64/1048576` | — | — | 0.932 | 0.959 | 0.949 |
| `rapidhash-stream/chunk-64/16384` | — | 0.657 | 0.924 | 0.947 | 0.953 |
| `rapidhash-stream/chunk-64/256` | — | 0.845 | — | 0.961 | 0.923 |
| `rapidhash-stream/chunk-64/262144` | — | 0.636 | 0.944 | 0.964 | 0.941 |
| `rapidhash-stream/chunk-64/32` | — | — | — | — | 0.880 |
| `rapidhash-stream/chunk-64/4096` | — | 0.703 | 0.930 | 0.953 | 0.964 |
| `rapidhash-stream/chunk-64/65536` | — | 0.653 | 0.963 | 0.965 | 0.957 |
| `rapidhash-stream/one-write/0` | — | — | 0.941 | — | — |
| `rapidhash-stream/one-write/1` | — | — | 0.925 | — | — |
| `rapidhash-stream/one-write/1024` | 0.880 | 0.767 | 0.780 | 0.881 | — |
| `rapidhash-stream/one-write/1048576` | 0.663 | 0.460 | 0.677 | 0.460 | — |
| `rapidhash-stream/one-write/16384` | 0.666 | 0.476 | 0.689 | 0.484 | — |
| `rapidhash-stream/one-write/262144` | 0.667 | 0.454 | 0.673 | 0.454 | — |
| `rapidhash-stream/one-write/32` | — | — | — | — | 0.883 |
| `rapidhash-stream/one-write/4096` | 0.709 | 0.545 | 0.711 | 0.575 | — |
| `rapidhash-stream/one-write/65536` | 0.675 | 0.461 | 0.677 | 0.477 | — |
| `rapidhash/0` | 0.651 | 0.752 | 0.774 | 0.667 | — |
| `rapidhash/1` | 0.629 | 0.812 | 0.820 | 0.966† | — |
| `rapidhash/256` | 0.830 | 0.949 | 0.929 | — | 0.948 |
| `xxh3-baseline-build/xxh3-128/1024` | — | — | — | — | 0.966 |
| `xxh3-baseline-build/xxh3-128/1048576` | — | — | — | — | 0.815 |
| `xxh3-baseline-build/xxh3-128/128` | — | 0.964 | — | — | 0.971† |
| `xxh3-baseline-build/xxh3-128/129` | — | — | — | 0.966 | — |
| `xxh3-baseline-build/xxh3-128/16` | 0.858 | — | — | — | — |
| `xxh3-baseline-build/xxh3-128/16384` | — | — | — | — | 0.812 |
| `xxh3-baseline-build/xxh3-128/17` | 0.927 | 0.942 | 0.968 | 0.952 | — |
| `xxh3-baseline-build/xxh3-128/240` | — | — | 0.950 | 0.967 | — |
| `xxh3-baseline-build/xxh3-128/262144` | — | — | — | — | 0.808 |
| `xxh3-baseline-build/xxh3-128/4096` | — | — | — | — | 0.830 |
| `xxh3-baseline-build/xxh3-128/65536` | — | — | — | — | 0.806 |
| `xxh3-baseline-build/xxh3-64/0` | 0.912 | — | 0.678 | — | — |
| `xxh3-baseline-build/xxh3-64/1` | 0.932 | 0.898 | 0.938 | 0.870 | — |
| `xxh3-baseline-build/xxh3-64/1048576` | — | — | — | — | 0.816 |
| `xxh3-baseline-build/xxh3-64/128` | 0.905 | 0.939 | 0.953 | 0.944 | — |
| `xxh3-baseline-build/xxh3-64/16` | 0.846 | 0.805 | 0.890 | 0.929 | — |
| `xxh3-baseline-build/xxh3-64/16384` | — | — | — | — | 0.815 |
| `xxh3-baseline-build/xxh3-64/17` | 0.785 | 0.797 | 0.866 | 0.890 | — |
| `xxh3-baseline-build/xxh3-64/240` | — | — | — | — | 0.948 |
| `xxh3-baseline-build/xxh3-64/241` | 0.945 | — | — | — | — |
| `xxh3-baseline-build/xxh3-64/256` | 0.928 | — | — | — | — |
| `xxh3-baseline-build/xxh3-64/262144` | — | — | — | — | 0.808 |
| `xxh3-baseline-build/xxh3-64/32` | 0.932 | — | — | — | — |
| `xxh3-baseline-build/xxh3-64/4096` | — | — | — | — | 0.842 |
| `xxh3-baseline-build/xxh3-64/64` | 0.847 | — | 0.948 | — | — |
| `xxh3-baseline-build/xxh3-64/65536` | — | — | — | — | 0.809 |
| `xxh3-buildhasher/0` | — | — | — | 0.151 | — |
| `xxh3-buildhasher/1` | — | — | — | — | 0.937 |
| `xxh3-buildhasher/1024` | 0.859 | 0.745 | 0.737 | 0.675 | 0.700 |
| `xxh3-buildhasher/1048576` | 0.892 | 0.844 | 0.655 | 0.539 | 0.814 |
| `xxh3-buildhasher/16384` | 0.808 | 0.831 | 0.584 | 0.565 | 0.787 |
| `xxh3-buildhasher/256` | — | 0.855 | 0.890 | 0.757 | 0.631 |
| `xxh3-buildhasher/262144` | 0.887 | 0.844 | 0.652 | 0.540 | 0.803 |
| `xxh3-buildhasher/32` | — | 0.971† | — | — | — |
| `xxh3-buildhasher/4096` | 0.820 | 0.814 | 0.615 | 0.611 | 0.757 |
| `xxh3-buildhasher/64` | — | 0.964 | — | — | — |
| `xxh3-buildhasher/65536` | 0.890 | 0.837 | 0.656 | 0.543 | 0.801 |
| `xxh3-v4-build/xxh3-128/0` | 0.849 | — | 0.883 | — | — |
| `xxh3-v4-build/xxh3-128/1` | 0.893 | 0.891 | 0.928 | 0.940 | — |
| `xxh3-v4-build/xxh3-128/1024` | 0.969† | 0.819 | — | 0.794 | — |
| `xxh3-v4-build/xxh3-128/128` | 0.963 | 0.930 | — | 0.946 | — |
| `xxh3-v4-build/xxh3-128/129` | 0.883 | 0.827 | 0.854 | 0.826 | — |
| `xxh3-v4-build/xxh3-128/16` | 0.783 | — | — | 0.919 | — |
| `xxh3-v4-build/xxh3-128/17` | 0.877 | 0.903 | 0.889 | 0.927 | — |
| `xxh3-v4-build/xxh3-128/240` | — | — | 0.971† | 0.935 | — |
| `xxh3-v4-build/xxh3-128/241` | — | — | — | 0.952 | — |
| `xxh3-v4-build/xxh3-128/256` | — | — | 0.960 | 0.955 | — |
| `xxh3-v4-build/xxh3-128/32` | 0.871 | — | — | — | — |
| `xxh3-v4-build/xxh3-128/4096` | 0.945 | 0.932 | — | — | — |
| `xxh3-v4-build/xxh3-128/64` | — | 0.956 | — | — | — |
| `xxh3-v4-build/xxh3-64/0` | 0.916 | — | 0.622 | — | — |
| `xxh3-v4-build/xxh3-64/1` | 0.823 | 0.924 | 0.771 | — | — |
| `xxh3-v4-build/xxh3-64/1024` | — | — | 0.954 | 0.828 | — |
| `xxh3-v4-build/xxh3-64/1048576` | — | 0.926 | — | — | — |
| `xxh3-v4-build/xxh3-64/128` | 0.957 | 0.936 | 0.960 | 0.937 | — |
| `xxh3-v4-build/xxh3-64/129` | 0.560 | 0.868 | 0.591 | 0.867 | — |
| `xxh3-v4-build/xxh3-64/16` | 0.750 | 0.901 | 0.672 | 0.905 | — |
| `xxh3-v4-build/xxh3-64/17` | 0.750 | 0.899 | 0.788 | 0.893 | — |
| `xxh3-v4-build/xxh3-64/240` | 0.901 | 0.949 | 0.795 | 0.948 | — |
| `xxh3-v4-build/xxh3-64/241` | — | — | — | 0.964 | — |
| `xxh3-v4-build/xxh3-64/256` | — | 0.917 | 0.948 | 0.963 | — |
| `xxh3-v4-build/xxh3-64/32` | 0.935 | — | — | — | — |
| `xxh3-v4-build/xxh3-64/4096` | — | — | 0.965 | — | — |
| `xxh3-v4-build/xxh3-64/64` | 0.548 | 0.925 | 0.537 | 0.916 | — |
| `xxh3/xxh3-128/1` | — | — | — | 0.862 | — |
| `xxh3/xxh3-128/1024` | 0.940 | 0.740 | 0.895 | 0.622 | 0.966 |
| `xxh3/xxh3-128/1048576` | — | — | — | — | 0.815 |
| `xxh3/xxh3-128/128` | — | 0.964 | — | 0.952 | 0.971† |
| `xxh3/xxh3-128/129` | — | — | — | 0.966 | — |
| `xxh3/xxh3-128/16` | 0.858 | — | — | — | — |
| `xxh3/xxh3-128/16384` | — | — | — | — | 0.812 |
| `xxh3/xxh3-128/17` | 0.927 | 0.940 | 0.968 | 0.952 | — |
| `xxh3/xxh3-128/240` | — | — | 0.950 | 0.967 | — |
| `xxh3/xxh3-128/241` | 0.908 | 0.797 | 0.950 | 0.740 | — |
| `xxh3/xxh3-128/256` | 0.907 | 0.797 | 0.916 | 0.727 | — |
| `xxh3/xxh3-128/262144` | — | — | — | — | 0.808 |
| `xxh3/xxh3-128/4096` | 0.952 | 0.924 | — | — | 0.830 |
| `xxh3/xxh3-128/65536` | — | — | — | — | 0.806 |
| `xxh3/xxh3-64/0` | 0.912 | — | 0.678 | — | — |
| `xxh3/xxh3-64/1` | 0.932 | 0.890 | 0.938 | 0.870 | — |
| `xxh3/xxh3-64/1048576` | — | — | — | — | 0.816 |
| `xxh3/xxh3-64/128` | 0.883 | 0.932 | 0.953 | 0.937 | — |
| `xxh3/xxh3-64/129` | — | — | 0.938 | — | — |
| `xxh3/xxh3-64/16` | 0.833 | 0.785 | 0.882 | 0.923 | — |
| `xxh3/xxh3-64/16384` | — | — | — | — | 0.815 |
| `xxh3/xxh3-64/17` | 0.748 | 0.795 | 0.866 | 0.890 | — |
| `xxh3/xxh3-64/240` | — | — | — | — | 0.948 |
| `xxh3/xxh3-64/241` | 0.827 | — | 0.830 | 0.867 | — |
| `xxh3/xxh3-64/256` | 0.829 | 0.697 | 0.852 | 0.839 | — |
| `xxh3/xxh3-64/262144` | — | — | — | — | 0.808 |
| `xxh3/xxh3-64/32` | 0.873 | — | — | — | — |
| `xxh3/xxh3-64/4096` | — | — | — | 0.959 | 0.842 |
| `xxh3/xxh3-64/64` | 0.839 | — | 0.948 | — | — |
| `xxh3/xxh3-64/65536` | — | — | — | — | 0.809 |
| `xxh32-stream/chunk-64/0` | 0.667 | — | 0.687 | 0.857 | 0.416 |
| `xxh32-stream/chunk-64/1` | 0.914 | 0.856 | — | 0.965 | 0.679 |
| `xxh32-stream/chunk-64/1024` | — | — | 0.964 | — | — |
| `xxh32-stream/chunk-64/15` | — | — | — | — | 0.797 |
| `xxh32-stream/chunk-64/16` | — | 0.966 | — | 0.938 | 0.843 |
| `xxh32-stream/chunk-64/32` | — | 0.964 | — | 0.939 | 0.893 |
| `xxh32-stream/chunk-64/64` | — | — | — | — | 0.939 |
| `xxh32/0` | 0.664 | 0.678 | 0.565 | 0.666 | 0.781 |
| `xxh32/1` | 0.881 | — | 0.770 | 0.925 | 0.759 |
| `xxh32/15` | — | — | 0.817 | — | — |
| `xxh32/16` | — | — | 0.877 | — | — |
| `xxh64-stream/chunk-64/0` | — | — | — | — | 0.732 |
| `xxh64-stream/chunk-64/1` | 0.931 | 0.918 | — | — | 0.721 |
| `xxh64-stream/chunk-64/1024` | 0.930 | — | — | — | — |
| `xxh64-stream/chunk-64/31` | — | — | — | — | 0.816 |
| `xxh64-stream/chunk-64/32` | — | — | — | 0.939 | 0.926 |
| `xxh64-stream/chunk-64/64` | — | — | — | 0.961 | 0.906 |
| `xxh64/0` | 0.941 | 0.894 | 0.951 | — | 0.874 |
| `xxh64/1` | — | — | — | — | 0.829 |
| `xxh64/1024` | — | — | 0.964 | — | 0.970† |
| `xxh64/16384` | — | — | — | — | 0.781 |
| `xxh64/31` | 0.953 | 0.955 | — | — | 0.965 |
| `xxh64/32` | — | 0.952 | — | 0.968 | 0.945 |
| `xxh64/64` | — | — | — | 0.963 | — |

</details>

<details>
<summary>Other primitives (331 ratios)</summary>

| Comparison | Intel Linux | AMD Linux | Intel Windows | AMD Windows | Graviton5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `aead-construct-encrypt/aegis-256/1024` | — | — | 0.964 | 0.928 | — |
| `aead-construct-encrypt/aegis-256/64` | — | 0.941 | 0.930 | 0.907 | 0.901 |
| `aead-construct-encrypt/aes-128-gcm-siv/64` | 0.938 | — | — | — | — |
| `aead-construct-encrypt/aes-128-gcm/1024` | — | — | 0.902 | — | — |
| `aead-construct-encrypt/aes-128-gcm/64` | — | 0.884 | 0.958 | 0.898 | — |
| `aead-construct-encrypt/aes-256-gcm-siv/64` | 0.859 | — | — | — | — |
| `aead-construct-encrypt/aes-256-gcm/1024` | — | — | 0.898 | — | — |
| `aead-decrypt/aegis-256/0` | — | — | — | — | 0.889 |
| `aead-decrypt/aegis-256/1` | — | — | — | — | 0.866 |
| `aead-decrypt/aegis-256/32` | — | — | — | — | 0.952 |
| `aead-decrypt/aegis-256/64` | — | — | — | — | 0.960 |
| `aead-decrypt/aes-128-gcm-siv/0` | — | — | — | 0.710 | — |
| `aead-decrypt/aes-128-gcm-siv/1048576` | — | — | — | — | 0.920 |
| `aead-decrypt/aes-128-gcm-siv/16384` | — | — | — | — | 0.969 |
| `aead-decrypt/aes-128-gcm-siv/262144` | — | — | — | — | 0.925 |
| `aead-decrypt/aes-128-gcm-siv/65536` | — | — | — | — | 0.952 |
| `aead-decrypt/aes-128-gcm/0` | — | — | — | 0.358 | — |
| `aead-decrypt/aes-128-gcm/1048576` | 0.965 | — | — | — | — |
| `aead-decrypt/aes-128-gcm/262144` | 0.949 | — | — | — | — |
| `aead-decrypt/aes-256-gcm-siv/0` | — | — | — | 0.860 | — |
| `aead-decrypt/aes-256-gcm/0` | — | — | — | 0.379 | — |
| `aead-decrypt/aes-256-gcm/1048576` | — | 0.943 | — | — | — |
| `aead-decrypt/aes-256-gcm/262144` | 0.942 | 0.939 | — | — | — |
| `aead-decrypt/chacha20-poly1305/0` | — | — | — | 0.697 | — |
| `aead-encrypt/aegis-256/0` | 0.897 | 0.947 | 0.917 | — | 0.906 |
| `aead-encrypt/aegis-256/1` | 0.911 | 0.939 | 0.912 | 0.857 | 0.944 |
| `aead-encrypt/aegis-256/32` | 0.970† | — | 0.950 | 0.929 | 0.964 |
| `aead-encrypt/aes-128-gcm-siv/0` | — | — | — | 0.952 | — |
| `aead-encrypt/aes-128-gcm-siv/1048576` | — | — | — | — | 0.913 |
| `aead-encrypt/aes-128-gcm-siv/262144` | — | — | — | — | 0.941 |
| `aead-encrypt/aes-128-gcm-siv/65536` | — | — | — | — | 0.952 |
| `aead-encrypt/aes-128-gcm/0` | — | — | 0.926 | — | — |
| `aead-encrypt/aes-128-gcm/262144` | 0.961 | — | — | — | — |
| `aead-encrypt/aes-256-gcm/0` | — | — | 0.928 | — | — |
| `aead-encrypt/aes-256-gcm/1048576` | — | 0.961 | — | — | — |
| `aead-encrypt/aes-256-gcm/262144` | — | 0.961 | — | — | — |
| `aead-encrypt/chacha20-poly1305/0` | — | — | — | 0.663 | — |
| `aes-siv-construct/1232` | — | — | 0.961 | 0.965 | — |
| `aes-siv-construct/256` | 0.967 | — | 0.929 | — | — |
| `argon2-reused-memory/m=19MiB_t=2_p=1` | — | — | — | — | 0.962† |
| `argon2/argon2id-owasp/m=19MiB_t=2_p=1` | — | 0.921 | — | 0.882 | 0.797 |
| `argon2/argon2id-small/m=32_t=2_p=1` | — | — | — | — | 0.904 |
| `argon2id-phc-verify/m=19MiB_t=2_p=1` | 0.947 | 0.922 | — | 0.885 | 0.780 |
| `blake2-streaming/blake2b256/64B` | 0.953 | — | 0.908 | — | — |
| `chacha20-rng/next/u32` | — | — | 0.828 | — | 0.776 |
| `chacha20-rng/next/u64` | — | — | 0.889 | — | — |
| `ecdh-agreement-parsed-peer/p384-ecdh` | — | 0.967 | — | — | — |
| `ecdh-parse/p256-ecdh` | 0.941 | 0.966 | — | — | — |
| `ecdsa-verify-der-cross-hash-import/ecdsa-p256/verify-der-sha384/0` | 0.838 | 0.755 | 0.768 | 0.775 | 0.969† |
| `ecdsa-verify-der-cross-hash-import/ecdsa-p256/verify-der-sha384/1024` | 0.830 | 0.755 | 0.765 | 0.779 | 0.960 |
| `ecdsa-verify-der-cross-hash-import/ecdsa-p256/verify-der-sha384/16384` | 0.859 | 0.827 | 0.810 | 0.849 | — |
| `ecdsa-verify-der-cross-hash-import/ecdsa-p256/verify-der-sha384/32` | 0.825 | 0.742 | 0.755 | 0.766 | 0.952 |
| `ecdsa-verify-der-import/ecdsa-p256/0` | 0.824 | 0.738 | 0.754 | 0.758 | 0.954 |
| `ecdsa-verify-der-import/ecdsa-p256/1024` | 0.844 | 0.760 | 0.773 | 0.780 | — |
| `ecdsa-verify-der-import/ecdsa-p256/16384` | 0.859 | 0.791 | 0.795 | 0.810 | — |
| `ecdsa-verify-der-import/ecdsa-p256/32` | 0.828 | 0.742 | 0.756 | 0.764 | 0.957 |
| `ecdsa-verify-import/ecdsa-p256/0` | 0.831 | 0.746 | 0.768 | 0.771 | 0.963 |
| `ecdsa-verify-import/ecdsa-p256/1024` | 0.849 | 0.773 | 0.786 | 0.795 | — |
| `ecdsa-verify-import/ecdsa-p256/16384` | 0.864 | 0.799 | 0.808 | 0.827 | — |
| `ecdsa-verify-import/ecdsa-p256/32` | 0.834 | 0.754 | 0.770 | 0.777 | 0.965 |
| `ed25519-sign/16384` | 0.941 | — | — | — | — |
| `ed25519-verify-import/0` | — | — | — | — | 0.873 |
| `ed25519-verify-import/1024` | — | — | — | — | 0.864 |
| `ed25519-verify-import/16384` | — | — | — | — | 0.903 |
| `ed25519-verify-import/32` | — | — | — | — | 0.864 |
| `hmac-sha2-verify-import/hmac-sha256/1024` | 0.958 | 0.955 | 0.963 | — | — |
| `hmac-sha2-verify-import/hmac-sha256/32` | 0.941 | 0.920 | 0.899 | — | — |
| `hmac-sha2-verify-import/hmac-sha384/1024` | 0.960 | — | 0.969† | — | — |
| `hmac-sha2-verify-import/hmac-sha512/1024` | 0.963 | 0.959 | 0.963 | — | — |
| `hmac-sha2-verify-reuse/hmac-sha384/1024` | 0.971† | 0.962 | 0.969 | — | — |
| `hmac-sha2-verify-reuse/hmac-sha512/1024` | 0.963 | 0.967 | 0.960 | — | — |
| `hmac-sha2/hmac-sha384/1024` | — | 0.963 | 0.969 | — | — |
| `hmac-sha2/hmac-sha384/1048576` | 0.925 | 0.915 | 0.934 | — | — |
| `hmac-sha2/hmac-sha384/16384` | 0.928 | 0.917 | 0.937 | — | — |
| `hmac-sha2/hmac-sha384/262144` | 0.924 | 0.914 | 0.934 | — | — |
| `hmac-sha2/hmac-sha384/4096` | 0.940 | 0.929 | 0.944 | — | — |
| `hmac-sha2/hmac-sha384/65536` | 0.925 | 0.914 | 0.935 | — | — |
| `hmac-sha2/hmac-sha512/1024` | 0.961 | — | 0.962 | — | — |
| `hmac-sha2/hmac-sha512/1048576` | 0.924 | 0.913 | 0.934 | — | — |
| `hmac-sha2/hmac-sha512/16384` | 0.928 | 0.919 | 0.937 | — | — |
| `hmac-sha2/hmac-sha512/262144` | 0.925 | 0.914 | 0.934 | — | — |
| `hmac-sha2/hmac-sha512/4096` | 0.936 | 0.932 | 0.942 | — | — |
| `hmac-sha2/hmac-sha512/65536` | 0.926 | 0.915 | 0.934 | — | — |
| `mldsa-keygen/mldsa44/seed-encoded` | 0.726 | 0.722 | 0.908 | 0.828 | 0.642 |
| `mldsa-keygen/mldsa65/seed-encoded` | 0.782 | 0.786 | — | 0.945 | 0.656 |
| `mldsa-keygen/mldsa87/seed-encoded` | 0.812 | 0.791 | — | — | 0.680 |
| `mldsa-sign-randomized/mldsa65/reuse-key-randomized` | — | — | — | — | 0.957† |
| `mldsa-verify-import/mldsa44/import-key` | — | — | — | — | 0.837 |
| `mldsa-verify-import/mldsa65/import-key` | — | — | — | — | 0.799 |
| `mldsa-verify-import/mldsa87/import-key` | — | — | — | — | 0.816 |
| `mlkem-decapsulate-import/mlkem1024/import-encoded` | — | — | — | — | 0.766 |
| `mlkem-decapsulate-import/mlkem512/import-encoded` | 0.958 | — | — | — | 0.756 |
| `mlkem-decapsulate-import/mlkem768/import-encoded` | 0.954 | — | — | — | 0.752 |
| `poly1305/0` | — | — | — | — | 0.686 |
| `poly1305/1024` | — | — | — | — | 0.949 |
| `poly1305/16384` | — | — | — | — | 0.902 |
| `rsa-keygen/rsa-2048` | 0.556 | 0.673† | 0.608† | 0.443† | 0.712† |
| `rsa-keygen/rsa-3072` | 0.543† | — | 0.608 | 0.774† | 0.579† |
| `rsa-keygen/rsa-4096` | — | — | — | 0.775† | 0.510† |
| `rsa-oaep-decrypt/rsa-2048/decrypt/fresh-entropy` | 0.878 | 0.883 | 0.920 | 0.937 | 0.849 |
| `rsa-oaep-decrypt/rsa-3072/decrypt/fresh-entropy` | — | — | — | — | 0.886 |
| `rsa-oaep-decrypt/rsa-4096/decrypt/fresh-entropy` | — | — | — | — | 0.890 |
| `rsa-pkcs1v15-decrypt/rsa-2048/decrypt/fresh-entropy` | 0.863 | 0.868 | 0.894 | 0.927 | 0.841 |
| `rsa-pkcs1v15-decrypt/rsa-3072/decrypt/fresh-entropy` | — | — | — | — | 0.886 |
| `rsa-pkcs1v15-decrypt/rsa-4096/decrypt/fresh-entropy` | — | — | — | — | 0.888 |
| `rsa-sign-cached-blinding/rsa-2048/sign-pkcs1v15-sha256` | — | — | — | — | 0.923 |
| `rsa-sign-cached-blinding/rsa-2048/sign-pss-sha256` | — | — | — | — | 0.923 |
| `rsa-sign-cached-blinding/rsa-3072/sign-pkcs1v15-sha256` | — | — | — | — | 0.932 |
| `rsa-sign-cached-blinding/rsa-3072/sign-pss-sha256` | — | — | — | — | 0.934 |
| `rsa-sign-cached-blinding/rsa-4096/sign-pkcs1v15-sha256` | — | — | — | — | 0.927 |
| `rsa-sign-cached-blinding/rsa-4096/sign-pss-sha256` | — | — | — | — | 0.926 |
| `rsa-sign/rsa-2048/sign-pkcs1v15-sha256/fresh-entropy` | 0.881 | 0.891 | 0.912 | 0.945 | 0.850 |
| `rsa-sign/rsa-2048/sign-pss-sha256/fresh-entropy` | 0.881 | 0.894 | 0.926 | 0.955 | 0.851 |
| `rsa-sign/rsa-3072/sign-pkcs1v15-sha256/fresh-entropy` | — | — | — | — | 0.887 |
| `rsa-sign/rsa-3072/sign-pss-sha256/fresh-entropy` | — | — | — | — | 0.888 |
| `rsa-sign/rsa-4096/sign-pkcs1v15-sha256/fresh-entropy` | — | — | — | — | 0.890 |
| `rsa-sign/rsa-4096/sign-pss-sha256/fresh-entropy` | — | — | — | — | 0.890 |
| `scrypt-phc-verify/log_n=14_r=8_p=1` | 0.970† | — | 0.949 | — | — |
| `scrypt/scrypt-owasp/log_n=17_r=8_p=1` | 0.925 | — | 0.920 | — | — |
| `scrypt/scrypt-small/log_n=10_r=8_p=1` | — | — | 0.934 | — | — |
| `scrypt/scrypt-small/log_n=12_r=8_p=1` | 0.969 | — | 0.941 | — | — |
| `scrypt/scrypt-small/log_n=14_r=8_p=1` | 0.969 | — | 0.959 | — | — |
| `sha2-streaming/sha384/4096B` | 0.919 | — | — | — | — |
| `sha2-streaming/sha512-256/4096B` | 0.927 | — | — | — | — |
| `sha2-streaming/sha512/4096B` | 0.923 | — | — | — | — |
| `sha2/sha256/0` | — | — | — | 0.508 | — |
| `sha2/sha384/0` | — | — | — | 0.781 | — |
| `sha2/sha384/1024` | 0.926 | — | 0.936 | — | — |
| `sha2/sha384/1048576` | 0.914 | — | 0.919 | — | — |
| `sha2/sha384/16384` | 0.917 | — | 0.919 | — | — |
| `sha2/sha384/256` | 0.956 | — | — | — | — |
| `sha2/sha384/262144` | 0.915 | — | 0.920 | — | — |
| `sha2/sha384/4096` | 0.920 | — | 0.921 | — | — |
| `sha2/sha384/65536` | 0.917 | — | 0.920 | — | — |
| `sha2/sha512-256/1024` | 0.937 | — | — | — | — |
| `sha2/sha512-256/1048576` | 0.928 | — | — | — | — |
| `sha2/sha512-256/16384` | 0.913 | — | — | — | — |
| `sha2/sha512-256/262144` | 0.924 | — | — | — | — |
| `sha2/sha512-256/4096` | 0.915 | — | — | — | — |
| `sha2/sha512-256/65536` | 0.918 | — | — | — | — |
| `sha2/sha512/0` | — | — | — | 0.772 | — |
| `sha2/sha512/1024` | 0.927 | — | 0.939 | — | — |
| `sha2/sha512/1048576` | 0.913 | — | 0.918 | — | — |
| `sha2/sha512/16384` | 0.917 | — | 0.919 | — | — |
| `sha2/sha512/256` | 0.960 | — | — | — | — |
| `sha2/sha512/262144` | 0.915 | — | 0.921 | — | — |
| `sha2/sha512/4096` | 0.919 | — | 0.925 | — | — |
| `sha2/sha512/65536` | 0.914 | — | 0.920 | — | — |
| `siphash13-buildhasher/0` | — | — | — | 0.890 | — |
| `siphash13-buildhasher/1` | — | — | — | 0.925 | — |
| `siphash13-buildhasher/16` | — | — | — | 0.872 | — |
| `siphash13-buildhasher/20` | — | — | — | 0.894 | — |
| `siphash13-buildhasher/32` | — | — | — | 0.904 | — |
| `siphash13-buildhasher/4` | — | 0.968 | — | 0.849 | — |
| `siphash13-buildhasher/64` | — | — | — | 0.936 | — |
| `siphash13-buildhasher/8` | — | — | — | 0.883 | — |
| `siphash13-hash-one/cid-20` | 0.966 | 0.968 | 0.900 | — | — |
| `siphash13-hash-one/u64` | — | — | — | — | 0.963 |
| `siphash13/0` | — | — | — | — | 0.965† |
| `siphash24/1024` | 0.935 | — | 0.931 | — | — |
| `siphash24/1048576` | 0.918 | — | 0.918 | — | — |
| `siphash24/16384` | 0.918 | — | 0.911 | — | — |
| `siphash24/262144` | 0.916 | — | 0.915 | — | — |
| `siphash24/4096` | 0.914 | — | 0.913 | — | — |
| `siphash24/64` | — | — | 0.971† | — | — |
| `siphash24/65536` | 0.907 | — | 0.912 | — | — |
| `siphash24/8` | — | — | — | — | 0.956 |
| `slhdsa-sign/slhdsa-sha2-256s/deterministic-32` | — | — | — | 0.946 | — |

</details>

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

### Limits of the v0.14 survey

- The Apple M1 Pro lane.
- OpenSSL peers. Both runs ran the provider targets with `openssl=false`, and `openssl_primitives` needs OpenSSL 4.0.3.
  The last OpenSSL measurements are in the
  [November 24, 2026 record](https://github.com/loadingalias/rscrypto/blob/989c1e9f6444dddebac33273c8d0541930003b29/benchmark_results/OVERVIEW.md#november-24-2026-performance-measurements).
- The targets outside `all`: `blake3_file`, `mldsa_portable`, `slhdsa_portable`, `storage_record`, and `structural`.
