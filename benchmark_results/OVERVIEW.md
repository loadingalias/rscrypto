# Benchmark overview

## v0.16 development measurements

[Bench 51848772062](https://github.com/loadingalias/rscrypto/actions/runs/51848772062) measured [`82fc0893`](https://github.com/loadingalias/rscrypto/commit/82fc0893d1c07b0a964fb7ab40ed7b90a14194b7) on 2026-12-25.
The survey covers 11,296 comparisons across five platforms, including 2,300 TLS and QUIC provider comparisons.
In 933 cases, the rscrypto median exceeded the fastest external median by more than 3%.
The [operation tables](#ratios-by-operation) list each of these results.

The release adds [changes after the survey](https://github.com/loadingalias/rscrypto/compare/82fc0893d1c07b0a964fb7ab40ed7b90a14194b7...v0.16.0).
These include stack cleanup, more RSA key sizes, caller-owned P-256 and Ed25519 key pairs, certificate error handling and the Internet checksum.
HMAC and standalone Poly1305 verification also changed how they clear a computed tag.
The survey gives no timings for these changes.

### Measurement sources

The campaign used the [default catalog](https://github.com/loadingalias/rscrypto/blob/82fc0893d1c07b0a964fb7ab40ed7b90a14194b7/.config/benchmark-matrix.json) and `nightly-2026-10-24`.
The [settings](https://github.com/loadingalias/rscrypto/blob/82fc0893d1c07b0a964fb7ab40ed7b90a14194b7/.config/criterion.json) specify 20 samples, 100 ms of warm-up and 400 ms of measurement per case.
The [scorecard](https://github.com/loadingalias/rscrypto/actions/runs/51848772062/artifacts/17875327269) compares medians for [equivalent operations](../docs/benchmarking.md#comparison-rules).
GitHub retains the scorecard for 30 days.

Each ratio divides the fastest external median by the rscrypto median. At 0.80, rscrypto took 25% longer.
One run on each host gives point estimates. The survey did not control host load or temperature.
It excludes Apple Silicon, POWER, IBM Z, RISC-V, OpenSSL and benchmarks outside the default set.

### Primary operations

The catalog identifies the primary operations. A ratio above 1.05 counts as faster and a ratio below 0.95 counts as slower.
The remaining ratios count as ties. The final column gives the geometric mean of the ratios.

| Platform | Primary points | Faster | Tie | Slower | Geometric mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intel Linux | 1,032 | 707 | 243 | 82 | 1.44 |
| AMD Linux | 1,032 | 699 | 285 | 48 | 1.45 |
| Intel Windows | 1,032 | 760 | 200 | 72 | 1.53 |
| AMD Windows | 1,032 | 770 | 204 | 58 | 1.52 |
| Arm64 Linux | 1,032 | 665 | 310 | 57 | 1.43 |
| Total | 5,160 | 3,601 | 1,242 | 317 | 1.47 |

### All operations

The [3% target](../docs/specs/promises.md#the-promises) applies to every comparison, including setup, streaming and batch operations.
The [scorer](../docs/benchmarking.md#scorecard) derives ratio bounds from the two medians’ confidence intervals.
In 884 comparisons, the upper ratio bound was below 0.97. These count as losses.
Another 49 medians missed the target with an upper bound of at least 0.97.

| Platform | Comparisons | Losses | Median only | Lowest ratio |
| --- | ---: | ---: | ---: | ---: |
| Intel Linux | 2,266 | 188 | 12 | 0.547 |
| AMD Linux | 2,266 | 164 | 4 | 0.416 |
| Intel Windows | 2,266 | 200 | 8 | 0.532 |
| AMD Windows | 2,266 | 148 | 17 | 0.151 |
| Arm64 Linux | 2,232 | 184 | 8 | 0.177 |
| Total | 11,296 | 884 | 49 | 0.151 |

### Changes since v0.15

This table compares [v0.15](https://github.com/loadingalias/rscrypto/blob/v0.15.0/benchmark_results/OVERVIEW.md#v015-release-measurements) with the December 25 survey.
Each pair has the same platform, operation, input and set of peers.
The new survey adds 110 comparisons. Differences between runs do not identify a cause.

| Workload | Matched points | v0.15 losses | December 25 losses |
| --- | ---: | ---: | ---: |
| BLAKE3 | 1,585 | 75 | 35 |
| AEAD | 1,045 | 57 | 34 |
| RSA | 235 | 36 | 34 |
| TLS and QUIC providers | 2,300 | 230 | 184 |
| All matched operations | 11,186 | 1,113 | 884 |

### TLS and QUIC provider

Each provider uses the same rustls build. The provider counts exclude standalone QUIC header protection primitives.
The full survey includes those primitives.

| Workload | Comparisons | Losses | Median only | Lowest ratio |
| --- | ---: | ---: | ---: | ---: |
| TLS 1.3 handshakes | 1,140 | 29 | 0 | 0.935 |
| TLS 1.2 handshakes | 450 | 134 | 1 | 0.892 |
| TLS traffic | 360 | 0 | 0 | 1.005 |
| TLS verification, records and key schedule | 245 | 9 | 0 | 0.767 |
| QUIC handshakes and packets | 75 | 0 | 0 | 0.998 |
| QUIC header protection | 30 | 12 | 0 | 0.617 |
| Total | 2,300 | 184 | 1 | 0.617 |

### TLS first flight

[Bench 52157911665](https://github.com/loadingalias/rscrypto/actions/runs/52157911665) measured v0.16.0 on 2026-12-27.
A TLS 1.3 client writes its first ClientHello, with and without Encrypted Client Hello (ECH).
AWS-LC is the only external provider, because ring has no HPKE.
Each cell gives the rscrypto median and the ratio.

| Platform | X25519 | X25519, ECH | X25519MLKEM768 | X25519MLKEM768, ECH |
| --- | ---: | ---: | ---: | ---: |
| Intel Linux | 8.38 µs, 1.058 | 39.70 µs, 1.072 | 24.84 µs, 0.834 | 58.02 µs, 0.955 |
| AMD Linux | 5.68 µs, 1.143 | 29.18 µs, 1.096 | 20.18 µs, 0.934 | 44.31 µs, 1.019 |
| Intel Windows | 8.44 µs, 5.689 | 41.08 µs, 5.823 | 24.63 µs, 3.630 | 58.59 µs, 4.836 |
| AMD Windows | 5.75 µs, 5.829 | 30.53 µs, 5.454 | 20.68 µs, 3.440 | 45.85 µs, 4.461 |
| Arm64 Linux | 7.95 µs, 1.194 | 41.02 µs, 1.113 | 19.81 µs, 0.995 | 53.79 µs, 1.053 |

ML-KEM key generation causes the three losses, all on x86-64 Linux.

### TLS regression checks

[Quick validation 52057753599](https://github.com/loadingalias/rscrypto/actions/runs/52057753599) ran on Arm64 Linux at [`b0f6ad3b`](https://github.com/loadingalias/rscrypto/commit/b0f6ad3b).
It covered 62 cases and 14 comparison points for TLS 1.3 first flights and server certificate verification.
The client wrote a ClientHello with and without Encrypted Client Hello (ECH).
Quick mode checks that each case runs. It gives no performance ranking.

### Ratios by operation

Each row names the catalog comparison, variant and input. The name omits empty fields.
A dagger (†) marks a median outside the 3% target with an upper ratio bound of at least 0.97.
A dash means the median met the target or the comparison does not apply to that platform.
The tables round ratios to three decimal places after classification.

<details>
<summary>TLS and QUIC (193 ratios)</summary>

| Comparison | Intel Linux | AMD Linux | Intel Windows | AMD Windows | Arm64 Linux |
| --- | ---: | ---: | ---: | ---: | ---: |
| `header-protection-construct/aes128` | — | — | — | 0.857 | — |
| `header-protection-construct/aes256` | — | — | — | 0.867 | — |
| `header-protection-construct/chacha20` | — | 0.668 | 0.714 | 0.574 | 0.707 |
| `header-protection-mask/chacha20` | 0.918 | — | 0.916 | — | — |
| `quic-headers/header-protect/AES128-GCM-SHA256/short-pn4` | — | — | 0.644 | 0.617 | — |
| `quic-headers/header-protect/AES256-GCM-SHA384/short-pn4` | — | — | 0.680 | 0.735 | — |
| `quic-headers/header-protect/CHACHA20-POLY1305-SHA256/short-pn4` | 0.947 | — | 0.910 | — | — |
| `quic-headers/header-unprotect/AES128-GCM-SHA256/short-pn4` | — | — | 0.659 | 0.651 | — |
| `quic-headers/header-unprotect/AES256-GCM-SHA384/short-pn4` | — | — | 0.694 | 0.773 | — |
| `quic-headers/header-unprotect/CHACHA20-POLY1305-SHA256/short-pn4` | 0.945 | — | 0.915 | — | — |
| `tls-handshakes/handshake/rsa3072/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.944 |
| `tls-handshakes/handshake/rsa3072/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.943 |
| `tls-handshakes/handshake/rsa3072/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.941 |
| `tls-handshakes/handshake/rsa3072/X25519MLKEM768/AES128-GCM-SHA256/full` | — | — | — | — | 0.940 |
| `tls-handshakes/handshake/rsa3072/X25519MLKEM768/AES256-GCM-SHA384/full` | — | — | — | — | 0.943 |
| `tls-handshakes/handshake/rsa3072/X25519MLKEM768/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.941 |
| `tls-handshakes/handshake/rsa3072/secp256r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.941 |
| `tls-handshakes/handshake/rsa3072/secp256r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.942 |
| `tls-handshakes/handshake/rsa3072/secp256r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.943 |
| `tls-handshakes/handshake/rsa3072/secp384r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.948 |
| `tls-handshakes/handshake/rsa3072/secp384r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.950 |
| `tls-handshakes/handshake/rsa3072/secp384r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.948 |
| `tls-handshakes/intermediate/rsa3072/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.945 |
| `tls-handshakes/rsa/rsa3072-sha384/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.942 |
| `tls-handshakes/rsa/rsa3072-sha384/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.943 |
| `tls-handshakes/rsa/rsa3072-sha384/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.942 |
| `tls-handshakes/rsa/rsa3072-sha512/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.941 |
| `tls-handshakes/rsa/rsa3072-sha512/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.944 |
| `tls-handshakes/rsa/rsa3072-sha512/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.942 |
| `tls-handshakes/rsa/rsa4096-sha384/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.935 |
| `tls-handshakes/rsa/rsa4096-sha384/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.936 |
| `tls-handshakes/rsa/rsa4096-sha384/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.936 |
| `tls-handshakes/rsa/rsa4096-sha512/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.935 |
| `tls-handshakes/rsa/rsa4096-sha512/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.936 |
| `tls-handshakes/rsa/rsa4096-sha512/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.935 |
| `tls-handshakes/rsa/rsa4096/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.935 |
| `tls-handshakes/rsa/rsa4096/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.938 |
| `tls-handshakes/rsa/rsa4096/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.935 |
| `tls-handshakes/server-auth/rsa3072/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.951 |
| `tls-server-verifier/verify/github.com/debian` | — | 0.962 | — | — | — |
| `tls-server-verifier/verify/github.com/fedora` | — | 0.958 | — | — | — |
| `tls12-handshakes/handshake/ed25519/X25519/AES128-GCM-SHA256/resumed` | 0.965 | 0.953 | 0.957 | — | — |
| `tls12-handshakes/handshake/ed25519/X25519/AES256-GCM-SHA384/resumed` | 0.907 | 0.941 | 0.898 | — | — |
| `tls12-handshakes/handshake/ed25519/X25519/CHACHA20-POLY1305-SHA256/resumed` | — | 0.969† | 0.954 | — | — |
| `tls12-handshakes/handshake/ed25519/secp256r1/AES128-GCM-SHA256/resumed` | 0.967 | 0.935 | 0.952 | — | — |
| `tls12-handshakes/handshake/ed25519/secp256r1/AES256-GCM-SHA384/resumed` | 0.900 | 0.953 | 0.903 | — | — |
| `tls12-handshakes/handshake/ed25519/secp256r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.969 | 0.953 | — | — |
| `tls12-handshakes/handshake/ed25519/secp384r1/AES128-GCM-SHA256/resumed` | 0.965 | 0.952 | 0.951 | — | — |
| `tls12-handshakes/handshake/ed25519/secp384r1/AES256-GCM-SHA384/resumed` | 0.906 | 0.942 | 0.898 | — | — |
| `tls12-handshakes/handshake/ed25519/secp384r1/CHACHA20-POLY1305-SHA256/resumed` | — | — | 0.952 | — | — |
| `tls12-handshakes/handshake/p256/X25519/AES128-GCM-SHA256/resumed` | 0.964 | 0.936 | 0.948 | — | — |
| `tls12-handshakes/handshake/p256/X25519/AES256-GCM-SHA384/resumed` | 0.903 | 0.943 | 0.900 | — | — |
| `tls12-handshakes/handshake/p256/X25519/CHACHA20-POLY1305-SHA256/resumed` | — | 0.962 | 0.953 | — | — |
| `tls12-handshakes/handshake/p256/secp256r1/AES128-GCM-SHA256/resumed` | 0.964 | 0.933 | 0.950 | — | — |
| `tls12-handshakes/handshake/p256/secp256r1/AES256-GCM-SHA384/resumed` | 0.898 | 0.948 | 0.897 | — | — |
| `tls12-handshakes/handshake/p256/secp256r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.965 | 0.949 | — | — |
| `tls12-handshakes/handshake/p256/secp384r1/AES128-GCM-SHA256/resumed` | 0.965 | 0.937 | 0.940 | — | — |
| `tls12-handshakes/handshake/p256/secp384r1/AES256-GCM-SHA384/resumed` | 0.904 | 0.946 | 0.904 | — | — |
| `tls12-handshakes/handshake/p256/secp384r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.959 | 0.953 | — | — |
| `tls12-handshakes/handshake/p384/X25519/AES128-GCM-SHA256/resumed` | — | 0.943 | 0.955 | — | — |
| `tls12-handshakes/handshake/p384/X25519/AES256-GCM-SHA384/resumed` | 0.895 | 0.938 | 0.897 | — | — |
| `tls12-handshakes/handshake/p384/X25519/CHACHA20-POLY1305-SHA256/resumed` | — | 0.951 | 0.957 | — | — |
| `tls12-handshakes/handshake/p384/secp256r1/AES128-GCM-SHA256/resumed` | — | 0.943 | 0.958 | — | — |
| `tls12-handshakes/handshake/p384/secp256r1/AES256-GCM-SHA384/resumed` | 0.892 | 0.942 | 0.902 | — | — |
| `tls12-handshakes/handshake/p384/secp256r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.959 | 0.956 | — | — |
| `tls12-handshakes/handshake/p384/secp384r1/AES128-GCM-SHA256/resumed` | 0.964 | 0.948 | 0.953 | — | — |
| `tls12-handshakes/handshake/p384/secp384r1/AES256-GCM-SHA384/resumed` | 0.900 | 0.960 | 0.897 | — | — |
| `tls12-handshakes/handshake/p384/secp384r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.959 | 0.953 | — | — |
| `tls12-handshakes/handshake/rsa2048/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.946 |
| `tls12-handshakes/handshake/rsa2048/X25519/AES128-GCM-SHA256/resumed` | 0.966 | 0.952 | 0.948 | — | — |
| `tls12-handshakes/handshake/rsa2048/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.946 |
| `tls12-handshakes/handshake/rsa2048/X25519/AES256-GCM-SHA384/resumed` | 0.905 | 0.943 | 0.899 | — | — |
| `tls12-handshakes/handshake/rsa2048/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.945 |
| `tls12-handshakes/handshake/rsa2048/X25519/CHACHA20-POLY1305-SHA256/resumed` | — | 0.953 | 0.955 | — | — |
| `tls12-handshakes/handshake/rsa2048/secp256r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.949 |
| `tls12-handshakes/handshake/rsa2048/secp256r1/AES128-GCM-SHA256/resumed` | 0.959 | 0.933 | 0.948 | — | — |
| `tls12-handshakes/handshake/rsa2048/secp256r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.948 |
| `tls12-handshakes/handshake/rsa2048/secp256r1/AES256-GCM-SHA384/resumed` | 0.904 | 0.952 | 0.905 | — | — |
| `tls12-handshakes/handshake/rsa2048/secp256r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.948 |
| `tls12-handshakes/handshake/rsa2048/secp256r1/CHACHA20-POLY1305-SHA256/resumed` | 0.965 | 0.959 | 0.953 | — | — |
| `tls12-handshakes/handshake/rsa2048/secp384r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.962 |
| `tls12-handshakes/handshake/rsa2048/secp384r1/AES128-GCM-SHA256/resumed` | 0.955 | 0.930 | 0.959 | — | — |
| `tls12-handshakes/handshake/rsa2048/secp384r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.963 |
| `tls12-handshakes/handshake/rsa2048/secp384r1/AES256-GCM-SHA384/resumed` | 0.899 | 0.933 | 0.902 | — | — |
| `tls12-handshakes/handshake/rsa2048/secp384r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.962 |
| `tls12-handshakes/handshake/rsa2048/secp384r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.946 | 0.961 | — | — |
| `tls12-handshakes/handshake/rsa3072/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.939 |
| `tls12-handshakes/handshake/rsa3072/X25519/AES128-GCM-SHA256/resumed` | — | 0.950 | 0.955 | — | — |
| `tls12-handshakes/handshake/rsa3072/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.939 |
| `tls12-handshakes/handshake/rsa3072/X25519/AES256-GCM-SHA384/resumed` | 0.903 | 0.947 | 0.896 | — | — |
| `tls12-handshakes/handshake/rsa3072/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.939 |
| `tls12-handshakes/handshake/rsa3072/X25519/CHACHA20-POLY1305-SHA256/resumed` | — | 0.967 | 0.955 | — | — |
| `tls12-handshakes/handshake/rsa3072/secp256r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.941 |
| `tls12-handshakes/handshake/rsa3072/secp256r1/AES128-GCM-SHA256/resumed` | 0.964 | 0.951 | 0.951 | — | — |
| `tls12-handshakes/handshake/rsa3072/secp256r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.940 |
| `tls12-handshakes/handshake/rsa3072/secp256r1/AES256-GCM-SHA384/resumed` | 0.907 | 0.949 | 0.902 | — | — |
| `tls12-handshakes/handshake/rsa3072/secp256r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.940 |
| `tls12-handshakes/handshake/rsa3072/secp256r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.967 | 0.959 | — | — |
| `tls12-handshakes/handshake/rsa3072/secp384r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.946 |
| `tls12-handshakes/handshake/rsa3072/secp384r1/AES128-GCM-SHA256/resumed` | 0.960 | 0.931 | 0.956 | — | — |
| `tls12-handshakes/handshake/rsa3072/secp384r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.949 |
| `tls12-handshakes/handshake/rsa3072/secp384r1/AES256-GCM-SHA384/resumed` | 0.902 | 0.946 | 0.900 | — | — |
| `tls12-handshakes/handshake/rsa3072/secp384r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.948 |
| `tls12-handshakes/handshake/rsa3072/secp384r1/CHACHA20-POLY1305-SHA256/resumed` | — | 0.962 | 0.952 | — | — |
| `tls12-prf/prf/AES256-GCM-SHA384/finished` | 0.778 | 0.877 | 0.767 | 0.865 | 0.828 |
| `tls12-prf/prf/AES256-GCM-SHA384/key-expansion` | 0.946 | — | 0.933 | — | — |

</details>

<details>
<summary>BLAKE3 (50 ratios)</summary>

| Comparison | Intel Linux | AMD Linux | Intel Windows | AMD Windows | Arm64 Linux |
| --- | ---: | ---: | ---: | ---: | ---: |
| `blake3-derive-key/1` | — | — | 0.939 | — | — |
| `blake3-keyed/1` | — | — | 0.961 | 0.966 | — |
| `blake3-keyed/32` | — | — | — | 0.967 | 0.964 |
| `blake3-merge-level/1` | 0.943 | 0.961 | 0.935 | 0.916 | 0.918 |
| `blake3-ordered/derive-context/oneshot/bulk-4096-suffix-60` | — | — | — | 0.964† | — |
| `blake3-ordered/plain/oneshot/prefix-1-bulk-1024` | — | — | — | 0.971† | — |
| `blake3-ordered/plain/single-update/chunks-4-tail-70` | — | 0.962 | — | 0.966† | — |
| `blake3-ordered/plain/two-update/prefix-1023-bulk-1024` | — | — | — | 0.963† | — |
| `blake3-parallel-derive-key/1` | — | — | 0.939 | 0.965 | — |
| `blake3-parallel-derive-key/1048576` | — | — | 0.969† | — | — |
| `blake3-parallel-derive-key/32` | — | — | — | 0.969† | — |
| `blake3-parallel-derive-key/65536` | — | — | — | 0.763† | — |
| `blake3-parallel-hash/65536` | — | — | — | 0.886† | — |
| `blake3-parallel-keyed/1` | — | — | 0.968 | 0.962 | — |
| `blake3-parallel-keyed/1025` | 0.967† | — | — | — | — |
| `blake3-parallel-keyed/262144` | — | — | 0.968† | — | — |
| `blake3-parallel-keyed/32` | — | — | — | 0.960 | — |
| `blake3-parallel-keyed/65` | — | — | — | 0.969† | — |
| `blake3-parallel-keyed/65536` | — | — | — | 0.887† | — |
| `blake3-parallel-update-reader/65536` | — | 0.953 | — | 0.948 | — |
| `blake3-parallel-update-reader/65537` | — | 0.951 | — | 0.969† | — |
| `blake3-parallel-update-reader/8388608` | — | — | 0.877 | 0.917 | — |
| `blake3-parallel-xof/0` | 0.943 | — | — | 0.513 | 0.952 |
| `blake3-parallel-xof/65536` | — | — | — | 0.852† | — |
| `blake3-subtree-update-reader/65536` | — | 0.952 | — | 0.963 | — |
| `blake3-update-reader/65536` | — | 0.953 | — | 0.964 | — |
| `blake3-update-reader/65537` | — | 0.951 | — | 0.965 | — |
| `blake3-update-reader/8388608` | — | — | 0.896 | 0.916 | — |
| `blake3-xof-output/1024` | 0.968† | — | — | — | — |
| `blake3-xof/0` | 0.938 | — | — | 0.511 | 0.964 |

</details>

<details>
<summary>Checksums and fast hashes (411 ratios)</summary>

| Comparison | Intel Linux | AMD Linux | Intel Windows | AMD Windows | Arm64 Linux |
| --- | ---: | ---: | ---: | ---: | ---: |
| `adler32/0` | — | — | 0.850 | — | — |
| `adler32/1024` | 0.962 | 0.866 | 0.823 | 0.900 | 0.769 |
| `adler32/1048576` | — | 0.946 | — | 0.966 | — |
| `adler32/128` | 0.966 | 0.761 | 0.959 | 0.751 | 0.646 |
| `adler32/15` | — | 0.840 | — | 0.882 | 0.759 |
| `adler32/16` | — | — | — | 0.961 | 0.780 |
| `adler32/16384` | — | 0.816 | — | 0.808 | — |
| `adler32/256` | — | — | 0.864 | 0.776 | 0.776 |
| `adler32/262144` | — | 0.823 | — | 0.832 | — |
| `adler32/32` | 0.821 | 0.836 | 0.771 | 0.831 | — |
| `adler32/4096` | 0.889 | 0.803 | 0.931 | 0.790 | 0.969† |
| `adler32/512` | 0.926 | — | 0.927 | — | 0.784 |
| `adler32/64` | — | 0.834 | — | 0.926 | 0.598 |
| `adler32/65536` | — | 0.795 | — | 0.814 | — |
| `crc-streaming/crc32/64B` | — | — | — | — | 0.770 |
| `crc-streaming/crc32c/4096B` | — | 0.971† | — | — | — |
| `crc-streaming/crc32c/64B` | — | — | — | — | 0.681 |
| `crc/crc32/1024` | 0.934 | 0.892 | 0.933 | 0.882 | 0.859 |
| `crc/crc32/256` | 0.896 | 0.751 | 0.908 | 0.831 | 0.739 |
| `crc/crc32/32` | 0.696 | 0.592 | 0.731 | 0.593 | — |
| `crc/crc32/4096` | — | 0.967 | — | 0.963 | 0.851 |
| `crc/crc32/64` | 0.762 | 0.532 | 0.691 | 0.540 | 0.697 |
| `crc/crc32c/1024` | — | 0.827 | — | 0.701 | — |
| `crc/crc32c/16384` | 0.970† | — | — | — | — |
| `crc/crc32c/256` | — | 0.823 | — | 0.607 | — |
| `crc/crc32c/262144` | 0.722 | — | — | — | — |
| `crc/crc32c/32` | — | — | — | 0.822 | — |
| `crc/crc32c/4096` | — | 0.857 | — | 0.848 | — |
| `crc/crc32c/64` | 0.904 | 0.902 | 0.686 | 0.669 | 0.803 |
| `crc/crc32c/65536` | 0.754 | — | — | — | — |
| `rapidhash-buildhasher/0` | — | 0.801 | 0.701 | 0.789 | — |
| `rapidhash-buildhasher/1` | 0.796 | 0.717 | 0.711 | 0.724 | 0.821 |
| `rapidhash-buildhasher/256` | 0.911 | 0.930 | 0.937† | 0.834 | 0.958 |
| `rapidhash-buildhasher/32` | — | 0.779 | — | — | — |
| `rapidhash-buildhasher/64` | — | — | — | — | 0.963 |
| `rapidhash-hash-one/str-14` | 0.744 | 0.416 | 0.532 | 0.415 | 0.615 |
| `rapidhash-hash-one/u64` | — | — | — | — | 0.177 |
| `rapidhash-hashmap/insert-32` | — | — | 0.893 | 0.713 | — |
| `rapidhash-random-state/16` | 0.653 | 0.663 | 0.568 | 0.560 | 0.752 |
| `rapidhash-random-state/8` | 0.672 | 0.663 | 0.568 | 0.559 | 0.752 |
| `rapidhash-stream/chunk-64/1048576` | — | 0.962 | — | — | — |
| `rapidhash-stream/chunk-64/262144` | — | 0.970† | — | — | — |
| `rapidhash-stream/chunk-64/32` | — | — | — | — | 0.812 |
| `rapidhash-stream/chunk-64/64` | — | — | — | — | 0.935 |
| `rapidhash-stream/one-write/32` | — | — | — | — | 0.798 |
| `rapidhash-stream/one-write/64` | — | — | — | — | 0.893 |
| `rapidhash/0` | 0.749 | 0.667 | 0.775 | 0.567 | — |
| `rapidhash/1` | 0.809 | 0.952 | 0.835 | 0.852 | — |
| `rapidhash/256` | 0.960† | — | — | — | 0.960 |
| `xxh3-baseline-build/xxh3-128/1024` | — | — | — | — | 0.968 |
| `xxh3-baseline-build/xxh3-128/1048576` | — | — | — | — | 0.812 |
| `xxh3-baseline-build/xxh3-128/128` | — | — | — | 0.969† | 0.971† |
| `xxh3-baseline-build/xxh3-128/129` | — | — | — | 0.969† | — |
| `xxh3-baseline-build/xxh3-128/16` | 0.900 | — | — | — | — |
| `xxh3-baseline-build/xxh3-128/16384` | — | — | — | — | 0.812 |
| `xxh3-baseline-build/xxh3-128/17` | 0.933 | 0.944 | 0.968 | 0.953 | — |
| `xxh3-baseline-build/xxh3-128/240` | — | — | 0.950 | 0.969† | — |
| `xxh3-baseline-build/xxh3-128/241` | — | — | — | 0.811 | — |
| `xxh3-baseline-build/xxh3-128/256` | — | — | — | 0.822 | — |
| `xxh3-baseline-build/xxh3-128/262144` | — | — | — | — | 0.807 |
| `xxh3-baseline-build/xxh3-128/4096` | — | — | — | — | 0.830 |
| `xxh3-baseline-build/xxh3-128/65536` | — | — | — | — | 0.806 |
| `xxh3-baseline-build/xxh3-64/0` | 0.913 | — | 0.687 | — | — |
| `xxh3-baseline-build/xxh3-64/1` | 0.932 | 0.899 | 0.937 | 0.870 | 0.924 |
| `xxh3-baseline-build/xxh3-64/1024` | — | — | — | 0.953 | — |
| `xxh3-baseline-build/xxh3-64/1048576` | — | — | — | — | 0.817 |
| `xxh3-baseline-build/xxh3-64/128` | 0.929 | 0.938 | 0.951 | 0.944 | — |
| `xxh3-baseline-build/xxh3-64/16` | 0.835 | 0.792 | 0.888 | 0.931 | — |
| `xxh3-baseline-build/xxh3-64/16384` | — | — | — | — | 0.815 |
| `xxh3-baseline-build/xxh3-64/17` | 0.799 | 0.795 | 0.866 | 0.887 | — |
| `xxh3-baseline-build/xxh3-64/240` | — | — | — | — | 0.948 |
| `xxh3-baseline-build/xxh3-64/241` | 0.931 | — | — | 0.788 | — |
| `xxh3-baseline-build/xxh3-64/256` | 0.924 | — | — | 0.794 | — |
| `xxh3-baseline-build/xxh3-64/262144` | — | — | — | — | 0.807 |
| `xxh3-baseline-build/xxh3-64/32` | 0.935 | — | — | — | — |
| `xxh3-baseline-build/xxh3-64/4096` | — | — | — | — | 0.838 |
| `xxh3-baseline-build/xxh3-64/64` | 0.834 | — | 0.936 | — | — |
| `xxh3-baseline-build/xxh3-64/65536` | — | — | — | — | 0.807 |
| `xxh3-buildhasher/0` | — | — | — | 0.151 | — |
| `xxh3-buildhasher/1` | — | — | — | — | 0.936 |
| `xxh3-buildhasher/1024` | 0.862 | 0.744 | 0.737 | 0.646 | 0.701 |
| `xxh3-buildhasher/1048576` | 0.879 | 0.824 | 0.679 | 0.539 | 0.816 |
| `xxh3-buildhasher/16384` | 0.818 | 0.829 | 0.586 | 0.562 | 0.787 |
| `xxh3-buildhasher/256` | — | 0.848 | 0.891 | 0.767 | 0.642 |
| `xxh3-buildhasher/262144` | 0.893 | 0.839 | 0.647 | 0.541 | 0.805 |
| `xxh3-buildhasher/32` | — | 0.935 | — | — | — |
| `xxh3-buildhasher/4096` | 0.792 | 0.795 | 0.615 | 0.616 | 0.756 |
| `xxh3-buildhasher/64` | — | 0.962 | — | — | — |
| `xxh3-buildhasher/65536` | 0.872 | 0.830 | 0.654 | 0.543 | 0.801 |
| `xxh3-v4-build/xxh3-128/0` | 0.857 | — | 0.888 | — | — |
| `xxh3-v4-build/xxh3-128/1` | 0.896 | 0.905 | 0.926 | 0.942 | — |
| `xxh3-v4-build/xxh3-128/1024` | — | — | — | 0.797 | — |
| `xxh3-v4-build/xxh3-128/128` | 0.970† | 0.926 | — | 0.940 | — |
| `xxh3-v4-build/xxh3-128/129` | 0.874 | 0.828 | 0.854 | 0.782 | — |
| `xxh3-v4-build/xxh3-128/16` | 0.788 | 0.954 | — | 0.890 | — |
| `xxh3-v4-build/xxh3-128/17` | 0.877 | 0.906 | 0.871 | 0.925 | — |
| `xxh3-v4-build/xxh3-128/240` | — | — | 0.971† | 0.922 | — |
| `xxh3-v4-build/xxh3-128/241` | — | — | 0.965 | — | — |
| `xxh3-v4-build/xxh3-128/32` | 0.872 | — | — | — | — |
| `xxh3-v4-build/xxh3-128/4096` | — | 0.958 | 0.944 | — | — |
| `xxh3-v4-build/xxh3-128/64` | — | 0.957 | — | — | — |
| `xxh3-v4-build/xxh3-64/0` | 0.914 | — | 0.661 | — | — |
| `xxh3-v4-build/xxh3-64/1` | 0.828 | — | 0.766 | 0.965 | — |
| `xxh3-v4-build/xxh3-64/1024` | 0.963† | — | 0.967† | 0.880 | — |
| `xxh3-v4-build/xxh3-64/128` | 0.961 | 0.937 | 0.956 | 0.938 | — |
| `xxh3-v4-build/xxh3-64/129` | 0.560 | 0.867 | 0.587 | 0.869 | — |
| `xxh3-v4-build/xxh3-64/16` | 0.752 | 0.925 | 0.695 | 0.926 | — |
| `xxh3-v4-build/xxh3-64/17` | 0.739 | 0.899 | 0.813 | 0.892 | — |
| `xxh3-v4-build/xxh3-64/240` | 0.902 | 0.951 | 0.873 | 0.941 | — |
| `xxh3-v4-build/xxh3-64/241` | — | 0.918 | — | 0.962 | — |
| `xxh3-v4-build/xxh3-64/256` | — | 0.917 | 0.948 | — | — |
| `xxh3-v4-build/xxh3-64/32` | 0.934 | — | — | — | — |
| `xxh3-v4-build/xxh3-64/4096` | 0.958 | — | — | — | — |
| `xxh3-v4-build/xxh3-64/64` | 0.547 | 0.928 | 0.536 | 0.857 | — |
| `xxh3/xxh3-128/1024` | 0.890 | — | 0.892 | 0.525 | 0.968 |
| `xxh3/xxh3-128/1048576` | — | 0.911 | — | — | 0.812 |
| `xxh3/xxh3-128/128` | — | 0.968 | — | 0.969† | 0.971† |
| `xxh3/xxh3-128/129` | — | — | — | 0.969† | — |
| `xxh3/xxh3-128/16` | 0.900 | — | — | — | — |
| `xxh3/xxh3-128/16384` | — | — | — | — | 0.812 |
| `xxh3/xxh3-128/17` | 0.933 | 0.944 | 0.968 | 0.953 | — |
| `xxh3/xxh3-128/240` | — | — | 0.950 | 0.969† | — |
| `xxh3/xxh3-128/241` | 0.921 | 0.792 | 0.916 | 0.585 | — |
| `xxh3/xxh3-128/256` | 0.910 | 0.799 | 0.957 | 0.590 | — |
| `xxh3/xxh3-128/262144` | — | — | 0.959 | — | 0.807 |
| `xxh3/xxh3-128/4096` | 0.965† | 0.898 | 0.948 | 0.776 | 0.830 |
| `xxh3/xxh3-128/65536` | — | — | — | — | 0.806 |
| `xxh3/xxh3-64/0` | 0.912 | — | 0.687 | — | — |
| `xxh3/xxh3-64/1` | 0.932 | 0.892 | 0.937 | 0.867 | 0.924 |
| `xxh3/xxh3-64/1024` | — | — | — | 0.486 | — |
| `xxh3/xxh3-64/1048576` | — | 0.964 | — | — | 0.817 |
| `xxh3/xxh3-64/128` | 0.928 | 0.932 | 0.951 | 0.936 | — |
| `xxh3/xxh3-64/16` | 0.828 | 0.787 | 0.883 | 0.923 | — |
| `xxh3/xxh3-64/16384` | — | — | — | — | 0.815 |
| `xxh3/xxh3-64/17` | 0.748 | 0.795 | 0.866 | 0.887 | — |
| `xxh3/xxh3-64/240` | — | — | — | — | 0.948 |
| `xxh3/xxh3-64/241` | 0.817 | 0.802 | 0.830 | 0.497 | — |
| `xxh3/xxh3-64/256` | 0.819 | 0.802 | 0.855 | 0.507 | — |
| `xxh3/xxh3-64/262144` | — | — | 0.959 | — | 0.807 |
| `xxh3/xxh3-64/32` | 0.869 | — | — | — | — |
| `xxh3/xxh3-64/4096` | 0.928 | — | 0.963† | 0.851 | 0.838 |
| `xxh3/xxh3-64/64` | 0.834 | — | 0.935 | — | — |
| `xxh3/xxh3-64/65536` | — | — | — | — | 0.807 |
| `xxh32-stream/chunk-64/0` | 0.768 | — | 0.750 | 0.857 | 0.845 |
| `xxh32-stream/chunk-64/1` | — | 0.872 | — | — | 0.697 |
| `xxh32-stream/chunk-64/1024` | 0.965† | — | 0.969 | — | — |
| `xxh32-stream/chunk-64/15` | — | — | — | — | 0.825 |
| `xxh32-stream/chunk-64/16` | — | 0.964 | — | 0.909 | 0.857 |
| `xxh32-stream/chunk-64/32` | — | — | — | 0.933 | 0.892 |
| `xxh32-stream/chunk-64/64` | — | 0.890 | — | — | 0.930 |
| `xxh32/0` | 0.669 | 0.639 | 0.553 | 0.668 | 0.839 |
| `xxh32/1` | 0.880 | — | 0.772 | 0.954 | 0.771 |
| `xxh32/15` | — | — | 0.818 | — | — |
| `xxh32/16` | — | — | 0.880 | — | — |
| `xxh64-stream/chunk-64/0` | — | — | — | — | 0.731 |
| `xxh64-stream/chunk-64/1024` | 0.944 | — | — | — | — |
| `xxh64-stream/chunk-64/31` | — | — | — | — | 0.964 |
| `xxh64-stream/chunk-64/32` | — | — | — | 0.794 | 0.935 |
| `xxh64-stream/chunk-64/64` | — | — | — | 0.828 | 0.903 |
| `xxh64/0` | 0.942 | 0.902 | 0.952 | — | 0.858 |
| `xxh64/1` | — | — | — | — | 0.787 |
| `xxh64/1024` | 0.879 | — | — | — | — |
| `xxh64/16384` | — | — | — | — | 0.832 |
| `xxh64/31` | 0.951 | — | — | — | 0.962 |
| `xxh64/32` | — | 0.959 | — | — | 0.940 |
| `xxh64/4096` | — | — | — | — | 0.968† |
| `xxh64/64` | — | 0.952 | — | 0.962 | — |
| `xxh64/65536` | — | — | — | — | 0.970† |

</details>

<details>
<summary>Other primitives (279 ratios)</summary>

| Comparison | Intel Linux | AMD Linux | Intel Windows | AMD Windows | Arm64 Linux |
| --- | ---: | ---: | ---: | ---: | ---: |
| `aead-construct-encrypt/aegis-256/1024` | — | — | — | 0.928 | — |
| `aead-construct-encrypt/aegis-256/64` | — | 0.946 | 0.940 | 0.911 | 0.907 |
| `aead-decrypt/aegis-256/0` | — | — | — | — | 0.894 |
| `aead-decrypt/aegis-256/1` | — | — | — | — | 0.864 |
| `aead-decrypt/aegis-256/32` | — | — | — | — | 0.950 |
| `aead-decrypt/aegis-256/64` | — | — | — | — | 0.963 |
| `aead-decrypt/aes-128-gcm/0` | — | — | — | 0.407 | — |
| `aead-decrypt/aes-128-gcm/1048576` | 0.947 | — | — | — | 0.967† |
| `aead-decrypt/aes-128-gcm/262144` | 0.911 | — | — | — | — |
| `aead-decrypt/aes-128-gcm/65536` | 0.965 | — | — | — | — |
| `aead-decrypt/aes-256-gcm/0` | — | — | — | 0.425 | — |
| `aead-decrypt/aes-256-gcm/1048576` | 0.968† | 0.942 | — | — | — |
| `aead-decrypt/aes-256-gcm/262144` | 0.969† | 0.928 | — | — | — |
| `aead-decrypt/chacha20-poly1305/0` | — | — | — | 0.695 | — |
| `aead-encrypt/aegis-256/0` | 0.889 | 0.939 | 0.918 | — | 0.907 |
| `aead-encrypt/aegis-256/1` | 0.905 | 0.944 | 0.914 | 0.884 | 0.949 |
| `aead-encrypt/aegis-256/32` | 0.961 | — | 0.951 | 0.966 | 0.964 |
| `aead-encrypt/aes-256-gcm/1048576` | 0.970† | 0.949 | — | — | — |
| `aead-encrypt/aes-256-gcm/262144` | 0.966 | 0.958 | — | — | — |
| `aead-encrypt/chacha20-poly1305/0` | — | — | — | 0.664 | — |
| `argon2/argon2id-owasp/m=19MiB_t=2_p=1` | 0.967† | 0.918 | — | 0.898 | 0.778 |
| `argon2/argon2id-small/m=32_t=2_p=1` | — | — | — | — | 0.905 |
| `argon2id-phc-verify/m=19MiB_t=2_p=1` | — | 0.921 | — | 0.882 | 0.803 |
| `blake2-streaming/blake2b256/64B` | 0.951 | — | 0.908 | — | — |
| `chacha20-rng/next/u32` | — | — | 0.823 | — | 0.782 |
| `chacha20-rng/next/u64` | — | — | 0.896 | — | — |
| `ecdh-agreement-parsed-peer/p384-ecdh` | — | 0.968 | — | — | — |
| `ecdh-parse/p256-ecdh` | 0.959 | — | — | — | — |
| `ecdsa-verify-der-cross-hash-import/ecdsa-p256/verify-der-sha384/0` | 0.837 | 0.754 | 0.769 | 0.777 | 0.970† |
| `ecdsa-verify-der-cross-hash-import/ecdsa-p256/verify-der-sha384/1024` | 0.831 | 0.754 | 0.766 | 0.776 | 0.962 |
| `ecdsa-verify-der-cross-hash-import/ecdsa-p256/verify-der-sha384/16384` | 0.857 | 0.829 | 0.811 | 0.849 | — |
| `ecdsa-verify-der-cross-hash-import/ecdsa-p256/verify-der-sha384/32` | 0.823 | 0.744 | 0.756 | 0.766 | 0.954 |
| `ecdsa-verify-der-import/ecdsa-p256/0` | 0.824 | 0.742 | 0.754 | 0.765 | 0.955 |
| `ecdsa-verify-der-import/ecdsa-p256/1024` | 0.844 | 0.761 | 0.773 | 0.784 | — |
| `ecdsa-verify-der-import/ecdsa-p256/16384` | 0.857 | 0.790 | 0.796 | 0.815 | — |
| `ecdsa-verify-der-import/ecdsa-p256/32` | 0.828 | 0.745 | 0.758 | 0.764 | 0.957 |
| `ecdsa-verify-import/ecdsa-p256/0` | 0.831 | 0.750 | 0.768 | 0.773 | 0.963 |
| `ecdsa-verify-import/ecdsa-p256/1024` | 0.850 | 0.769 | 0.786 | 0.793 | — |
| `ecdsa-verify-import/ecdsa-p256/16384` | 0.863 | 0.798 | 0.808 | 0.828 | — |
| `ecdsa-verify-import/ecdsa-p256/32` | 0.833 | 0.753 | 0.770 | 0.775 | 0.965 |
| `ed25519-sign/16384` | 0.945 | — | — | — | — |
| `hmac-sha2-verify-import/hmac-sha256/1024` | 0.956 | 0.956 | 0.963 | — | — |
| `hmac-sha2-verify-import/hmac-sha256/32` | 0.938 | 0.923 | 0.895 | — | — |
| `hmac-sha2-verify-import/hmac-sha384/1024` | 0.955 | — | 0.970† | — | — |
| `hmac-sha2-verify-import/hmac-sha512/1024` | 0.952 | — | 0.966 | — | — |
| `hmac-sha2-verify-reuse/hmac-sha384/1024` | 0.968 | — | — | — | — |
| `hmac-sha2-verify-reuse/hmac-sha512/1024` | 0.955 | — | 0.963 | — | — |
| `hmac-sha2/hmac-sha384/1024` | 0.943 | — | 0.966 | — | — |
| `hmac-sha2/hmac-sha384/1048576` | 0.897 | — | 0.936 | — | — |
| `hmac-sha2/hmac-sha384/16384` | 0.905 | — | 0.937 | — | — |
| `hmac-sha2/hmac-sha384/262144` | 0.899 | — | 0.937 | — | — |
| `hmac-sha2/hmac-sha384/4096` | 0.913 | — | 0.943 | — | — |
| `hmac-sha2/hmac-sha384/65536` | 0.900 | — | 0.936 | — | — |
| `hmac-sha2/hmac-sha512/1024` | 0.962 | — | 0.964 | — | — |
| `hmac-sha2/hmac-sha512/1048576` | 0.919 | — | 0.935 | — | — |
| `hmac-sha2/hmac-sha512/16384` | 0.924 | — | 0.937 | — | — |
| `hmac-sha2/hmac-sha512/262144` | 0.923 | — | 0.937 | — | — |
| `hmac-sha2/hmac-sha512/4096` | 0.932 | — | 0.943 | — | — |
| `hmac-sha2/hmac-sha512/65536` | 0.926 | — | 0.936 | — | — |
| `hmac-sha3/hmac-sha3-256/1048576` | — | — | — | — | 0.955 |
| `hmac-sha3/hmac-sha3-256/16384` | — | — | — | — | 0.959 |
| `hmac-sha3/hmac-sha3-256/262144` | — | — | — | — | 0.956 |
| `hmac-sha3/hmac-sha3-256/4096` | — | — | — | — | 0.967 |
| `hmac-sha3/hmac-sha3-256/65536` | — | — | — | — | 0.957 |
| `mldsa-keygen/mldsa44/seed-encoded` | 0.745 | 0.732 | 0.937 | 0.831 | 0.647 |
| `mldsa-keygen/mldsa65/seed-encoded` | 0.803 | 0.795 | — | 0.950 | 0.654 |
| `mldsa-keygen/mldsa87/seed-encoded` | 0.844 | 0.809 | — | — | 0.679 |
| `mldsa-verify-import/mldsa44/import-key` | — | — | — | — | 0.836 |
| `mldsa-verify-import/mldsa65/import-key` | — | — | — | — | 0.800 |
| `mldsa-verify-import/mldsa87/import-key` | — | — | — | — | 0.815 |
| `mlkem-decapsulate-import/mlkem1024/import-encoded` | — | — | — | — | 0.772 |
| `mlkem-decapsulate-import/mlkem512/import-encoded` | — | — | — | — | 0.761 |
| `mlkem-decapsulate-import/mlkem768/import-encoded` | — | — | — | — | 0.759 |
| `poly1305/0` | — | — | — | — | 0.672 |
| `poly1305/1024` | — | — | — | — | 0.950 |
| `poly1305/16384` | — | — | — | — | 0.902 |
| `rsa-oaep-decrypt/rsa-2048/decrypt/fresh-entropy` | 0.876 | 0.882 | 0.920 | 0.952 | 0.850 |
| `rsa-oaep-decrypt/rsa-3072/decrypt/fresh-entropy` | — | — | — | — | 0.889 |
| `rsa-oaep-decrypt/rsa-4096/decrypt/fresh-entropy` | — | — | — | — | 0.889 |
| `rsa-pkcs1v15-decrypt/rsa-2048/decrypt/fresh-entropy` | 0.862 | 0.866 | 0.903 | 0.936 | 0.842 |
| `rsa-pkcs1v15-decrypt/rsa-3072/decrypt/fresh-entropy` | — | — | — | — | 0.885 |
| `rsa-pkcs1v15-decrypt/rsa-4096/decrypt/fresh-entropy` | — | — | — | — | 0.889 |
| `rsa-sign-cached-blinding/rsa-2048/sign-pkcs1v15-sha256` | — | — | — | — | 0.924 |
| `rsa-sign-cached-blinding/rsa-2048/sign-pss-sha256` | — | — | — | — | 0.924 |
| `rsa-sign-cached-blinding/rsa-3072/sign-pkcs1v15-sha256` | — | — | — | — | 0.937 |
| `rsa-sign-cached-blinding/rsa-3072/sign-pss-sha256` | — | — | — | — | 0.934 |
| `rsa-sign-cached-blinding/rsa-4096/sign-pkcs1v15-sha256` | — | — | — | — | 0.926 |
| `rsa-sign-cached-blinding/rsa-4096/sign-pss-sha256` | — | — | — | — | 0.926 |
| `rsa-sign/rsa-2048/sign-pkcs1v15-sha256/fresh-entropy` | 0.879 | 0.883 | 0.928 | 0.948 | 0.850 |
| `rsa-sign/rsa-2048/sign-pss-sha256/fresh-entropy` | 0.881 | 0.883 | 0.930 | 0.962 | 0.851 |
| `rsa-sign/rsa-3072/sign-pkcs1v15-sha256/fresh-entropy` | — | — | — | — | 0.888 |
| `rsa-sign/rsa-3072/sign-pss-sha256/fresh-entropy` | — | — | — | — | 0.888 |
| `rsa-sign/rsa-4096/sign-pkcs1v15-sha256/fresh-entropy` | — | — | — | — | 0.889 |
| `rsa-sign/rsa-4096/sign-pss-sha256/fresh-entropy` | — | — | — | — | 0.890 |
| `scrypt-phc-verify/log_n=14_r=8_p=1` | — | — | 0.957 | — | — |
| `scrypt/scrypt-owasp/log_n=17_r=8_p=1` | 0.931 | — | 0.887 | — | — |
| `scrypt/scrypt-small/log_n=10_r=8_p=1` | — | — | 0.918 | — | — |
| `scrypt/scrypt-small/log_n=12_r=8_p=1` | — | — | 0.936 | — | — |
| `scrypt/scrypt-small/log_n=14_r=8_p=1` | — | — | 0.940 | — | — |
| `sha2-streaming/sha384/4096B` | 0.917 | — | — | — | — |
| `sha2-streaming/sha512-256/4096B` | 0.918 | — | — | — | — |
| `sha2-streaming/sha512/4096B` | 0.919 | — | — | — | — |
| `sha2/sha256/0` | — | — | — | 0.516 | — |
| `sha2/sha384/0` | — | — | — | 0.773 | — |
| `sha2/sha384/1024` | 0.920 | — | 0.941 | — | — |
| `sha2/sha384/1048576` | 0.897 | — | 0.920 | — | — |
| `sha2/sha384/16384` | 0.906 | — | 0.920 | — | — |
| `sha2/sha384/256` | 0.955 | — | — | — | — |
| `sha2/sha384/262144` | 0.905 | — | 0.920 | — | — |
| `sha2/sha384/4096` | 0.905 | — | 0.922 | — | — |
| `sha2/sha384/65536` | 0.903 | — | 0.920 | — | — |
| `sha2/sha512-256/1024` | 0.939 | — | — | — | — |
| `sha2/sha512-256/1048576` | 0.927 | — | — | — | — |
| `sha2/sha512-256/16384` | 0.909 | — | — | — | — |
| `sha2/sha512-256/262144` | 0.914 | — | — | — | — |
| `sha2/sha512-256/4096` | 0.908 | — | — | — | — |
| `sha2/sha512-256/65536` | 0.913 | — | — | — | — |
| `sha2/sha512/0` | — | — | — | 0.786 | — |
| `sha2/sha512/1024` | 0.925 | — | 0.938 | — | — |
| `sha2/sha512/1048576` | 0.908 | — | 0.920 | — | — |
| `sha2/sha512/16384` | 0.906 | — | 0.920 | — | — |
| `sha2/sha512/256` | 0.960 | — | — | — | — |
| `sha2/sha512/262144` | 0.901 | — | 0.921 | — | — |
| `sha2/sha512/4096` | 0.907 | — | 0.921 | — | — |
| `sha2/sha512/65536` | 0.905 | — | 0.920 | — | — |
| `siphash13-buildhasher/0` | — | — | — | 0.904 | — |
| `siphash13-buildhasher/1` | — | — | — | 0.927 | — |
| `siphash13-buildhasher/16` | — | — | — | 0.879 | — |
| `siphash13-buildhasher/20` | — | — | — | 0.897 | — |
| `siphash13-buildhasher/32` | — | — | — | 0.901 | — |
| `siphash13-buildhasher/4` | — | 0.970† | — | 0.851 | — |
| `siphash13-buildhasher/64` | — | — | — | 0.937 | — |
| `siphash13-buildhasher/8` | — | — | — | 0.888 | — |
| `siphash13-hash-one/cid-20` | — | 0.967 | 0.898 | — | — |
| `siphash13-hash-one/u64` | — | — | — | — | 0.969† |
| `siphash24/1024` | 0.931 | — | 0.932 | — | — |
| `siphash24/1048576` | 0.917 | — | 0.915 | — | — |
| `siphash24/16384` | 0.919 | — | 0.923 | — | — |
| `siphash24/256` | 0.968 | — | 0.967 | — | — |
| `siphash24/262144` | 0.917 | — | 0.914 | — | — |
| `siphash24/4096` | 0.920 | — | 0.926 | — | — |
| `siphash24/64` | — | — | 0.969† | — | — |
| `siphash24/65536` | 0.916 | — | 0.920 | — | — |
| `siphash24/8` | — | — | — | — | 0.963 |
| `slhdsa-keygen/slhdsa-sha2-256f/fixed-seeds` | — | — | — | 0.966 | — |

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
