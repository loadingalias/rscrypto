# Benchmark overview

## v0.16.1 release measurements

[Bench 52380440709](https://github.com/loadingalias/rscrypto/actions/runs/52380440709) measured [v0.16.1](https://github.com/loadingalias/rscrypto/releases/tag/v0.16.1) on 2026-12-28.
The survey covers 11,316 comparisons across five platforms, including 2,320 TLS and QUIC provider comparisons.
In 748 cases, the rscrypto median exceeded the fastest external median by more than 3%.
The [operation tables](#ratios-by-operation) list each of these results.

No host in the survey has the x86-64 SHA-512 instructions.
So the survey gives no time for the [SHA-512 kernel](../docs/platforms.md#notes-by-primitive) that v0.16.1 corrects.

### Measurement sources

The campaign used the [default catalog](https://github.com/loadingalias/rscrypto/blob/v0.16.1/.config/benchmark-matrix.json) and `nightly-2026-10-24`.
The [settings](https://github.com/loadingalias/rscrypto/blob/v0.16.1/.config/criterion.json) specify 20 samples, 100 ms of warm-up and 400 ms of measurement per case.
The [scorecard](https://github.com/loadingalias/rscrypto/actions/runs/52380440709/artifacts/18088139098) compares medians for [equivalent operations](../docs/benchmarking.md#comparison-rules).
GitHub retains the scorecard for 30 days.

Each ratio divides the fastest external median by the rscrypto median. At 0.80, rscrypto took 25% longer.
One run on each host gives point estimates. The survey did not control host load or temperature.
It excludes Apple Silicon, POWER, IBM Z, RISC-V, OpenSSL and benchmarks outside the default set.

### Primary operations

The catalog identifies the primary operations. A ratio above 1.05 counts as faster and a ratio below 0.95 counts as slower.
The remaining ratios count as ties. The final column gives the geometric mean of the ratios.

| Platform | Primary points | Faster | Tie | Slower | Geometric mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intel Linux | 1,032 | 735 | 242 | 55 | 1.46 |
| AMD Linux | 1,032 | 768 | 217 | 47 | 1.47 |
| Intel Windows | 1,032 | 795 | 175 | 62 | 1.55 |
| AMD Windows | 1,032 | 827 | 140 | 65 | 1.55 |
| Arm64 Linux | 1,032 | 660 | 316 | 56 | 1.42 |
| Total | 5,160 | 3,785 | 1,090 | 285 | 1.49 |

### All operations

The [3% target](../docs/specs/promises.md#the-promises) applies to every comparison, including setup, streaming and batch operations.
The [scorer](../docs/benchmarking.md#scorecard) derives ratio bounds from the two medians’ confidence intervals.
The upper ratio bound fell below 100/103 in 728 comparisons. These count as losses.
Another 20 medians missed the target, but their upper bounds reached or exceeded 100/103.

| Platform | Comparisons | Losses | Median only | Lowest ratio |
| --- | ---: | ---: | ---: | ---: |
| Intel Linux | 2,270 | 131 | 3 | 0.148 |
| AMD Linux | 2,270 | 118 | 3 | 0.150 |
| Intel Windows | 2,270 | 144 | 6 | 0.273 |
| AMD Windows | 2,270 | 162 | 3 | 0.151 |
| Arm64 Linux | 2,236 | 173 | 5 | 0.150 |
| Total | 11,316 | 728 | 20 | 0.148 |

### Faster operations in v0.16.1

v0.16.1 made three groups of operations faster on x86-64:

- BLAKE3 on CPUs with AVX-512
- SHA-384, SHA-512, SHA-512/256 and HMAC with these hashes on CPUs with AVX-512 or AVX2
- Key generation for prepared ML-KEM keys

Each cell gives the change in the rscrypto time, then the ratio before and after the change.
[Bench 52157911665](https://github.com/loadingalias/rscrypto/actions/runs/52157911665) measured v0.16.0 on 2026-12-27 as the baseline.
The row for the resumed handshakes starts from the [December 25 survey](https://github.com/loadingalias/rscrypto/blob/v0.16.0/benchmark_results/OVERVIEW.md#v016-development-measurements), so it also includes the changes of v0.16.0.
Each value is the geometric mean over the inputs of its row.

| Workload | Intel Linux | AMD Linux | Intel Windows | AMD Windows | Arm64 Linux |
| --- | ---: | ---: | ---: | ---: | ---: |
| BLAKE3 up to 4 KiB | −8%, 1.04 → 1.14 | −32%, 1.05 → 1.56 | −10%, 1.00 → 1.11 | −35%, 1.14 → 1.74 | +2%, 1.15 → 1.13 |
| BLAKE3 of 16 KiB | 0%, 1.01 → 1.02 | −2%, 0.99 → 1.02 | −1%, 0.99 → 1.00 | −4%, 0.98 → 1.02 | −1%, 1.74 → 1.75 |
| BLAKE3 from 64 KiB to 1 MiB | 0%, 1.00 → 1.01 | −27%, 1.00 → 1.38 | −1%, 1.00 → 1.00 | +22%, 1.00 → 0.81 | 0%, 1.77 → 1.77 |
| `Blake3::update_reader` | 0%, 1.18 → 1.20 | −23%, 1.01 → 1.33 | −4%, 1.16 → 1.20 | +9%, 0.99 → 0.91 | 0%, 1.73 → 1.73 |
| SHA-384 and SHA-512 up to 112 B | −20%, 1.09 → 1.35 | −17%, 1.17 → 1.42 | −19%, 1.12 → 1.38 | −24%, 1.08 → 1.41 | 0%, 1.12 → 1.11 |
| SHA-384 and SHA-512 from 256 B | −29%, 0.94 → 1.30 | −28%, 0.98 → 1.45 | −28%, 0.99 → 1.37 | −27%, 1.02 → 1.39 | 0%, 1.04 → 1.04 |
| HMAC-SHA-384 and HMAC-SHA-512 up to 64 B | −18%, 1.06 → 1.31 | −15%, 1.13 → 1.32 | −19%, 1.07 → 1.31 | −14%, 1.12 → 1.33 | 0%, 1.11 → 1.10 |
| HMAC-SHA-384 and HMAC-SHA-512 from 256 B | −27%, 0.94 → 1.29 | −28%, 0.99 → 1.36 | −26%, 0.95 → 1.28 | −27%, 1.00 → 1.40 | 0%, 1.02 → 1.03 |
| First flight with X25519MLKEM768 | −18%, 0.83 → 1.01 | −26%, 0.93 → 1.26 | −16%, 3.63 → 4.33 | −27%, 3.44 → 4.65 | −6%, 1.00 → 1.06 |
| TLS 1.2 key derivation (PRF) | −32%, 1.09 → 1.60 | −30%, 1.10 → 1.63 | −30%, 1.09 → 1.60 | −34%, 1.02 → 1.56 | −27%, 1.09 → 1.49 |
| TLS 1.2 resumed handshakes | −9%, 0.95 → 1.04 | −8%, 0.95 → 1.04 | −8%, 0.94 → 1.02 | −8%, 1.01 → 1.10 | −7%, 1.04 → 1.11 |

The BLAKE3 rows cover plain, keyed and key-derivation hashes on one thread.
The first flight with X25519MLKEM768 generates one prepared ML-KEM-768 key pair from fresh randomness.
The `mlkem-ephemeral-share` operation uses one fixed seed, and its times changed by less than 4% since December 25.
The likely reason is that the processor learns the branches of the old sampler for one seed. So those rows do not show the gain.
TLS 1.2 gains because the provider keeps the keyed HMAC state and runs its key schedule once.
The external libraries did not change between the runs, but their times moved by up to 7% in these rows.
Do not read a smaller change as a result.

One group became slower. On AMD Windows, BLAKE3 takes longer from 64 KiB than in v0.16.0 in the benchmark program for one thread: 8.87 µs for `update_reader` of 64 KiB, against 7.36 µs.
On the same host, the program with threads enabled runs the same path on one thread, and takes less time than before: 5.74 µs, against 7.33 µs.
So the speed of the new kernel for more than 16 chunks on Zen 5 depends on the program. The cause is not known.

### Changes since December 25

This table compares the December 25 survey of [`82fc0893`](https://github.com/loadingalias/rscrypto/commit/82fc0893d1c07b0a964fb7ab40ed7b90a14194b7) with v0.16.1.
Each pair has the same platform, operation, input and set of peers.
Both columns use the 100/103 threshold on the unrounded bounds from the two scorecards.
The new survey adds 20 comparisons. Differences between runs do not identify a cause.

| Workload | Matched points | December 25 losses | v0.16.1 losses |
| --- | ---: | ---: | ---: |
| BLAKE3 | 1,585 | 35 | 38 |
| SHA-2 and HMAC-SHA-2 | 610 | 74 | 0 |
| AEAD | 1,045 | 36 | 16 |
| RSA | 235 | 34 | 34 |
| Checksums and fast hashes | 1,701 | 389 | 405 |
| TLS and QUIC providers | 2,300 | 185 | 64 |
| All matched operations | 11,296 | 893 | 728 |

v0.16.0 overwrites the used stack after each call with a secret ([`163c2450`](https://github.com/loadingalias/rscrypto/commit/163c2450)).
Three groups became slower with that change and lose now:

- Key generation for P-256 and P-384 ECDH, on each platform: 31 ns to 93 ns, against 3 ns to 5 ns. The rows time only the range check of a secret scalar. A key agreement takes 27 µs or more.
- Poly1305 on x86-64: 3 ns to 4 ns more for an empty message, and 24 ns to 33 ns more for 1 KiB.
- BLAKE2b with a key on Intel: 5 ns to 21 ns more for up to 256 B. Eight of these rows lose.

### TLS and QUIC provider

Each provider uses the same rustls build. The provider counts exclude standalone QUIC header protection primitives.
The full survey includes those primitives.

| Workload | Comparisons | Losses | Median only | Lowest ratio |
| --- | ---: | ---: | ---: | ---: |
| TLS 1.3 handshakes | 1,140 | 29 | 0 | 0.933 |
| TLS 1.2 handshakes | 450 | 18 | 0 | 0.939 |
| TLS traffic | 360 | 0 | 0 | 0.998 |
| TLS first flight | 20 | 0 | 0 | 1.011 |
| TLS verification, records and key schedule | 245 | 4 | 1 | 0.951 |
| QUIC handshakes and packets | 75 | 0 | 0 | 1.001 |
| QUIC header protection | 30 | 13 | 0 | 0.603 |
| Total | 2,320 | 64 | 1 | 0.603 |

### TLS first flight

A TLS 1.3 client writes its first ClientHello, with and without Encrypted Client Hello (ECH).
AWS-LC is the only external provider, because ring has no HPKE.
Each cell gives the rscrypto median and the ratio.

| Platform | X25519 | X25519, ECH | X25519MLKEM768 | X25519MLKEM768, ECH |
| --- | ---: | ---: | ---: | ---: |
| Intel Linux | 8.35 µs, 1.059 | 39.63 µs, 1.070 | 20.39 µs, 1.011 | 53.20 µs, 1.034 |
| AMD Linux | 5.71 µs, 1.160 | 29.27 µs, 1.099 | 14.93 µs, 1.265 | 39.10 µs, 1.156 |
| Intel Windows | 8.56 µs, 5.700 | 41.62 µs, 5.867 | 20.73 µs, 4.334 | 54.49 µs, 5.279 |
| AMD Windows | 5.81 µs, 5.785 | 29.74 µs, 5.679 | 15.16 µs, 4.645 | 39.42 µs, 5.252 |
| Arm64 Linux | 7.95 µs, 1.196 | 41.05 µs, 1.112 | 18.66 µs, 1.063 | 52.67 µs, 1.076 |

### Ratios by operation

Each row names the catalog comparison, variant and input. The name omits empty fields.
A dagger (†) marks a median outside the 3% target with an upper ratio bound of at least 100/103.
A dash means the median met the target or the comparison does not apply to that platform.
The tables round ratios to three decimal places after classification.

<details>
<summary>TLS and QUIC (74 ratios)</summary>

| Comparison | Intel Linux | AMD Linux | Intel Windows | AMD Windows | Arm64 Linux |
| --- | ---: | ---: | ---: | ---: | ---: |
| `header-protection-construct/aes128` | — | — | — | 0.858 | — |
| `header-protection-construct/aes256` | — | — | — | 0.869 | — |
| `header-protection-construct/chacha20` | — | 0.668 | 0.433 | 0.574 | 0.910 |
| `header-protection-mask/aes256` | — | — | — | — | 0.407 |
| `header-protection-mask/chacha20` | 0.884 | — | 0.884 | — | — |
| `quic-headers/header-protect/AES128-GCM-SHA256/short-pn4` | — | — | 0.644 | 0.603 | — |
| `quic-headers/header-protect/AES256-GCM-SHA384/short-pn4` | — | — | 0.679 | 0.766 | — |
| `quic-headers/header-protect/CHACHA20-POLY1305-SHA256/short-pn4` | 0.947 | — | 0.882 | — | 0.963 |
| `quic-headers/header-unprotect/AES128-GCM-SHA256/short-pn4` | — | — | 0.659 | 0.646 | — |
| `quic-headers/header-unprotect/AES256-GCM-SHA384/short-pn4` | — | — | 0.694 | 0.771 | — |
| `quic-headers/header-unprotect/CHACHA20-POLY1305-SHA256/short-pn4` | 0.956 | — | 0.888 | — | — |
| `tls-handshakes/handshake/rsa3072/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.942 |
| `tls-handshakes/handshake/rsa3072/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.943 |
| `tls-handshakes/handshake/rsa3072/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.941 |
| `tls-handshakes/handshake/rsa3072/X25519MLKEM768/AES128-GCM-SHA256/full` | — | — | — | — | 0.942 |
| `tls-handshakes/handshake/rsa3072/X25519MLKEM768/AES256-GCM-SHA384/full` | — | — | — | — | 0.944 |
| `tls-handshakes/handshake/rsa3072/X25519MLKEM768/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.942 |
| `tls-handshakes/handshake/rsa3072/secp256r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.940 |
| `tls-handshakes/handshake/rsa3072/secp256r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.943 |
| `tls-handshakes/handshake/rsa3072/secp256r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.942 |
| `tls-handshakes/handshake/rsa3072/secp384r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.948 |
| `tls-handshakes/handshake/rsa3072/secp384r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.950 |
| `tls-handshakes/handshake/rsa3072/secp384r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.948 |
| `tls-handshakes/intermediate/rsa3072/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.945 |
| `tls-handshakes/rsa/rsa3072-sha384/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.940 |
| `tls-handshakes/rsa/rsa3072-sha384/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.944 |
| `tls-handshakes/rsa/rsa3072-sha384/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.942 |
| `tls-handshakes/rsa/rsa3072-sha512/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.942 |
| `tls-handshakes/rsa/rsa3072-sha512/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.943 |
| `tls-handshakes/rsa/rsa3072-sha512/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.942 |
| `tls-handshakes/rsa/rsa4096-sha384/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.937 |
| `tls-handshakes/rsa/rsa4096-sha384/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.936 |
| `tls-handshakes/rsa/rsa4096-sha384/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.934 |
| `tls-handshakes/rsa/rsa4096-sha512/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.935 |
| `tls-handshakes/rsa/rsa4096-sha512/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.935 |
| `tls-handshakes/rsa/rsa4096-sha512/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.935 |
| `tls-handshakes/rsa/rsa4096/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.935 |
| `tls-handshakes/rsa/rsa4096/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.935 |
| `tls-handshakes/rsa/rsa4096/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.933 |
| `tls-handshakes/server-auth/rsa3072/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.950 |
| `tls-record-gather/record-gather/AES128-GCM-SHA256/16384B/64-chunks` | 0.970† | — | — | — | — |
| `tls-record/record-open/CHACHA20-POLY1305-SHA256/1024` | — | 0.962 | — | 0.951 | — |
| `tls-server-verifier/verify/github.com/debian` | — | 0.955 | — | — | — |
| `tls-server-verifier/verify/github.com/fedora` | — | 0.954 | — | — | — |
| `tls12-handshakes/handshake/rsa2048/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.947 |
| `tls12-handshakes/handshake/rsa2048/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.947 |
| `tls12-handshakes/handshake/rsa2048/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.946 |
| `tls12-handshakes/handshake/rsa2048/secp256r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.948 |
| `tls12-handshakes/handshake/rsa2048/secp256r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.949 |
| `tls12-handshakes/handshake/rsa2048/secp256r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.949 |
| `tls12-handshakes/handshake/rsa2048/secp384r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.962 |
| `tls12-handshakes/handshake/rsa2048/secp384r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.963 |
| `tls12-handshakes/handshake/rsa2048/secp384r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.962 |
| `tls12-handshakes/handshake/rsa3072/X25519/AES128-GCM-SHA256/full` | — | — | — | — | 0.939 |
| `tls12-handshakes/handshake/rsa3072/X25519/AES256-GCM-SHA384/full` | — | — | — | — | 0.940 |
| `tls12-handshakes/handshake/rsa3072/X25519/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.940 |
| `tls12-handshakes/handshake/rsa3072/secp256r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.942 |
| `tls12-handshakes/handshake/rsa3072/secp256r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.941 |
| `tls12-handshakes/handshake/rsa3072/secp256r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.941 |
| `tls12-handshakes/handshake/rsa3072/secp384r1/AES128-GCM-SHA256/full` | — | — | — | — | 0.946 |
| `tls12-handshakes/handshake/rsa3072/secp384r1/AES256-GCM-SHA384/full` | — | — | — | — | 0.947 |
| `tls12-handshakes/handshake/rsa3072/secp384r1/CHACHA20-POLY1305-SHA256/full` | — | — | — | — | 0.947 |

</details>

<details>
<summary>BLAKE3 (41 ratios)</summary>

| Comparison | Intel Linux | AMD Linux | Intel Windows | AMD Windows | Arm64 Linux |
| --- | ---: | ---: | ---: | ---: | ---: |
| `blake3-derive-key-prepared/1048576` | — | — | — | 0.803 | — |
| `blake3-derive-key-prepared/262144` | — | — | — | 0.819 | — |
| `blake3-derive-key-prepared/65536` | — | — | — | 0.816 | — |
| `blake3-derive-key/1048576` | — | — | — | 0.808 | — |
| `blake3-derive-key/262144` | — | — | — | 0.820 | — |
| `blake3-derive-key/65536` | — | — | — | 0.819 | — |
| `blake3-hash/1048576` | — | — | — | 0.805 | — |
| `blake3-hash/262144` | — | — | — | 0.818 | — |
| `blake3-hash/65536` | — | — | — | 0.817 | — |
| `blake3-keyed/1048576` | — | — | — | 0.809 | — |
| `blake3-keyed/262144` | — | — | — | 0.820 | — |
| `blake3-keyed/65536` | — | — | — | 0.814 | — |
| `blake3-ordered/plain/oneshot/prefix-1-bulk-32768` | — | — | — | 0.855 | — |
| `blake3-ordered/plain/oneshot/prefix-1-bulk-65536` | — | — | — | 0.814 | — |
| `blake3-ordered/plain/oneshot/prefix-1023-bulk-65536` | — | — | — | 0.882 | — |
| `blake3-ordered/plain/oneshot/prefix-24-bulk-32768` | — | — | — | 0.853 | — |
| `blake3-ordered/plain/oneshot/prefix-24-bulk-65536` | — | — | — | 0.815 | — |
| `blake3-ordered/plain/oneshot/prefix-70-bulk-32768` | — | — | — | 0.859 | — |
| `blake3-ordered/plain/oneshot/prefix-70-bulk-65536` | — | — | — | 0.813 | — |
| `blake3-parallel-derive-key/1048576` | — | — | 0.885 | — | — |
| `blake3-parallel-derive-key/262144` | — | — | 0.878 | — | — |
| `blake3-parallel-derive-key/65536` | — | 0.968† | — | — | — |
| `blake3-parallel-hash/1048576` | — | — | 0.917 | — | — |
| `blake3-parallel-hash/262144` | — | — | 0.949 | — | — |
| `blake3-parallel-keyed/1048576` | — | — | 0.883 | — | — |
| `blake3-parallel-keyed/262144` | — | — | 0.869 | — | — |
| `blake3-parallel-keyed/65536` | — | 0.952 | — | — | — |
| `blake3-parallel-xof/1048576` | — | — | 0.928 | — | — |
| `blake3-parallel-xof/262144` | — | — | 0.958† | — | — |
| `blake3-subtree-update-reader/1048576` | — | — | — | 0.839 | — |
| `blake3-subtree-update-reader/65536` | — | — | — | 0.801 | — |
| `blake3-update-reader/1048576` | — | — | — | 0.840 | — |
| `blake3-update-reader/131072` | — | — | — | 0.819 | — |
| `blake3-update-reader/65536` | — | — | — | 0.800 | — |
| `blake3-update-reader/65537` | — | — | — | 0.807 | — |
| `blake3-update-reader/8388608` | — | — | — | 0.843 | — |
| `blake3-xof-output/1024` | 0.920 | — | — | — | — |
| `blake3-xof/1048576` | — | — | — | 0.817 | — |
| `blake3-xof/262144` | — | — | — | 0.825 | — |
| `blake3-xof/32` | 0.969† | — | — | — | — |
| `blake3-xof/65536` | — | — | — | 0.838 | — |

</details>

<details>
<summary>Checksums and fast hashes (416 ratios)</summary>

| Comparison | Intel Linux | AMD Linux | Intel Windows | AMD Windows | Arm64 Linux |
| --- | ---: | ---: | ---: | ---: | ---: |
| `adler32/0` | — | — | 0.828 | — | — |
| `adler32/1024` | 0.943 | 0.913 | 0.867 | 0.898 | 0.769 |
| `adler32/1048576` | — | — | — | 0.943 | — |
| `adler32/128` | 0.951 | 0.763 | 0.910 | 0.753 | 0.642 |
| `adler32/15` | — | 0.840 | — | 0.887 | 0.759 |
| `adler32/16` | — | — | — | 0.961 | 0.780 |
| `adler32/16384` | — | 0.780 | — | 0.810 | — |
| `adler32/256` | 0.969† | — | 0.847 | 0.920 | 0.775 |
| `adler32/262144` | — | 0.820 | — | 0.841 | — |
| `adler32/32` | 0.819 | 0.834 | 0.715 | 0.829 | — |
| `adler32/4096` | 0.902 | 0.802 | 0.908 | 0.806 | 0.969 |
| `adler32/512` | 0.925 | — | 0.850 | — | 0.783 |
| `adler32/64` | — | 0.835 | — | 0.927 | 0.599 |
| `adler32/65536` | — | 0.792 | — | 0.817 | — |
| `crc-streaming/crc32/64B` | — | — | — | — | 0.682 |
| `crc-streaming/crc32c/4096B` | — | 0.958 | — | — | — |
| `crc-streaming/crc32c/64B` | — | — | — | — | 0.750 |
| `crc/crc32/1024` | 0.935 | 0.891 | 0.931 | 0.881 | 0.864 |
| `crc/crc32/256` | 0.912 | 0.751 | 0.887 | 0.830 | 0.749 |
| `crc/crc32/32` | 0.694 | 0.592 | 0.721 | 0.593 | — |
| `crc/crc32/4096` | — | 0.968 | — | 0.964 | 0.854 |
| `crc/crc32/64` | 0.785 | 0.550 | 0.713 | 0.541 | 0.720 |
| `crc/crc32c/1024` | — | 0.792 | — | 0.760 | — |
| `crc/crc32c/16384` | — | — | 0.923 | — | — |
| `crc/crc32c/256` | — | 0.832 | — | 0.699 | — |
| `crc/crc32c/262144` | 0.725 | — | 0.699 | — | — |
| `crc/crc32c/32` | — | — | — | 0.821 | — |
| `crc/crc32c/4096` | — | 0.863 | 0.928 | 0.861 | — |
| `crc/crc32c/64` | — | 0.933 | 0.679 | 0.680 | 0.833 |
| `crc/crc32c/65536` | 0.760 | — | 0.708 | — | — |
| `rapidhash-buildhasher/0` | — | 0.801 | 0.704 | — | — |
| `rapidhash-buildhasher/1` | 0.795 | 0.715 | 0.712 | 0.692 | 0.659 |
| `rapidhash-buildhasher/256` | 0.896 | 0.912 | — | 0.826 | 0.951 |
| `rapidhash-buildhasher/32` | 0.911 | 0.914 | — | — | — |
| `rapidhash-hash-one/str-14` | 0.744 | 0.416 | 0.532 | 0.416 | 0.604 |
| `rapidhash-hash-one/u64` | — | — | — | — | 0.176 |
| `rapidhash-hashmap/insert-32` | — | — | 0.889 | 0.790 | — |
| `rapidhash-random-state/16` | 0.624 | 0.666 | 0.568 | 0.553 | 0.811 |
| `rapidhash-random-state/32` | 0.884 | — | — | — | — |
| `rapidhash-random-state/8` | 0.648 | 0.666 | 0.572 | 0.557 | 0.812 |
| `rapidhash-stream/chunk-64/1` | — | — | 0.902 | — | — |
| `rapidhash-stream/chunk-64/1048576` | — | 0.970† | — | — | — |
| `rapidhash-stream/chunk-64/32` | — | — | — | — | 0.765 |
| `rapidhash-stream/one-write/0` | — | — | 0.923 | — | — |
| `rapidhash-stream/one-write/1` | — | — | 0.902 | — | — |
| `rapidhash-stream/one-write/32` | — | — | — | — | 0.773 |
| `rapidhash/0` | 0.776 | 0.668 | 0.775 | 0.680 | — |
| `rapidhash/1` | 0.826 | 0.964 | 0.831 | 0.955 | — |
| `rapidhash/256` | — | — | — | — | 0.965 |
| `xxh3-baseline-build/xxh3-128/1024` | — | — | — | — | 0.968 |
| `xxh3-baseline-build/xxh3-128/1048576` | — | — | — | — | 0.808 |
| `xxh3-baseline-build/xxh3-128/128` | — | 0.968 | — | 0.970† | 0.971† |
| `xxh3-baseline-build/xxh3-128/129` | — | 0.959 | — | 0.967 | — |
| `xxh3-baseline-build/xxh3-128/16` | 0.882 | — | — | — | — |
| `xxh3-baseline-build/xxh3-128/16384` | — | — | — | — | 0.813 |
| `xxh3-baseline-build/xxh3-128/17` | 0.909 | 0.944 | 0.968 | 0.952 | — |
| `xxh3-baseline-build/xxh3-128/240` | 0.887 | — | 0.958 | 0.966 | — |
| `xxh3-baseline-build/xxh3-128/262144` | — | — | — | — | 0.808 |
| `xxh3-baseline-build/xxh3-128/4096` | — | — | — | — | 0.828 |
| `xxh3-baseline-build/xxh3-128/65536` | — | — | — | — | 0.810 |
| `xxh3-baseline-build/xxh3-64/0` | 0.917 | — | 0.700 | — | — |
| `xxh3-baseline-build/xxh3-64/1` | 0.933 | 0.892 | 0.933 | 0.869 | — |
| `xxh3-baseline-build/xxh3-64/1048576` | — | — | — | — | 0.810 |
| `xxh3-baseline-build/xxh3-64/128` | 0.908 | 0.937 | 0.948 | 0.944 | — |
| `xxh3-baseline-build/xxh3-64/16` | 0.829 | 0.899 | 0.886 | 0.930 | — |
| `xxh3-baseline-build/xxh3-64/16384` | — | — | — | — | 0.815 |
| `xxh3-baseline-build/xxh3-64/17` | 0.792 | 0.796 | 0.866 | 0.898 | — |
| `xxh3-baseline-build/xxh3-64/240` | — | — | — | — | 0.948 |
| `xxh3-baseline-build/xxh3-64/241` | 0.944 | — | — | 0.917 | — |
| `xxh3-baseline-build/xxh3-64/256` | 0.945 | — | — | 0.925 | — |
| `xxh3-baseline-build/xxh3-64/262144` | — | — | — | — | 0.807 |
| `xxh3-baseline-build/xxh3-64/32` | 0.932 | — | — | — | — |
| `xxh3-baseline-build/xxh3-64/4096` | — | — | — | — | 0.842 |
| `xxh3-baseline-build/xxh3-64/64` | 0.840 | — | 0.943 | — | — |
| `xxh3-baseline-build/xxh3-64/65536` | — | — | — | — | 0.810 |
| `xxh3-buildhasher/0` | — | — | — | 0.151 | — |
| `xxh3-buildhasher/1` | — | — | — | — | 0.936 |
| `xxh3-buildhasher/1024` | 0.799 | 0.672 | 0.737 | 0.685 | 0.699 |
| `xxh3-buildhasher/1048576` | 0.892 | 0.827 | 0.638 | 0.541 | 0.807 |
| `xxh3-buildhasher/16384` | 0.806 | 0.812 | 0.563 | 0.560 | 0.789 |
| `xxh3-buildhasher/256` | 0.953 | 0.814 | 0.890 | 0.759 | 0.630 |
| `xxh3-buildhasher/262144` | 0.886 | 0.841 | 0.635 | 0.540 | 0.805 |
| `xxh3-buildhasher/32` | — | 0.944 | — | — | — |
| `xxh3-buildhasher/4096` | 0.821 | 0.780 | 0.614 | 0.616 | 0.756 |
| `xxh3-buildhasher/64` | — | 0.968 | — | — | — |
| `xxh3-buildhasher/65536` | 0.878 | 0.836 | 0.635 | 0.543 | 0.801 |
| `xxh3-v4-build/xxh3-128/0` | 0.869 | — | 0.968† | — | — |
| `xxh3-v4-build/xxh3-128/1` | 0.894 | 0.891 | 0.936 | 0.940 | — |
| `xxh3-v4-build/xxh3-128/1024` | — | 0.812 | — | 0.878 | — |
| `xxh3-v4-build/xxh3-128/128` | 0.963 | 0.926 | — | 0.945 | — |
| `xxh3-v4-build/xxh3-128/129` | 0.883 | 0.837 | 0.853 | 0.825 | — |
| `xxh3-v4-build/xxh3-128/16` | 0.784 | 0.953 | 0.971† | 0.920 | — |
| `xxh3-v4-build/xxh3-128/17` | 0.883 | 0.904 | 0.872 | 0.817 | — |
| `xxh3-v4-build/xxh3-128/240` | — | — | — | 0.933 | — |
| `xxh3-v4-build/xxh3-128/241` | — | 0.968 | 0.943 | 0.948 | — |
| `xxh3-v4-build/xxh3-128/256` | — | 0.970 | 0.936 | 0.948 | — |
| `xxh3-v4-build/xxh3-128/32` | 0.875 | — | — | — | — |
| `xxh3-v4-build/xxh3-128/4096` | — | 0.937 | 0.966 | — | — |
| `xxh3-v4-build/xxh3-128/64` | — | 0.958 | — | — | — |
| `xxh3-v4-build/xxh3-64/0` | 0.916 | — | 0.629 | — | — |
| `xxh3-v4-build/xxh3-64/1` | 0.821 | — | 0.714 | — | — |
| `xxh3-v4-build/xxh3-64/1024` | 0.970 | — | 0.967† | 0.855 | — |
| `xxh3-v4-build/xxh3-64/1048576` | — | 0.966 | — | — | — |
| `xxh3-v4-build/xxh3-64/128` | 0.957 | 0.938 | 0.957 | 0.937 | — |
| `xxh3-v4-build/xxh3-64/129` | 0.559 | 0.825 | 0.587 | 0.868 | — |
| `xxh3-v4-build/xxh3-64/16` | 0.750 | 0.926 | 0.650 | 0.925 | — |
| `xxh3-v4-build/xxh3-64/17` | 0.738 | 0.900 | 0.747 | 0.893 | — |
| `xxh3-v4-build/xxh3-64/240` | 0.903 | 0.951 | 0.874 | 0.939 | — |
| `xxh3-v4-build/xxh3-64/241` | — | 0.961 | — | 0.966 | — |
| `xxh3-v4-build/xxh3-64/256` | — | 0.916 | 0.951 | — | — |
| `xxh3-v4-build/xxh3-64/32` | 0.935 | — | — | — | — |
| `xxh3-v4-build/xxh3-64/4096` | 0.937 | — | 0.958 | — | — |
| `xxh3-v4-build/xxh3-64/64` | 0.547 | 0.924 | 0.596 | 0.917 | — |
| `xxh3/xxh3-128/1024` | 0.769 | 0.813 | — | 0.528 | 0.968 |
| `xxh3/xxh3-128/1048576` | — | — | — | — | 0.808 |
| `xxh3/xxh3-128/128` | — | 0.965 | — | 0.970† | 0.971† |
| `xxh3/xxh3-128/129` | — | 0.959 | — | 0.967 | — |
| `xxh3/xxh3-128/16` | 0.882 | — | — | — | — |
| `xxh3/xxh3-128/16384` | — | — | 0.967 | — | 0.813 |
| `xxh3/xxh3-128/17` | 0.909 | 0.942 | 0.968 | 0.952 | — |
| `xxh3/xxh3-128/240` | 0.887 | — | 0.958 | 0.966 | — |
| `xxh3/xxh3-128/241` | 0.906 | 0.797 | 0.911 | 0.853 | — |
| `xxh3/xxh3-128/256` | 0.907 | 0.798 | 0.912 | 0.839 | — |
| `xxh3/xxh3-128/262144` | — | — | — | — | 0.808 |
| `xxh3/xxh3-128/4096` | — | — | — | 0.909 | 0.828 |
| `xxh3/xxh3-128/65536` | — | — | — | — | 0.810 |
| `xxh3/xxh3-64/0` | 0.915 | — | 0.700 | — | — |
| `xxh3/xxh3-64/1` | 0.932 | 0.889 | 0.928 | 0.869 | — |
| `xxh3/xxh3-64/1024` | — | — | 0.935 | 0.795 | — |
| `xxh3/xxh3-64/1048576` | — | — | — | — | 0.810 |
| `xxh3/xxh3-64/128` | 0.899 | 0.930 | 0.948 | 0.936 | — |
| `xxh3/xxh3-64/129` | — | — | 0.943 | — | — |
| `xxh3/xxh3-64/16` | 0.818 | 0.890 | 0.875 | 0.921 | — |
| `xxh3/xxh3-64/16384` | — | — | 0.938 | — | 0.815 |
| `xxh3/xxh3-64/17` | 0.740 | 0.796 | 0.855 | 0.869 | — |
| `xxh3/xxh3-64/240` | — | — | — | — | 0.948 |
| `xxh3/xxh3-64/241` | 0.826 | 0.839 | 0.829 | 0.572 | — |
| `xxh3/xxh3-64/256` | 0.826 | 0.799 | 0.804 | 0.589 | — |
| `xxh3/xxh3-64/262144` | — | — | — | — | 0.807 |
| `xxh3/xxh3-64/32` | 0.872 | — | — | — | — |
| `xxh3/xxh3-64/4096` | — | — | 0.884 | 0.904 | 0.842 |
| `xxh3/xxh3-64/64` | 0.840 | — | 0.943 | — | — |
| `xxh3/xxh3-64/65536` | — | — | 0.967† | — | 0.810 |
| `xxh32-stream/chunk-64/0` | 0.668 | — | 0.750 | 0.857 | 0.433 |
| `xxh32-stream/chunk-64/1` | 0.910 | 0.858 | — | 0.962 | 0.677 |
| `xxh32-stream/chunk-64/1024` | — | — | 0.965 | — | — |
| `xxh32-stream/chunk-64/15` | — | — | — | — | 0.797 |
| `xxh32-stream/chunk-64/16` | — | 0.965 | — | 0.937 | 0.845 |
| `xxh32-stream/chunk-64/32` | — | 0.965 | — | 0.937 | 0.884 |
| `xxh32-stream/chunk-64/64` | — | — | — | — | 0.929 |
| `xxh32/0` | 0.664 | 0.673 | 0.585 | 0.667 | 0.788 |
| `xxh32/1` | 0.862 | — | 0.819 | 0.924 | 0.754 |
| `xxh32/15` | — | — | 0.818 | — | — |
| `xxh32/16` | — | — | 0.878 | — | — |
| `xxh64-stream/chunk-64/0` | — | — | — | — | 0.732 |
| `xxh64-stream/chunk-64/1` | — | — | — | — | 0.716 |
| `xxh64-stream/chunk-64/1024` | 0.930 | — | — | — | — |
| `xxh64-stream/chunk-64/31` | — | — | — | — | 0.813 |
| `xxh64-stream/chunk-64/32` | — | — | — | 0.938 | 0.949 |
| `xxh64-stream/chunk-64/64` | — | — | — | 0.959 | 0.907 |
| `xxh64/0` | 0.945 | 0.891 | 0.951 | — | 0.868 |
| `xxh64/1` | — | — | — | — | 0.828 |
| `xxh64/1024` | — | — | 0.965 | — | — |
| `xxh64/16384` | — | — | — | — | 0.873 |
| `xxh64/31` | 0.953 | — | — | — | 0.964 |
| `xxh64/32` | — | 0.937 | — | — | 0.950 |
| `xxh64/64` | — | — | — | 0.964 | — |
| `xxh64/65536` | — | — | — | — | 0.951† |

</details>

<details>
<summary>Other primitives (217 ratios)</summary>

| Comparison | Intel Linux | AMD Linux | Intel Windows | AMD Windows | Arm64 Linux |
| --- | ---: | ---: | ---: | ---: | ---: |
| `aead-decrypt/aes-128-gcm/0` | — | — | — | 0.392 | — |
| `aead-decrypt/aes-128-gcm/1048576` | — | — | — | — | 0.968† |
| `aead-decrypt/aes-128-gcm/262144` | 0.950 | — | — | — | — |
| `aead-decrypt/aes-128-gcm/65536` | 0.962 | 0.968 | — | — | — |
| `aead-decrypt/aes-256-gcm/0` | — | — | — | 0.404 | — |
| `aead-decrypt/aes-256-gcm/1048576` | — | 0.955 | — | — | — |
| `aead-decrypt/aes-256-gcm/262144` | 0.951 | 0.922 | — | — | — |
| `aead-decrypt/ascon-aead128/1` | — | — | — | — | 0.951 |
| `aead-decrypt/chacha20-poly1305/0` | — | — | — | 0.691 | — |
| `aead-encrypt/aes-256-gcm/1048576` | — | 0.954 | — | — | — |
| `aead-encrypt/aes-256-gcm/262144` | — | 0.960 | — | — | — |
| `aead-encrypt/aes-256-gcm/65536` | 0.961 | — | — | — | — |
| `aead-encrypt/ascon-aead128/0` | — | — | — | — | 0.963 |
| `aead-encrypt/ascon-aead128/1` | — | — | — | — | 0.926 |
| `aead-encrypt/chacha20-poly1305/0` | — | — | — | 0.657 | — |
| `argon2/argon2id-owasp/m=19MiB_t=2_p=1` | — | 0.918 | — | 0.893 | 0.774 |
| `argon2/argon2id-small/m=32_t=2_p=1` | — | — | — | — | 0.898 |
| `argon2id-phc-verify/m=19MiB_t=2_p=1` | — | 0.926 | — | 0.876 | 0.779 |
| `blake2-keyed/blake2b256/0` | — | — | 0.962 | — | — |
| `blake2-keyed/blake2b256/129` | — | — | 0.959 | — | — |
| `blake2-keyed/blake2b256/256` | — | — | 0.964 | — | — |
| `blake2-keyed/blake2b256/32` | — | — | 0.953 | — | — |
| `blake2-keyed/blake2b256/64` | — | — | 0.931 | — | — |
| `blake2-keyed/blake2b256/65` | — | — | 0.960 | — | — |
| `blake2-keyed/blake2b512/0` | 0.947 | — | — | — | — |
| `blake2-keyed/blake2b512/64` | — | — | 0.956 | — | — |
| `blake2-single-update/blake2b256/0` | 0.955 | — | — | — | — |
| `blake2-single-update/blake2b256/16` | 0.944 | — | — | — | — |
| `blake2-single-update/blake2b256/32` | 0.934 | — | — | — | — |
| `blake2-streaming/blake2b256/64B` | 0.957 | — | 0.921 | 0.971† | — |
| `blake2/blake2b256/64` | — | — | 0.961 | — | — |
| `blake2/blake2b512/0` | 0.905 | — | — | — | — |
| `blake2/blake2b512/1` | 0.952 | — | — | — | — |
| `blake2/blake2b512/129` | 0.938 | — | — | — | — |
| `blake2/blake2b512/256` | 0.963 | — | — | — | — |
| `blake2/blake2b512/32` | 0.911 | — | — | — | — |
| `chacha20-rng/next/u32` | — | — | 0.737 | — | 0.788 |
| `chacha20-rng/next/u64` | — | — | 0.804 | — | — |
| `ecdh-key-generation/p256-ecdh` | 0.297 | 0.275 | 0.513 | 0.480 | 0.189 |
| `ecdh-key-generation/p384-ecdh` | 0.148 | 0.150 | 0.273 | 0.252 | 0.150 |
| `ecdh-parse/p256-ecdh` | 0.950 | 0.962 | — | 0.955 | — |
| `ecdsa-verify-der-cross-hash-import/ecdsa-p256/verify-der-sha384/0` | 0.839 | 0.756 | 0.766 | 0.780 | 0.969 |
| `ecdsa-verify-der-cross-hash-import/ecdsa-p256/verify-der-sha384/1024` | 0.839 | 0.761 | 0.769 | 0.791 | 0.961 |
| `ecdsa-verify-der-cross-hash-import/ecdsa-p256/verify-der-sha384/16384` | 0.935 | 0.902 | 0.875 | 0.922 | — |
| `ecdsa-verify-der-cross-hash-import/ecdsa-p256/verify-der-sha384/32` | 0.825 | 0.748 | 0.755 | 0.774 | 0.953 |
| `ecdsa-verify-der-import/ecdsa-p256/0` | 0.824 | 0.743 | 0.754 | 0.761 | 0.948 |
| `ecdsa-verify-der-import/ecdsa-p256/1024` | 0.845 | 0.763 | 0.771 | 0.786 | 0.971† |
| `ecdsa-verify-der-import/ecdsa-p256/16384` | 0.858 | 0.792 | 0.794 | 0.809 | 0.967 |
| `ecdsa-verify-der-import/ecdsa-p256/32` | 0.827 | 0.746 | 0.756 | 0.772 | 0.951 |
| `ecdsa-verify-import/ecdsa-p256/0` | 0.831 | 0.752 | 0.767 | 0.778 | 0.963 |
| `ecdsa-verify-import/ecdsa-p256/1024` | 0.851 | 0.772 | 0.783 | 0.798 | — |
| `ecdsa-verify-import/ecdsa-p256/16384` | 0.865 | 0.800 | 0.805 | 0.829 | — |
| `ecdsa-verify-import/ecdsa-p256/32` | 0.835 | 0.754 | 0.767 | 0.777 | 0.965 |
| `mldsa-keygen/mldsa44/seed-encoded` | 0.726 | 0.712 | 0.917 | 0.827 | 0.645 |
| `mldsa-keygen/mldsa65/seed-encoded` | 0.781 | 0.780 | — | 0.950 | 0.657 |
| `mldsa-keygen/mldsa87/seed-encoded` | 0.813 | 0.796 | — | — | 0.680 |
| `mldsa-verify-import/mldsa44/import-key` | — | — | — | — | 0.838 |
| `mldsa-verify-import/mldsa65/import-key` | — | — | — | — | 0.798 |
| `mldsa-verify-import/mldsa87/import-key` | — | — | — | — | 0.813 |
| `mlkem-decapsulate-import/mlkem1024/import-encoded` | — | — | — | — | 0.767 |
| `mlkem-decapsulate-import/mlkem512/import-encoded` | — | — | — | — | 0.754 |
| `mlkem-decapsulate-import/mlkem768/import-encoded` | — | — | — | — | 0.752 |
| `poly1305/0` | 0.929 | 0.846 | 0.876 | 0.850 | 0.825 |
| `poly1305/1024` | 0.913 | 0.811 | 0.915 | 0.769 | 0.864 |
| `poly1305/16384` | — | — | — | — | 0.897 |
| `rsa-oaep-decrypt/rsa-2048/decrypt/fresh-entropy` | 0.880 | 0.882 | 0.921 | 0.939 | 0.848 |
| `rsa-oaep-decrypt/rsa-3072/decrypt/fresh-entropy` | — | — | — | — | 0.885 |
| `rsa-oaep-decrypt/rsa-4096/decrypt/fresh-entropy` | — | — | — | — | 0.890 |
| `rsa-pkcs1v15-decrypt/rsa-2048/decrypt/fresh-entropy` | 0.867 | 0.874 | 0.903 | 0.924 | 0.842 |
| `rsa-pkcs1v15-decrypt/rsa-3072/decrypt/fresh-entropy` | — | — | — | — | 0.884 |
| `rsa-pkcs1v15-decrypt/rsa-4096/decrypt/fresh-entropy` | — | — | — | — | 0.888 |
| `rsa-sign-cached-blinding/rsa-2048/sign-pkcs1v15-sha256` | — | — | — | — | 0.924 |
| `rsa-sign-cached-blinding/rsa-2048/sign-pss-sha256` | — | — | — | — | 0.923 |
| `rsa-sign-cached-blinding/rsa-3072/sign-pkcs1v15-sha256` | — | — | — | — | 0.935 |
| `rsa-sign-cached-blinding/rsa-3072/sign-pss-sha256` | — | — | — | — | 0.935 |
| `rsa-sign-cached-blinding/rsa-4096/sign-pkcs1v15-sha256` | — | — | — | — | 0.925 |
| `rsa-sign-cached-blinding/rsa-4096/sign-pss-sha256` | — | — | — | — | 0.926 |
| `rsa-sign/rsa-2048/sign-pkcs1v15-sha256/fresh-entropy` | 0.880 | 0.887 | 0.922 | 0.948 | 0.851 |
| `rsa-sign/rsa-2048/sign-pss-sha256/fresh-entropy` | 0.882 | 0.886 | 0.924 | 0.950 | 0.851 |
| `rsa-sign/rsa-3072/sign-pkcs1v15-sha256/fresh-entropy` | — | — | — | — | 0.888 |
| `rsa-sign/rsa-3072/sign-pss-sha256/fresh-entropy` | — | — | — | — | 0.887 |
| `rsa-sign/rsa-4096/sign-pkcs1v15-sha256/fresh-entropy` | — | — | — | — | 0.890 |
| `rsa-sign/rsa-4096/sign-pss-sha256/fresh-entropy` | — | — | — | — | 0.890 |
| `scrypt-phc-verify/log_n=14_r=8_p=1` | 0.966 | — | 0.893 | — | — |
| `scrypt/scrypt-owasp/log_n=17_r=8_p=1` | 0.919 | — | 0.878 | — | — |
| `scrypt/scrypt-small/log_n=10_r=8_p=1` | — | — | 0.910 | — | — |
| `scrypt/scrypt-small/log_n=10_r=8_p=4` | — | — | 0.970† | — | — |
| `scrypt/scrypt-small/log_n=12_r=8_p=1` | — | — | 0.924 | — | — |
| `scrypt/scrypt-small/log_n=14_r=8_p=1` | 0.966 | — | 0.884 | — | — |
| `siphash13-buildhasher/0` | — | — | — | 0.891 | — |
| `siphash13-buildhasher/1` | — | — | — | 0.911 | — |
| `siphash13-buildhasher/16` | — | — | — | 0.868 | — |
| `siphash13-buildhasher/20` | — | — | — | 0.903 | — |
| `siphash13-buildhasher/32` | — | — | — | 0.893 | — |
| `siphash13-buildhasher/4` | — | 0.970† | — | 0.857 | — |
| `siphash13-buildhasher/64` | — | — | — | 0.930 | — |
| `siphash13-buildhasher/8` | — | — | — | 0.888 | — |
| `siphash13-hash-one/cid-20` | — | 0.967 | 0.896 | — | — |
| `siphash13-hash-one/u64` | — | — | — | — | 0.968 |
| `siphash24/1024` | 0.930 | — | 0.930 | — | — |
| `siphash24/1048576` | 0.919 | — | 0.915 | — | — |
| `siphash24/16384` | 0.921 | — | 0.920 | — | — |
| `siphash24/256` | 0.967 | — | 0.965 | — | — |
| `siphash24/262144` | 0.918 | — | 0.914 | — | — |
| `siphash24/4096` | 0.922 | — | 0.922 | — | — |
| `siphash24/64` | — | — | 0.969 | — | — |
| `siphash24/65536` | 0.918 | — | 0.918 | — | — |
| `siphash24/8` | — | — | — | — | 0.958 |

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
