# Memory and stack use

This page gives the memory of ML-DSA keys and TLS connections, and the stack that one call needs.
The values apply to the named builds. They do not bound hostile input, your allocator, or your own frames.

## ML-DSA signing keys

The provider prepares an ML-DSA key once, when it loads the key, and shares it between connections.
With `sign::Provider::compact`, it keeps only the imported key and prepares heap storage for each signature.
Compact mode uses less memory and signs more slowly.

| Parameter set | Prepared storage | Heap of one loaded key | Heap of one compact key |
| --- | ---: | ---: | ---: |
| ML-DSA-44 | 28,800 B | 30,222 B | 5,294 B |
| ML-DSA-65 | 48,256 B | 50,318 B | 8,046 B |
| ML-DSA-87 | 81,024 B | 83,726 B | 10,190 B |

The heap columns count the requested bytes that stay live after the load, with the public key and the shared owner.
An allocator can round them up.

## TLS connections

`just bench-provider-resources` counts the live heap of complete TLS 1.3 connections.
One pair holds both endpoints and the in-memory transport.
The table gives the largest values of 2026-11-03 on an Apple M1 Pro.
They cover X25519MLKEM768 with every TLS 1.3 suite, ML-DSA parameter set, key mode, and dispatch mode.

| Heap | Largest value | Limit of the check |
| --- | ---: | ---: |
| One connection pair | 400,752 B | 1 MiB |
| 64 live pairs | 24,805,744 B | 64 MiB |
| Peak while a configuration is built | 782,512 B | 8 MiB |

The count excludes allocator metadata, C-library allocations, and thread stacks.
The provider does not limit the number of connections. Your application must do that.

## Whole-call bounds

CI bounds the stack of 66 public calls on x86-64, AArch64, POWER, IBM Z, and RISC-V Linux,
in native and `portable-only` release builds.
A call fails when its bound is unknown or exceeds its budget in
[`.config/stack-budgets.json`](../.config/stack-budgets.json): the reviewed bound plus 12.5%, rounded up to 1 KiB.
The tables give the largest budget over all ten builds, in KiB.

| Call | ML-DSA-44 or ML-KEM-512 | ML-DSA-65 or ML-KEM-768 | ML-DSA-87 or ML-KEM-1024 |
| --- | ---: | ---: | ---: |
| ML-DSA signing, compact key | 62 | 89 | 133 |
| ML-DSA signing, prepared key | 30 | 36 | 44 |
| ML-DSA verification | 21 | 22 | 24 |
| ML-DSA secret-key preparation | 12 | 12 | 11 |
| ML-KEM key generation | 15 | 20 | 28 |
| ML-KEM encapsulation | 17 | 28 | 39 |
| ML-KEM decapsulation | 19 | 31 | 43 |
| ML-KEM decapsulation, prepared key | 12 | 17 | 20 |

| Call | Budget |
| --- | ---: |
| Composite ML-DSA-65 signing, compact key | 97 |
| Composite ML-DSA-65 signing, prepared key | 44 |
| Composite ML-DSA-65 verification | 31 |
| X-Wing key generation or decapsulation | 30 |
| X-Wing encapsulation | 31 |
| X-Wing decapsulation, prepared key | 18 |
| HPKE single-shot seal or open, X25519 suite | 10 |
| HPKE single-shot seal or open, X-Wing suite | 18 |
| HPKE `DeriveKeyPair`, X-Wing suite | 26 |
| SLH-DSA-SHA2-128s key generation, signing, or verification | 8 |
| AES-GCM record, seal or open | 5 |
| ChaCha20-Poly1305 record, seal or open | 3 |

A budget covers `rscrypto` and the linked Rust standard library.
CI also measures the stack of each libc call that these calls reach, and adds it at its deepest entry.
That total must stay below 8 MiB. It applies to the glibc build of the CI run, not to other C libraries.
No bound covers signal handlers. Apple and Windows have only the worker measurement below.

## TLS worker

`just stack-worker` runs each TLS scenario of `tools/stack-paint` on a painted 8 MiB stack and reads the deepest use.
The scenarios cover each credential, group, and suite, resumption, TLS 1.2, and each recoverable failure.
CI measures Linux and Windows. macOS is measured locally.
The largest release budget is 70 KiB, in
[`.config/stack-worker-budgets.json`](../.config/stack-worker-budgets.json).
The frames of your application add to it.

## Debug builds

A debug build needs more stack, because the compiler does not share stack slots between values.
CI fails when a TLS scenario uses more than 256 KiB, or when one function needs a frame above 64 KiB.
The BLAKE3 reader is the one exception: it holds a 64 KiB window, so its limit is about 68 KiB.

## Repeat the measurements

```sh
just stack-frames --whole-calls all --all-configurations
just stack-worker --all-configurations --check
just bench-provider-resources --help
```

The [scripts guide](../scripts/README.md#secret-stack-evidence) describes the tools and their assumptions.
