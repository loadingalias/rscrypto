# Platforms

Portable Rust defines every supported primitive.
SIMD and assembly backends make it faster; they are never a second specification.

32-bit x86 targets, including i586 and i686, are unsupported and fail compilation.
Use an x86-64 target for x86 deployments. The platform API no longer exposes `Arch::X86`.

## Backend selection

Dispatch has three tiers:

1. Compile-time target features can select an eligible backend.
1. With `std`, cached runtime detection selects a backend from the capabilities
   that the CPU and the operating system allow.
1. If neither selects a backend, the portable implementation runs.

`no_std` builds use only compile-time selection.
The Arm DIT guard is a timing mitigation, not a backend.
Without `std`, it still detects `FEAT_DIT` at run time on Linux, Android, and Apple targets.
`portable-only` makes runtime detection report no accelerated capabilities.
It also turns off assembly that the crate selects at compile time from the target alone,
such as the RSA, elliptic-curve, ML-KEM, and ML-DSA backends.
Some hash backends that a compile-time `target_feature` setting enables still run,
for example SHA-256 on Apple Silicon.
It also removes the backends that [`nightly`](#toolchain) adds.
It does not promise to remove every accelerated backend from the binary.

Builds with `std` or 64-bit atomics cache the first detection result.
Other builds detect on each call and return `OverrideError::Unsupported` for capability overrides.
Set a capability override or obtain Linux AMX permission before the first cached detection.
For each capability set, start a fresh process and call `platform::expert::try_set_override` before using any primitive.
An override accepts the portable profile or a subset of the capabilities on the detected architecture.
An Intel host therefore cannot exercise AMD-specific dispatch. [Override validation](../src/platform/detect.rs)

On Intel hybrid CPUs (Alder Lake through Arrow Lake), detection removes AVX-512 and AVX10
even when CPUID reports them.
The E-cores lack those instructions, so a thread that moves to an E-core during an AVX-512 kernel would fault.
If every core implements AVX-512, for example with the E-cores disabled in firmware,
call the `unsafe` `platform::expert::allow_hybrid_avx512()` before the first `platform::caps()` call to keep them.
The former `RSCRYPTO_FORCE_AVX512` environment variable has no effect.

x86-64 detection reports a capability only when the CPU also reports every feature that Rust's target feature
implies for it. A CPUID mask, such as a hypervisor can set, therefore cannot select a kernel
whose implied instructions the CPU lacks.

Every accelerated path must give the same output as portable Rust for representative lengths,
alignments, tails, and state transitions.
Cross-compilation proves only that a target builds.
Runtime behavior needs execution on the target.

### Process forks

`platform::ProcessOrigin` records the process that created a value, so that an owner of unique state can
refuse a copy that a fork made. `ChaCha20Poly1305SealingKey`, `NonceCounter`, the HPKE sender,
and `RsaSigningWorkspace` use it. `ChaCha20Rng::origin` reports it.

- With `std` on 64-bit Linux and Android (x86-64, AArch64, POWER, RISC-V, and IBM Z), detection uses one
  page that the kernel gives as zeros to a fork child (`MADV_WIPEONFORK`, Linux 4.14).
- With `std` on Apple targets, detection uses one word that a fork handler (`pthread_atfork`) clears in
  each fork child. A fork that does not go through `fork`, such as a raw system call, is not detected.
- The page or word holds a generation above the generations of all ancestors, so a descendant never
  matches an ancestor's origin, even with the same process ID.
- If the kernel refuses the page or Apple refuses the handler, detection compares process IDs.
  Other Unix targets with `std` always compare process IDs.
  A process-ID comparison accepts a descendant that receives the recycled ID of a dead ancestor.
- Targets that cannot fork, such as Windows, WebAssembly, and bare-metal targets, always report the current process.
- Without `std`, no fork is detected.
- `ProcessOrigin::try_current` returns `ProcessOriginUnavailable` where detection compares process IDs, or
  where a Unix build has no `std`. Use it for state that no descendant may continue.

A restored virtual-machine snapshot or another copied memory image is not detected.

### Notes by primitive

- **SHA-224 and SHA-256** use the same SHA-256 compression capability policy.
  The x86-64 SHA-NI backend needs both `sha` and `sse4.1`.
  Other CPUs use the portable fallback.
- **SHA-384, SHA-512, and SHA-512/256** use one compression capability policy.
  - x86-64 selects, by cached runtime detection, the first kernel that the CPU supports among the SHA-512 instructions
    (with AVX2), AVX-512VL, and AVX2. The last two also need BMI1 and BMI2. AMD CPUs skip the AVX-512VL kernel,
    because they run the AVX2 kernel faster.
  - AArch64 uses `FEAT_SHA512`, IBM Z uses CPACF KIMD, and RISC-V uses Zknh. wasm32 with `simd128` uses a SIMD128 kernel.
  - Other CPUs use the portable kernel.
  - No CI host has the x86-64 SHA-512 instructions. So CI runs that kernel on Intel SDE, which emulates an Arrow Lake
    CPU. The run covers the SHA-384 and SHA-512 tests, the Ed25519 vectors, and TLS handshakes. It proves function, not
    timing or speed. Before v0.16.1, the kernel gave
    [wrong digests](api-compatibility.md#sha-384-and-sha-512-values-before-v0161).
- **SHA-3, SHAKE, cSHAKE, KMAC, and HMAC with SHA-3** share the Keccak permutation with ML-KEM, ML-DSA, and SLH-DSA.
  Each kernel permutes one, two, three, or four independent states.
  - AArch64 Linux runs one state in assembly with general-purpose registers. Apple AArch64 uses the SHA3 instructions,
    and other AArch64 targets run Rust code for one state.
  - AArch64 permutes two states together with the SHA3 instructions. On Linux, a third state runs beside them in
    general-purpose registers. Neoverse V1, V2, and N2 have only one execution pipe for these instructions, so they
    run other kernels than Neoverse V3 and N3. The capability bits of Linux do not name the core. Dispatch takes SVE
    without `FEAT_WFxT` as the sign of these three.
  - x86-64 with AVX-512VL permutes two or four states together. Intel CPUs also use AVX-512 for one state. AMD CPUs
    run one state faster with BMI1 and BMI2.
  - IBM Z absorbs complete blocks with CPACF KIMD, from z14.
  - Other CPUs and Miri use Rust code. `portable-only` does too, except on Apple Silicon: its targets enable the SHA3
    instructions at compile time, so these kernels still run.
- **Adler-32** has a portable Rust kernel on every target: zlib's scalar loop, which reduces both
  sums once per 5,552 bytes.
  - Inputs shorter than 16 bytes run the portable kernel inline on every target, without a kernel
    call.
  - AArch64 selects a NEON kernel when cached runtime detection reports NEON, and a NEON kernel
    with the dot-product extension (`UDOT`) when it reports `FEAT_DotProd`.
  - x86-64 selects, by cached runtime detection, the first kernel that the CPU supports among
    AVX-512 VNNI (with AVX-512F and AVX-512BW), AVX2, and SSSE3. Below 256 bytes, the AVX2 and VNNI
    kernels share one short AVX2 path. AVX-512 without VNNI uses the AVX2 kernel: no measured host selects a
    512-bit kernel without VNNI, and such CPUs can lower their clock for 512-bit code.
  - POWER selects an AltiVec kernel (`vmsumubm`) when cached runtime detection reports AltiVec.
    IBM Z selects a vector-facility kernel when detection reports the vector facility, from z13.
    Earlier IBM Z CPUs use the portable kernel.
  - riscv64 selects an RVV kernel when cached runtime detection reports the V extension. It runs
    on every vector length and uses at most 256 lanes of 32 bits per row.
  - wasm32 selects a SIMD128 kernel when the artifact is built with `simd128`, unless `portable-only`
    is set. Builds without `simd128` use the portable kernel.
  - `portable-only` and Miri select the portable kernel.
  - `checksum::introspect::kernel_for::<Adler32>(len)` reports the selected kernel.
  - Other targets use the portable kernel.
- **X-Wing** has no backend or dispatch of its own. It runs the ML-KEM-768, X25519, and SHA-3
  backends that each target selects for those primitives. X25519 assembly runs on Apple and Linux
  AArch64 and on Linux and Windows x86-64; other targets use portable X25519.
- **HPKE** has no backend or dispatch of its own. Each suite runs the KEM, HKDF-SHA256, and AEAD
  backends that each target selects for those primitives.
- **XXH32 and XXH64** are portable Rust on every target, with no accelerated backend or dispatch.
  They read input words little-endian on every target, as the specification requires.
- **SipHash** is portable Rust on every target, with no runtime dispatch.
  Apple AArch64 rotates each word with a separate `ror` instruction, unless `portable-only` or Miri is active.
  Other AArch64 targets absorb two input words in each loop iteration.
- **ChaCha20Rng** has no backend of its own. It runs the ChaCha20 keystream kernel that cached detection
  selects for ChaCha20-Poly1305 on the target.
- **QUIC-LB** runs on the AES-128 backends. On AES-NI and AES-CE, all Feistel passes run in one target-feature
  scope. Single-pass decryption uses the AES-128 inverse cipher of each backend:
  AES-NI, AES-CE, CPACF KM, POWER8, RISC-V Zvkned and Zknd, or the bitsliced inverse cipher without AES hardware.
- **AES** without AES hardware, and with `portable-only`, runs the table-free fixsliced cipher on every target.
  It encrypts four blocks in each call, with bitwise operations only, so CTR, GCM, GCM-SIV, SIV, CMAC, and
  header protection have no table lookup and no multiplication.
- **Composite ML-DSA** has no backend or dispatch of its own. It runs the ML-DSA-65, Ed25519, ECDSA P-256,
  and SHA-512 backends that each target selects for those primitives.
- **Scalar WebAssembly:** when `simd128` is disabled, hash, AEAD, and Argon2 dispatch exclude SIMD backends.
  This compile-time boundary is separate from `portable-only` runtime dispatch.
- **BLAKE3** has one kernel for each CPU, which serves every input length. A kernel takes groups of chunks,
  of parent nodes, and of extendable-output blocks in vector lanes.
  - x86-64 selects AVX-512 with sixteen lanes, AVX2 with eight, or SSE4.1 with four. A single block uses row vectors.
    With AVX-512, an input of two to four chunks takes one 128-bit lane for each chunk. Zen 5 runs two groups of
    sixteen lanes together, and a single block in general registers.
  - AArch64 uses four NEON lanes, and SVE2 for groups of four chunks on Linux. A single block runs in
    assembly with general-purpose registers.
  - POWER, IBM Z, and RISC-V use four lanes when dispatch selects the vector backend.
  - wasm32 with `simd128` uses four lanes through `core::arch::wasm32`, and the artifact requires a
    SIMD128-capable engine.
  - On other targets, a single block takes the portable compression. Builds with `portable-only`, or for wasm32
    without `simd128`, use the portable backend.
- **P-256 ECDH** is a standalone leaf feature with a safe Rust reference implementation on every
  supported target.
  - Apple and Linux AArch64 select embedded s2n-bignum fixed-base and arbitrary-point assembly
    at compile time, unless `portable-only` or Miri is active.
  - Linux and Windows x86-64 select the baseline or ADX/BMI2 System V kernels after cached runtime
    detection. Windows calls them through `extern "sysv64"`, so both targets run the same bodies.
  - IBM Z checks MSA9 and the PCC query bit for P-256 before each scalar multiplication.
    Machines without that function use the portable implementation.
  - A deterministic provenance transform keeps the AArch64 and x86-64 backends independent of the ECDSA feature.
    It also clears their secret-derived frames, saved-register spill slots,
    and volatile integer registers.
- **P-384 ECDH** is a standalone leaf feature with a safe Rust reference implementation on every
  supported target.
  - AArch64 selects these backends at compile time, unless `portable-only` or Miri is active.
    They are owned inline-assembly field multiplication, squaring, addition, subtraction, and small multiples,
    NEON fixed-base comb selection, and Bernstein–Yang divstep field inversion.
  - x86-64 selects inline-assembly field addition, subtraction,
    and divstep inversion at compile time.
    After cached runtime detection,
    it selects BMI2/ADX field multiplication and squaring and fused in-place point doubling.
    CPUs without BMI2 and ADX use the portable multiplication and point formulas.
  - IBM Z checks MSA9 and the PCC query bit for P-384 before each scalar multiplication.
    Machines without that function use the portable implementation.
  - Other targets use the safe Rust reference implementation.
- **ECDSA P-256** signing and key derivation run the P-256 fixed-base assembly on Apple and Linux AArch64 and on
  Linux and Windows x86-64, unless `portable-only` or Miri is active. Verification of public inputs runs owned field
  kernels: flag-chained assembly on AArch64, and on x86-64 BMI2/ADX `MULX` assembly after cached runtime detection.
  Other CPUs and targets use the portable field.
- **ECDSA P-384** signing and key derivation run the AArch64 fixed-base assembly on Apple and Linux AArch64, and the
  P-384 ECDH fixed-base kernel on Linux and Windows x86-64. Other targets, `portable-only`, and Miri use the portable
  comb.

## Toolchain

`rscrypto` needs Rust 1.100 (`rust-version = "1.100.0"`).
Rust 1.100 became stable on 2026-11-12.
The repository tests with the nightly pinned in [`rust-toolchain.toml`](../rust-toolchain.toml).
It checks the MSRV with the released Rust 1.100.0 toolchain.

Every feature except `nightly` compiles on the declared MSRV for every target in the catalog, with no setting.
The `nightly` feature adds the vector backends of POWER, IBM Z, and RV64.
They use unstable compiler features, so a build for these targets with `nightly` needs nightly Rust.
On other targets, `nightly` changes nothing.

| Target | Backends without `nightly` | Features that `nightly` accelerates | Unstable features |
| --- | --- | --- | --- |
| `powerpc64le-unknown-linux-gnu` | RSA multiplication | `adler32`, `aegis256`, `aes-gcm`, `aes-gcm-siv`, `aes-siv`, `argon2`, `blake3`, `chacha20-rng`, `chacha20poly1305`, `crc16`, `crc24`, `crc32`, `crc64`, `ml-dsa`, `ml-kem`, `poly1305`, `xchacha20poly1305`, `xxh3` | `portable_simd`, `powerpc_target_feature` |
| `s390x-unknown-linux-gnu` | CPACF: AES, SHA-2, SHA-3, P-256, and P-384 | `adler32`, `aegis256`, `aes-gcm`, `aes-gcm-siv`, `argon2`, `blake3`, `chacha20-rng`, `chacha20poly1305`, `crc16`, `crc24`, `crc32`, `crc64`, `ml-dsa`, `ml-kem`, `poly1305`, `xchacha20poly1305`, `xxh3` | `portable_simd`, `stdarch_s390x` |
| `riscv64gc-unknown-linux-gnu` | Scalar instructions: AES, SHA-2, carry-less multiplication, and ML-DSA multiplication | `adler32`, `aegis256`, `aes-gcm`, `aes-gcm-siv`, `aes-siv`, `blake2b`, `blake2s`, `blake3`, `chacha20-rng`, `chacha20poly1305`, `crc16`, `crc24`, `crc32`, `crc64`, `poly1305`, `xchacha20poly1305` | `portable_simd`, `riscv_target_feature` |

Without `nightly`, all other code on these targets is portable Rust, which is slower.
Enable `nightly` in an application, not in a library.
Cargo unifies features, so a library that enables it takes stable Rust from each of its users on these targets.

Unstable features can change between nightlies.
For a build with `nightly`, the tested contract is the pinned nightly.
A newer nightly can fail to build it until `rscrypto` adapts.

Allocator-aware APIs, such as the ML-KEM and ML-DSA `*_in` constructors,
use only the allocator API that is stable in Rust 1.100.
`rscrypto` does not enable `allocator_api`.
Fallible allocator extensions, such as `Box::try_new_in`, stay out of the API until they are stable.

## Supported targets

[`.config/target-matrix.json`](../.config/target-matrix.json) is the catalog of supported targets.
Targets outside it can compile, but they are not part of the tested support contract.
Each target needs its own evidence.

The [CI workflow](../.github/workflows/ci.yml) and the [repository recipes](../scripts/README.md) define current validation:

| Check              | Scope |
| ------------------ | ----- |
| `just check`       | Repairs formatting and lints, checks this Mac, compares the public API with `ct.toml`, and runs the CI tooling checks: script tests, CT tooling tests, and dependency policy. CI checks every other catalog target. |
| Native CI          | Native and portable suites on Linux x86-64, AArch64, POWER, IBM Z, and RISC-V, and on Windows x86-64. The native suites enable `nightly`. Doctests run on Linux x86-64, Linux AArch64, and Windows x86-64. POWER, IBM Z, and RISC-V build on x86-64 and run the transferred artifacts on native hardware, without doctests or the SLH-DSA small-set differentials. RISC-V is skipped on fork pull requests and when no donated runner starts it within 30 minutes; releases wait for it. |
| `just check-macos` | Full local Apple Silicon qualification: native and portable release suites, doctests, internal evidence regressions, and physical RSA assembly checks. `just qualify-macos` queues it in the background before a push or release. |
| `just test-musl`   | Native and portable suites, plus doctests, on a matching x86-64 or AArch64 Linux host. |
| CI compatibility   | Feature, MSRV, and bare-metal compilation. For POWER, IBM Z, RV64, and RV32, it compiles each feature on the MSRV, and with `nightly` on the pinned compiler. It also compiles `portable-only` there on the MSRV. Scalar and SIMD vector execution for `wasm32-unknown-unknown` and `wasm32-wasip1` in Wasmtime. |
| Mobile builds      | CI builds both libraries for `aarch64-apple-ios` and `aarch64-linux-android`. It compiles native and portable code without linking or running an application. |

A configured check is not a passing result for the current revision.
Inspect the matching run artifacts before you qualify a release.
Bare-metal checks do not run on devices.
Wasmtime results do not show browser-engine behavior.
The Windows AArch64 job runs the RFC 8032 signature vectors and OS entropy tests on Windows 11 Enterprise.
It uses the hosted Visual Studio toolset and the repository's pinned native Rust compiler.
The `riscv64-qemu` jobs of CI run the RISC-V
suites under QEMU with the vector, bit-manipulation, and crypto extensions on, so the extension kernels
execute. It proves function, not timing or speed.
Releases require the passing `rscrypto/macos` status for the commit's tree and compiler.
Timing qualification on physical Apple Silicon is a separate local requirement.

[`.github/runs-on.yml`](../.github/runs-on.yml) defines the AWS runner shapes and the Spot policy.
Native CI, cross-build preparation, fuzzing, and CT measurement use separate profiles.
The [runner guidance](../scripts/README.md#native-tooling) explains how to select a profile and when catalog changes take effect.
A smaller runner does not reduce the required test or evidence surface.

Performance and constant-time claims need retained evidence for the exact operation
and configuration.
A target in the catalog, or a passing compile check, does not supply that evidence.
See the [benchmark record](../benchmark_results/OVERVIEW.md) and the [constant-time evidence model](constant-time.md).

Retained POWER, IBM Z, and RISC-V evidence covers native unit and backend behavior
and focused portable-versus-accelerated tests.
For Windows AArch64 runtime evidence, check the `aarch64-win` job for the revision.
Windows x86-64 has native runtime evidence.

`os-entropy` reads the operating system on Linux, Android, macOS, iOS, Windows, and `wasm32-wasip1`.
It does not compile for the bare-metal targets or `wasm32-unknown-unknown`.
On those targets, the `*_with` constructors take entropy from the caller.

For `wasm32-unknown-unknown`, [the rustls provider](../rscrypto-rustls/README.md#features) needs caller entropy and disabled default features.
CI checks provider compilation on this target. The Wasmtime vectors cover the core library only.

Apple Silicon is the only supported macOS architecture.
`x86_64-apple-darwin` is not in the catalog, and it is not tested or maintained.
It can compile by chance, but that does not make it a supported target.

## Inspect one build

Backend availability changes with the primitive, the target, the compiler, and the CPU.
Use `rscrypto::platform` and the `introspect` example to inspect one build:

```bash
cargo run --example introspect --features 'crc32,sha2,chacha20poly1305'
```

On POWER, IBM Z, and RV64, add `nightly` to the features to inspect the vector backends.

The example prints the CRC-32C and SHA-256 kernels for 64, 4,096, and 1,048,576 bytes. It also prints the ChaCha20-Poly1305 backend.
For a checksum, `checksum::introspect::kernel_for::<T>(len)` reads the production selection for that length. [Example source](../examples/introspect.rs)

For target-specific timing claims, see [`constant-time.md`](constant-time.md).
For performance evidence, see [`benchmarking.md`](benchmarking.md).
