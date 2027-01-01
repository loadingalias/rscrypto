# Changelog


## [0.16.2](https://github.com/loadingalias/rscrypto/compare/v0.16.1...v0.16.2) - 2027-01-01
- Every feature now compiles on stable Rust for `powerpc64le-unknown-linux-gnu`, `s390x-unknown-linux-gnu`, and `riscv64gc-unknown-linux-gnu`. Before, features such as `aes-gcm`, `chacha20-rng`, and `ml-kem` stopped with error `E0554` there, unless the build used `portable-only`.
  
  **On these three targets, enable the new `nightly` feature to keep the vector backends.** They need nightly Rust. Without `nightly`, the affected features run portable Rust, or the CPACF and scalar RISC-V instructions that stable Rust can use. The results are the same, but the speed is lower. The constant-time evidence for these targets covers only builds with `nightly`. On all other targets, `nightly` changes nothing.

- Clear ChaCha20-Poly1305 gather output on AArch64 when the input iterator panics on drop.

- On x86-64 Linux and Windows, each AES-GCM key is 1,024 bytes smaller, and a program that uses AES-GCM is about 72 KB smaller. rscrypto no longer has the kernel for batches of 128 blocks. In an HTTP/2 server on AMD Zen 5, AES-128-GCM responses of 1 KiB and 1 MiB took 3% more CPU time with this kernel than with the kernel for batches of 64 blocks. That kernel now also processes messages of 4 KiB and more. A loop that only encrypts such messages can be slightly slower. No measurement exists for that case.

- SHA-3, SHAKE, cSHAKE, KMAC, and HMAC with SHA-3 take less time on Arm64 Linux. On Graviton4, one SHA3-256 or SHAKE128 message takes 5% to 6% less time, and `digest_pair` takes 42% less. ML-KEM-768 key generation takes 21% less time there, and ML-DSA-65 key generation 16% less. On Graviton5, one SHA3-256 or SHAKE128 message takes about 10% less time, and ML-KEM-768 key generation 10% less. SLH-DSA with SHAKE also gains. Outputs stay the same.

- On AMD Zen 5, BLAKE3 now aligns the loop for 17 to 32 chunks to 64 bytes.
  On Windows, one thread hashed 64 KiB in 3% less time than a rebuild of 0.16.1 (median of 12 runs per build).
  The rebuild did not reproduce the slowdown in the 0.16.1 release benchmarks.

- Calls with a secret now overwrite all of the stack that they use, also with Cargo's default release profile. In 0.16.0 and 0.16.1, the overwrite was too short in the calls below, so parts of a key or of a keyed state could stay on the stack. In the release profile of this repository:
  - On x86-64 and Arm64: `decrypt_in_place_segments` of ChaCha20-Poly1305, and `encrypt_into` and `decrypt_into` of XChaCha20-Poly1305. On POWER: only the first one.
  - On x86-64 Windows, also: ML-DSA signing and key generation, RSA key generation, `ChaCha20Rng`, HMAC, HKDF, and PBKDF2 with SHA-2, keyed BLAKE2b and BLAKE3, and XChaCha20-Poly1305 in place.
  - On Arm64 Windows, also: Poly1305 and HMAC with SHA-3.
  - On 32-bit Arm: AEGIS-256, Ed25519, X25519, SLH-DSA-SHA2-192f, and HMAC with SHA-2.
  
  With Cargo's default release profile, the overwrite was too short in more calls. Examples are Argon2 on each system, RSA key generation on x86-64 and Arm64, and SLH-DSA with SHA-2 on Arm64. Some constructors also left a second copy of the key that they return. The new sizes leave room for other compiler versions, and they fit the code of Rust 1.100, 1.101, and the 1.103 nightly.
  
  On each system, AEGIS-256 `decrypt_into` no longer leaves the valid tag of a rejected message on the stack.
  
  On x86-64 Linux with AVX2, the ChaCha20-Poly1305 kernels returned with a product of the one-time Poly1305 key in a register, and the next function could save it on the stack. They now clear this register. With AVX-512, `encrypt_gather` could leave one byte of the plaintext there in the same way.
  
  On x86-64 Windows, AES-GCM, AES-GCM-SIV, AES header protection, ChaCha20-Poly1305, and keyed BLAKE3 left keys or hash states on the stack outside the overwritten part. The Windows calling convention passes vectors there, and a stack probe saves registers there. These functions now pass the vectors in registers, and the BLAKE3 kernel for Zen 5 clears the registers that a probe saves.
  
  On Arm64, `with_data_independent_timing` no longer leaves a copy of the result of your closure on the stack.
  
  To limit the cost, `ChaCha20Rng` now overwrites its stack once for each read, not once for each 480 bytes. The `try_generate_with` functions of the P-256 and P-384 ECDH keys overwrite 512 bytes, not 4 KiB or 8.5 KiB.
  
  On Linux, ML-KEM encapsulation and decapsulation need 3 to 14 KiB less stack. ML-KEM key generation and ML-DSA signing need up to 3 KiB more.

- On Apple platforms, `os-entropy` reads `CCRandomGenerateBytes` in place of `getentropy`, because the App Store refuses `getentropy` on iOS, tvOS, watchOS, and visionOS. `EntropyError::raw_os_error` gives the CommonCrypto status there.
## [0.16.1](https://github.com/loadingalias/rscrypto/compare/v0.16.0...v0.16.1) - 2026-12-28
- A prepared ML-KEM-768 key pair takes 29% less time to generate on Intel and 39% less on AMD Zen 5. On Arm64, each operating system now uses the vector sampler for the matrix. Before, only Linux used one. Keys and ciphertexts stay the same.

- BLAKE3 takes less time on x86-64 CPUs with AVX-512. On AMD Zen 5, one thread takes 15% to 44% less time for up to 4 KiB, 2% less for 16 KiB, and 28% less from 64 KiB. On Intel, one thread takes up to 28% less time for up to 4 KiB, and the same time for longer inputs.
  `Blake3::update_reader` on one thread takes 22% to 26% less time on Zen 5. It uses a stack buffer of at most 64 KiB and does not allocate.
  Above 16 KiB on Zen 5, the gain depends on the program. In one of four benchmark programs, on Windows, inputs from 64 KiB to 1 MiB take 19% to 25% longer than in 0.16.0. The cause is not known.
  Hash outputs and the public API stay the same.

- SHA-384, SHA-512, and SHA-512/256 are correct on x86-64 processors with the SHA-512 instructions, for example Intel Arrow Lake-S and Lunar Lake. Each release from 0.1.0 to 0.16.0 used an incorrect word order there and gave wrong digests. HMAC, HKDF, PBKDF2, Ed25519, P-384, and RSA with these hashes were also wrong, so valid certificate signatures failed. SLH-DSA with the SHA2-192 and SHA2-256 sets and composite ML-DSA-65 were wrong too.
  Values that such a processor made with an earlier release do not match the new ones. Make these digests, tags, derived keys, Ed25519 public keys, SLH-DSA key pairs, and signatures again: see the [migration steps](https://github.com/loadingalias/rscrypto/blob/main/docs/api-compatibility.md#sha-384-and-sha-512-values-before-v0161).
  bobcat88 reported this defect in [Subrosa issue 12](https://github.com/rebasedinc/subrosa/issues/12).

- `HmacSha256`, `HmacSha384`, and `HmacSha512` have `compute_into`. It writes the tag of a message in parts and does not change the keyed value. So one key schedule serves many messages, also from more than one thread at a time.

- SHA-384 and SHA-512 take 16% to 30% less time on x86-64 CPUs that have AVX-512 but no SHA-512 instructions, measured on Intel and AMD Zen 5. HMAC with these hashes takes 12% to 29% less time. CPUs with AVX2 also have a new kernel. Digests and tags stay the same.

- The feature `crc32` has the new type `Crc32Bzip2`. It computes CRC-32/BZIP2, the checksum of each bzip2 block, with the carry-less multiply kernels of the other CRCs. The other checksums stay the same.

- The [v0.16.1 survey](https://github.com/loadingalias/rscrypto/blob/fd71ece60c15c63e7b1193b7b179842bc458effc/benchmark_results/OVERVIEW.md#ratios-by-operation) lists 748 medians that missed the 3% target across 11,316 comparisons. In 722 cases the full ratio interval fell below 0.97, against 884 cases in the survey of December 25. The other 26 missed the target on the median alone. No host of the survey has the x86-64 SHA-512 instructions, so the survey gives no time for the corrected kernel.
## [0.16.0](https://github.com/loadingalias/rscrypto/compare/v0.15.0...v0.16.0) - 2026-12-27
- RSA key generation accepts caller randomness and works without `os-entropy`: `RsaPrivateKey::try_generate_with` takes the modulus size, a policy, and a closure that fills the 48-byte seed of the internal HMAC_DRBG.
  `RsaKeyGenerationError` is now generic over the error of the random source, and `Random(error)` replaces `EntropyUnavailable`. `generate` and `generate_with_policy` return `RsaKeyGenerationError<EntropyError>`.

- AEAD gather encryption, segmented decryption, and the calls into uninitialized output no longer turn Arm data-independent timing (DIT) on and off for each call. The in-place calls never did. To use DIT, hold one `traits::ct::with_data_independent_timing` scope around the calls.

- AES modes take less time on x86-64 and Arm64, above all for short messages and new keys. Measured on Intel, AMD, and Graviton4 against v0.15.0:
  AES-GCM seals and opens 64 bytes in about half the time. AES-GCM-SIV takes 14% to 58% less time, depending on the size. AES-SIV takes a third of the time for 16 bytes and half for 64 bytes. An AES header-protection mask takes 16% to 45% less time, and a four-pass QUIC-LB block 6% to 19% less.
  On x86-64 without AVX-512, AES-GCM takes 14% to 85% less time, and AES-GCM-SIV takes a third of the time or less.
  Ciphertexts, tags, and the public API stay the same.

- An Ed25519 public key that a secret key derives holds only affine coordinates. Before, it kept the projective coordinates of the scalar multiplication. They can show bits of the secret scalar to code that reads the memory of the public key. Encoded keys and signatures stay the same.

- BLAKE3 streaming updates compress the complete blocks of a chunk in one kernel call. On AArch64, short updates no longer make one call for each block.

- BLAKE3 takes less time on AArch64: about half for extendable output of 256 bytes or more, and 20% to 40% less for inputs of 2.3 to 3 KiB. IBM Z, POWER, RISC-V, and WebAssembly SIMD128 now also write extendable output in four vector lanes. Each CPU has one BLAKE3 kernel, and `hashes::introspect` reports it for every input length. Hash outputs stay the same.

- Calls with a secret leave no key material on the stack. Each AEAD, MAC, key derivation, password hash, random generator, key-exchange, and private-key operation now overwrites the stack that it used. Before, many calls left round keys, hash states, parts of a private scalar, secret polynomials, or the correct tag of a rejected message there. A constructor that returns a key by value leaves no second copy. A caller that moves a returned secret still leaves a copy in its own frame.
  The overwrite costs 2 ns to 41 ns for most calls on Intel, AMD, and Graviton4. An ephemeral P-256 or P-384 key takes 33 ns to 146 ns longer, and a fill of 4 KiB from `ChaCha20Rng` 7% to 14% longer. The preparation of an ML-KEM decapsulation key takes 3% longer on Graviton4 and up to 7% longer on Intel. The other ML-KEM, ML-DSA, X-Wing, and HPKE calls change by about 2% or less on both.
  ML-KEM, ML-DSA, and X-Wing calls with a secret can use up to 16 KiB more stack. The overwrite has the same size on every target, also on microcontrollers.

- Compile checks now cover the library on Arm64 iOS and Android. They do not run code on a device.

- Composite ML-DSA-65 with P-256 now writes the ECDSA signature directly into the output buffer. The canonical DER encoding stays the same.

- Ed25519 public keys derive faster on Arm64 Linux and macOS, because they use the assembly that signatures already use. The keys and the public API stay the same.

- Ed25519 verifies signatures faster on Arm64 Linux and macOS with both imported and reused public keys. Strict signature checks and the public API stay the same.

- `Ed25519Keypair` and `EcdsaP256Keypair` have `try_generate_with_in` and `from_pkcs8_der_in`. They write the secret key directly into a box from the allocator of the caller, such as an allocator of locked memory.

- Gather encryption copies short slices into the output and seals them there with the in-place kernels. A long AES-GCM slice still goes straight to the kernel.
  On x86-64 with AVX-512, an AES-GCM record with more than one payload slice stays on the wide kernels. On Linux x86-64 without AVX-512, ChaCha20-Poly1305 records above 1 KiB seal in one pass.
  On x86-64 with AVX-512 and on AArch64, short AES-GCM messages start sooner: no load waits for the stores before it.
  The output can hold plaintext until the call returns. A failed seal leaves none of it there.

- HMAC-SHA-2, HMAC-SHA-3 and standalone Poly1305 verification now clear the temporary tag on both success and failure. The verification result and error type stay the same.

- On Arm64, data-independent timing (DIT) covers each RSA private-key call from start to end, and each thread of a parallel Argon2 fill. Before, RSA key import and export, the removal of padding, and the added Argon2 threads ran without it.

- On IBM Z, `Argon2Block` is aligned to 8 bytes, not to 64, and an Argon2 call takes less stack.

- RapidHash takes less time for the keys of hash maps, for inputs above 16 bytes on x86-64, and for long writes to `RapidStreamHasher` on x86-64. Hash outputs and the public API stay the same.

- RSA key generation takes less than half the time. An RSA-3072 key takes 174 ms on Graviton4. It took 395 ms before.
  Each generated prime passes trial division by 1,024 primes and 5 Miller-Rabin rounds, as FIPS 186-5 Table B.1 asks for 1024-bit primes. It ran 32 rounds before. Import still tests each prime with 32 bases.
  The rounds run in pairs, and the Montgomery setup of a secret prime uses six squarings, not one step for each bit. Key import uses both.

- RSA keys of each even length from 2048 through 8192 bits work. Before, key generation and import refused about half of these lengths, such as 2112, 3074, and 3136 bits. Signing and decryption failed at random when the length is not a multiple of 8, for example in 40% of the calls at 3138 bits. Keys of 2048, 3072, and 4096 bits had none of these failures.
  A signature with a caller-supplied random source ignores the bits above the modulus length in each blinding value. Before, it refused a value with one of these bits.

- Short AEGIS-256 messages take 4% to 19% less time. Poly1305 takes 4% to 39% less time up to 256 bytes on x86-64. BLAKE3 takes 4% to 11% less time up to 1 KiB on Arm64. On AMD, AEGIS-256 takes 7% longer to encrypt 16 KiB. Tags, digests, and ciphertexts stay the same.

- The new feature `internet-checksum`, a part of `checksums`, adds `InternetChecksum`. It computes and checks the checksum of an IPv4 header, and computes the checksum of a UDP datagram over IPv4 and IPv6 (RFC 1071). Use it in a program that builds or reads whole packets.

- The [v0.16 development survey](https://github.com/loadingalias/rscrypto/blob/v0.16.0/benchmark_results/OVERVIEW.md#ratios-by-operation) lists 933 medians that missed the 3% target across 11,296 comparisons. In 884 cases the full ratio interval fell below 0.97. The other 49 missed the target on the median alone. The December 25 survey predates stack cleanup, MAC verification changes, RSA changes, caller-owned keys, certificate error handling and the Internet checksum. The separate TLS first-flight and verification checks give no performance ranking.
## [0.15.0](https://github.com/loadingalias/rscrypto/compare/v0.14.0...v0.15.0) - 2026-12-15
- Add direct AEGIS-256 and XChaCha20-Poly1305 seal and open operations for caller-owned buffers.

- Batch independent BLAKE3 inputs of different lengths on AVX-512. Reduce single-pair merge and XOF overhead. Start serial BLAKE3 reader batches at 64 KiB on native AMD x86-64. The first read stays at 1 KiB. A reader panic can leave the current batch unabsorbed.

- Clear sensitive buffers with a zero fill and a compiler read barrier on supported native targets.
  Keep volatile stores on other targets and under Miri.
  Keep portable BLAKE3 compression inside its block loops.
  Give each admitted worker a subtree in parallel BLAKE3 hashing.

- Hash independent messages in order with Blake2b256::digest_batch and Blake2b512::digest_batch. Both methods accept mixed lengths and need no allocation.

- Reduce BLAKE3 streaming scratch work and Bao decoder setup. Tune parallel hashing on Zen 5 Linux and Intel Windows. Select final-block compressors directly on x86-64.

- Reduce ML-DSA signing stack use by reusing two polynomial buffers after their last reads.

- Reduce temporary key copies in BLAKE3 hashing and batches.
  Use the eight-word compression result for portable chunk chaining.
  Avoid streaming hasher construction when Bao checks subtree ranges.
  Validate a single pair once in `Blake3Tree::merge_level`.
  Hashes and verification results stay the same.

- Reduce the work per SHA-256 round on AArch64. Use three-input XOR instructions for AEGIS-256 on x86-64 with AVX-512VL. Keep AEGIS-256 block operations inline on RISC-V and in vector registers on POWER.

- Remove secret-dependent branches that Valgrind Memcheck found. P-384 field inversion, the ML-DSA field arithmetic, the portable ML-KEM base-case multiplication, and the Poly1305 block functions no longer use checked arithmetic on secret values. RSA private operations range-check and reduce secret representatives without branches, including the RSA-2048 AArch64 Montgomery reduction. P-256 and P-384 key generation checks each candidate scalar without an early exit. The Ed25519 and X25519 base-point multiplication and the portable P-256 and P-384 ECDH multiplication recode the secret scalar without checked arithmetic. The portable X25519 public-key derivation maps the Edwards point to its Montgomery coordinate without a branch. On AArch64, ECDSA secret-key import and key generation check the scalar range with data-independent timing set. Results are unchanged.

- Speed up AES-128-GCM and AES-256-GCM key construction. A new key computes only the GHASH powers that short messages use: 16 with AVX-512 on x86-64, four on other x86-64 CPUs, and eight on AArch64 macOS and Linux. The first message that reaches a wider batch kernel computes the powers of its window. The context is built in the caller's storage on every target. Ciphertexts and tags are unchanged.

- Speed up BLAKE3 one-shot hashing, keyed hashing, key derivation, and XOF absorption of inputs longer than one chunk. Each tree level now compresses its parent nodes in full-width batches, and only the levels next to the root use narrow batches. On AArch64 Linux and macOS, the assembly and SVE2 kernels now accept input at any address, so an input that does not start on an 8-byte boundary no longer falls back to a slower per-block path. When a one-shot input or a streaming update ends in a partial chunk, its last complete chunks and the partial chunk share one SIMD pass where that costs less: four, eight, or sixteen lanes with AVX-512, and four lanes with NEON. `Blake3Tree::merge_level` no longer fills and clears 1,536 bytes of scratch on each call, and it merges a single pair with one compression. Keyed and derive-key trees clear only the slots and copies that a call uses; plain trees hold chaining values of public input and skip those clears. The Bao decoder hashes each chunk directly instead of through a streaming subtree. Outputs are unchanged.

- The [v0.15 benchmark record](https://github.com/loadingalias/rscrypto/blob/v0.15.0/benchmark_results/OVERVIEW.md#ratios-by-operation) lists all 1,165 medians that missed the 3% target across five platforms. In 1,113 of 11,186 comparisons, the full ratio interval fell below 0.97. Another 52 missed the target on the median alone. During v0.15 development, BLAKE3 losses fell from 825 to 75. TLS 1.3 handshake losses rose from 39 to 55.
## [0.14.0](https://github.com/loadingalias/rscrypto/compare/v0.13.0...v0.14.0) - 2026-12-10
- Existing `ChaCha20Poly1305::seal_random*` calls now fail at compile time.
  Move a fresh key into `ChaCha20Poly1305SealingKey`. Its 12-byte nonces work with existing receivers.
  For random 24-byte nonces, use XChaCha20-Poly1305 on both peers.
  Generic random sealing requires `RandomNonceAead`.

- The `getrandom` feature is now `os-entropy`, and rscrypto reads operating-system entropy itself, with no dependency. `entropy::fill` reads it: `getrandom` on Linux and Android, `getentropy` on Apple targets, `ProcessPrng` on Windows, and `random_get` on WASI preview 1. Each helper that returned `getrandom::Error` now returns `EntropyError`. A failed read zeroes the output. Linux and Android need glibc 2.25, musl 1.1.20, or Android API 28. A target with no operating-system source fails to compile with the feature; use the `*_with` constructors there.

- CRC and Adler-32 now select their kernels from the process CPU capabilities.
  Remove `CrcForce`, `CrcConfig`, `Adler32Force`, `Adler32Config`, and their `config()` accessors.
  Remove the `RSCRYPTO_CRC*_FORCE` and `RSCRYPTO_ADLER32_FORCE` environment settings.
  Move read-only reports from `checksum::diag` to `checksum::introspect`.
  The CRC reports drop `SelectionReason` and the `reason` and `effective_force` fields.
  Use `kernel_for::<T>(len)` to inspect the selected kernel.
  To restrict CPU capabilities, call `platform::expert::try_set_override` before detection in a fresh process.
  
  Remove the `diag` Cargo feature. Hash and AEAD introspection use their primitive features.
  Use `auth::argon2::active_kernel()` to report the Argon2 compression kernel.

- `rscrypto::expert::MlDsa65EcdsaP256PendingSignature` signs `id-MLDSA65-ECDSA-P256-SHA512` with external component signers, such as Windows CNG, a TPM, or a Secure Enclave. It gives the signers `M'` or its SHA-256 digest; ML-DSA-65 signs `M'` with `MlDsa65EcdsaP256::LABEL` as its context. It then assembles the composite signature from the two halves and verifies it. `MlDsa65EcdsaP256PublicKey::from_components` binds the two component public keys into one composite key.

- Accelerate BLAKE3 hashing of aligned groups of four chunks on little-endian AArch64 Linux with SVE2.

- Adler-32 adds inputs shorter than 16 bytes inline, four bytes per step, without a kernel call.

- AES-GCM gather sealing on POWER, which the TLS record layer uses, runs the fused in-place POWER kernel.

- On x86-64 CPUs with AVX-512, CRC-32 and the other CRCs that fold with VPCLMULQDQ, and Adler-32 with AVX-512 VNNI, align their 64-byte loads to the cache line for inputs longer than 32 KiB. A load across two cache lines reads both, which costs about a fifth of the throughput on data from L2; glibc places large allocations 16 bytes past a page boundary. From 2 KiB, the Adler-32 VNNI kernel also takes two blocks per step with eight accumulators. On Xeon 6975P-C, CRC-32 of 1 MiB now runs at 123.1 GB/s, up from 93.4, and Adler-32 at 131.3 GB/s, up from 86.0; libdeflate 1.26.1 runs at 123.3 and 125.5. From 4 KiB, Adler-32 is up to 45% faster on Zen 4 and up to 41% on Zen 5.

- Argon2 on POWER8 and IBM Z computes the BlaMka products in vector registers, with vmulouw and vmlof. The POWER kernel now requires POWER8 vector support.

- ChaCha20Rng returns each word from its buffered chunk without the general byte-copy loop.

- A debug build (Cargo `dev` profile) of BLAKE3 and BLAKE2b now needs little stack. No function of the library needs a frame above 64 KiB on x86-64, AArch64, POWER, IBM Z, or RISC-V Linux, down from 750 KB for the BLAKE3 AVX-512 kernel and 81 KB for BLAKE2b. The one exception is the BLAKE3 reader (`Blake3::update_reader` and `update_file`), which holds its 64 KiB stack buffer by design and now needs at most 68 KB, down from 199 KB. Builds without debug assertions compile the same machine code for the BLAKE3 and BLAKE2b kernels.

- A debug build (Cargo `dev` profile) of the TLS 1.3 path of `rscrypto-rustls` now needs little stack. No rscrypto function on that path needs a frame above 64 KiB, and the deepest handshake of the provider's stack worker uses at most 138 KB on x86-64 Linux, AArch64 Linux, and x86-64 Windows, down from 1.3 MB. Builds without debug assertions compile the same machine code for the changed arithmetic and kernels. The constructors of boxed ML-DSA, ML-KEM, and X-Wing keys (the `*_in` functions) now get zeroed memory from the allocator (`Allocator::allocate_zeroed`) and fill it in place, so a by-value copy of the key no longer passes through the stack.

- Document retained post-quantum benchmark results and link migration evidence.

- Use IBM Z PCC for supported P-256 and P-384 ECDH operations. Reduce Ed25519 public-key import and verification work.

- ECDSA P-384 on targets without its field assembly (POWER, IBM Z, RISC-V, Windows on Arm, WASM, and `portable-only` builds) now uses the owned P-384 field arithmetic of P-384 ECDH, in place of code derived from Fiat-Crypto.

- The encryption guide shows how to generate a key, store a nonce, and decrypt a message with XChaCha20-Poly1305.

- Link two rscrypto packages into one binary, such as two versions, or a Git and a registry copy of one version. Each assembly routine is now a Rust naked function, so its symbol and labels are unique to its package, also under fat LTO.

- List ML-KEM, ML-DSA, and SLH-DSA in the package description and link the migration guide.

- ML-DSA key generation compacts its secret noise without bit-by-bit memory updates, samples two noise streams at a time, and expands matrix rows in pairs, as signing and expanded-key import now also do.

- ML-DSA key generation, verification, and signing with an unprepared key are faster. Signing with an unprepared key expands the public matrix once per signature, not once per rejection attempt, except on bare metal (target_os none or uefi), which keeps its smaller stack bounds. Matrix rejection sampling runs eight candidates at a time with AVX2 on Linux and Windows x86-64. The secret-noise sampler compacts the four bit planes of a block with one fixed-shift network.

- ML-KEM-768 and ML-KEM-1024 encapsulation and decapsulation with an encoded key draw their encryption noise in batched SHAKE256 streams, as prepared keys already did.

- ML-KEM decodes 12-bit polynomials, including secret keys, sixteen or thirty-two coefficients at a time with AVX2 or NEON, in constant time.

- ML-KEM runs POWER8 vector NTT, inverse NTT, and base multiplication on little-endian POWER, through the four-lane schedule of IBM Z.

- Importing an expanded ML-DSA secret key (`try_from_slice`, `from_pkcs8_der`, and their `_in` forms) now needs about half the stack: its validation holds s1 and one row of s2 and t0, not the whole signing state. On POWER, the ML-DSA-87 import frame fell from 28,096 to 13,792 bytes. The validation also skips 3K polynomial transforms (24 for ML-DSA-87), and it accepts and rejects the same keys with the same errors.

- On AArch64, `with_data_independent_timing` clears the stack slot of its result before it restores DIT, so a scope that returns a secret by value, such as HPKE `setup`, leaves no extra copy of it. ML-KEM key generation, preparation, encapsulation, and decapsulation, X-Wing encapsulation, and the HPKE `*_in`, single-shot `seal`, and single-shot `open` forms build their secret results in place. The HPKE key schedule builds its context without a moved copy on every target. On AArch64, stack use falls by up to 9.0 KB for ML-KEM key generation, 6.8 KB for HPKE X-Wing seal, and 4.4 KB for X-Wing encapsulation.

- On IBM Z, ECDSA P-256 and P-384 signing and public-key derivation compute the fixed-base product with the PCC instruction when the CPU offers it, as ECDH does.

- On POWER, ML-DSA now blinds the forward NTT of secret polynomials in every build, including `portable-only`. Before, only the vector backend blinded it. Some POWER10 hosts run scalar multiplies with fewer slow samples on zero operands than on random operands, so repeated small coefficients no longer reach the scalar multiplier. Signatures and keys do not change. On POWER, the zero-operand scalar Montgomery and scalar inverse NTT timing cases are now diagnostics; the dense cases stay required.

- On RISC-V, the scalar AES kernels (Zkne and Zknd) use stable `asm!`: the RV64 AES backends no longer need the unstable `riscv_ext_intrinsics` feature. They still need nightly Rust for `portable_simd` and `riscv_target_feature`.

- On RISC-V, the Zknh SHA-2 kernels build on stable Rust 1.100: `sha2` and the features that need it no longer need nightly Rust on `riscv64gc-unknown-linux-gnu` or `riscv32imac-unknown-none-elf`.

- On RISC-V with Zvkned or Zkne, AES-128 and AES-256 key setup uses the vector (`vaeskf1`, `vaeskf2`) or scalar (`aes64ks1i`, `aes64ks2`) key schedule instructions in place of a per-byte GF(2^8) S-box, so AES-GCM, AES-GCM-SIV, AES-SIV, and QUIC key construction is faster.

- On x86-64, the AVX2 Ed25519 and X25519 fixed-base path now splits each selected entry of the IFMA basepoint table, so builds that run this path, such as Windows, carry one 80 KB table instead of two.

- P-256 ECDSA signing on x86-64 CPUs without BMI2 uses the portable order reduction. Before, it ran a BMI2 instruction and stopped with an illegal-instruction fault.

- P-384 field arithmetic keeps its Montgomery quotient as a shift and an add on secret limbs. LLVM folded it into a multiply by 2^32 + 1, and IBM Z then multiplied a secret limb in hardware (MSGR) in P-384 ECDH without the PCC instruction. IBM Z P-384 ECDH and ECDSA now keep the fixed-work multiplier for every secret product.

- Portable XXH3 hashes long inputs in fixed-size stripes with constant secret offsets.

- Reduce AES-GCM gather encryption time for short records on Arm with AES and PMULL.

- Reduce allocations in RSA key encoding and generation. Reuse SHA-2 dispatch and HKDF length calculations.

- RSA private operations on POWER, IBM Z, and RISC-V use width-specialized Montgomery kernels for RSA-3072 and RSA-4096 primes.

- Secret copies that the code left uncleared are now cleared: the AES-GCM GHASH key-power chain and POLYVAL-domain hash key, the HMAC and PBKDF2 prefix states that the key schedule moved out of its frame, the PBKDF2-SHA256 one-iteration tail block, the padded Keccak state of the cSHAKE and SHAKE readers, the MGF1 digest blocks of RSA-OAEP and RSA-PSS, the Argon2 H' chain blocks and their BLAKE2b state, the ECDSA nonce and blinding HMAC blocks, and the XChaCha20-Poly1305 subkey and HChaCha20 state on every exit.

- Secret masks and selections pass through one register barrier on every target with stable `asm!`, in place of per-target `black_box` calls. ECDSA, ECDH, RSA, Ed25519, X25519, ML-KEM, and ML-DSA keep these values in registers, so LLVM cannot turn them into branches or early exits. On WASM the barrier is `black_box`. ML-KEM byte comparisons, including the PKCS #8 pairwise check, now use the barrier too.

- SLH-DSA secret-key import now checks the regenerated PK.root in fixed time, so the time of a rejected import no longer shows how much of the root matched.

- SLH-DSA-SHA2-128s key generation, PKCS #8 import into a caller allocation, and deterministic and hedged signing now carry the ct-intended constant-time claim. See docs/constant-time.md for the evidence.

- Speed up portable X25519 on POWER, IBM Z, RISC-V, WASM, and other targets without the X25519 assembly: one carry pass per field multiplication, a one-product multiplication by the ladder constant, and carry-free ladder subtractions cut each ladder step by 9% to 24% of its instructions. Ed25519 and the X25519 public key gain from the same multiplication. `X25519PublicKey::from_bytes` and `X25519PublicKey::basepoint` are now `const fn`.

- Standalone Poly1305 and SipHash (SipHash13, SipHash24, and SipRandomState) now carry the ct-intended constant-time claim for the key and the keyed state. See docs/constant-time.md for the evidence.

- The NEON, RVV, and AVX2 Poly1305 kernels of ChaCha20-Poly1305 and XChaCha20-Poly1305 clear their derived key powers when a message completes, as the AVX-512 IFMA kernel already does.

- The portable AES cipher and the SHA-1 of `WebSocketAcceptDigest` are now rscrypto's own code, in place of code adapted from RustCrypto `aes` and `sha1`. This covers the bitsliced AES, the RISC-V AEGIS-256 state update, and the portable, x86-64 SHA-NI, and AArch64 SHA-1 kernels. Results are unchanged.

- The portable SHA-1 core runs its 80 rounds unrolled in registers again, which restores WebSocket SHA-1 speed on POWER, IBM Z, and RISC-V.

- Without AES hardware, AEGIS-256 runs the bitsliced fixslice AES round on every target, as RISC-V already did. It replaces the per-byte GF(2^8) inversion, so AEGIS-256 on WebAssembly, x86-64 without AES-NI, AArch64 without AES, and `portable-only` builds is faster.

- Without AES hardware, including WebAssembly, x86-64 without AES-NI, and `portable-only` builds, AES-GCM, AES-GCM-SIV, AES-SIV, QUIC header protection, and QUIC-LB run the bitsliced fixslice AES on every target. It encrypts four blocks in each call and replaces the per-byte GF(2^8) inversion of the previous portable cipher. On a target with an AES hardware backend and `alloc`, a key that this fallback serves allocates its schedule once at construction, as on RISC-V before, so a key that hardware serves stays small. Construction with AES hardware, on WebAssembly, or without `alloc` does not allocate. Sealing, opening, and mask generation never allocate.

- x86-64 SHA-384 and SHA-512 rounds compute Maj with one XOR fewer.

- XXH3-64 and XXH3-128 of 129 to 240 bytes with the default seed run scalar rounds with constant secrets.
## [0.13.0](https://github.com/loadingalias/rscrypto/compare/v0.12.0...v0.13.0) - 2026-11-23
- Add Adler-32 from RFC 1950, the checksum of zlib streams and HTTP `deflate`, behind the new `adler32` leaf feature, part of `checksums`. `Adler32` implements `Checksum`: one-shot `checksum`, incremental `update`, `finalize`, `reset` to the standard initial value, and `with_initial` to resume from an earlier checksum. It implements `ChecksumCombine` with zlib's `adler32_combine` semantics for every length. `Adler32::resume` is the const form of `with_initial`, under `std` the state implements `std::io::Write`, and with `alloc` `Adler32::buffered()` and `checksum::buffered::BufferedAdler32` coalesce short updates as the CRC wrappers do. `checksum::config::Adler32Force` and `Adler32Config`, with `RSCRYPTO_ADLER32_FORCE`, force a kernel for testing as the CRC force controls do. It needs neither `alloc` nor `std` and keeps no input. AArch64 uses NEON kernels, with the dot-product extension where the CPU has it. x86-64 uses SSSE3, AVX2, and AVX-512 VNNI kernels. POWER uses an AltiVec kernel, and IBM Z from z13 a vector-facility kernel. riscv64 uses an RVV kernel where the CPU has the V extension, and wasm32 builds with `simd128` use a SIMD128 kernel. Other targets use the portable kernel. It is non-cryptographic: it detects accidental corruption and gives no authentication. CRC outputs are unchanged.

- Add `AeadGather::decrypt_in_place_segments` for AES-128-GCM, AES-256-GCM, and ChaCha20-Poly1305.
  It decrypts one ciphertext in place across ordered segments, such as a TLS record split between two
  receive buffers, with one tag check and no copy or allocation. Each backend runs its single-buffer
  kernels on every segment and stages only the block that crosses a seam. A failed tag check zeroes
  every segment.

- Add `Blake3::update_file` to hash from an existing file's current position through EOF with advisory, bounded file buffering. It preserves incremental hash state and read-error behavior, uses stack input storage for small files, and clears owned input storage. Generic `update_reader` buffering remains available for other readers.

- Add `hashes::expert::BLAKE3_PORTABLE_SOURCE`, the source text of the portable BLAKE3 compression function. rscrypto compiles the same file as its Portable kernel. The text uses only `core`, has no `unsafe` code and no conditional compilation, and builds with Rust 1.85 or later, edition 2024. Code that cannot link rscrypto can embed it inline, as a `mod` file, or with `include!`. The names, values, and signatures of its items are public API.

- Add `ChaCha20Rng` behind the new `chacha20-rng` leaf feature, which `full` includes: a seeded, deterministic ChaCha20 random generator with fast key erasure. It reads no operating-system entropy and works without `alloc`. `fill_bytes`, `next_u32`, and `next_u64` read one byte stream, so the output does not depend on request boundaries. The first 480 output bytes are the RFC 8439 keystream for the seed. Reads clear the bytes that they return, and each refill replaces the key. `from_seed` takes a 32-byte seed, `try_generate_with` takes the seed from a caller's fill function, and `try_generate` seeds the generator from the operating system with `getrandom`. `ChaCha20Rng::child` derives a generator from this generator's seed, an 8-byte label, and a 64-bit index with one RFC 8439 block under a branch key. A child does not depend on the parent's draws, so one recorded root seed and each owner's path replay every stream. A party that learns a generator's state learns the seed of every child. `ChaCha20Rng::origin` reports the process that seeded the root, and a child keeps its parent's origin, so an owner can refuse a generator that a process fork copied. The generator is not `Clone`, redacts `Debug`, and clears its key, branch key, and unread output on drop.

- Add composite ML-DSA signatures from draft-ietf-lamps-pq-composite-sigs-19 (RFC-to-be 10073): `MlDsa65Ed25519` (`id-MLDSA65-Ed25519-SHA512`, feature `mldsa65-ed25519`) and `MlDsa65EcdsaP256` (`id-MLDSA65-ECDSA-P256-SHA512`, feature `mldsa65-ecdsa-p256`). Both build on the existing ML-DSA-65, Ed25519, and ECDSA P-256 implementations; a signature verifies only if both components verify. They provide key generation from caller randomness, deterministic and hedged signing with an application context of up to 255 bytes, external SHA-512 prehash signing and verification, prepared signing keys, and strict raw, SubjectPublicKeyInfo, and PKCS #8 encodings. The `signatures` umbrella feature includes both.
  
  With `alloc`, `generate_keypair_in` (and `try_generate_keypair_in` with `getrandom`) on both types, and `try_from_slice_in` and `from_pkcs8_der_in` on `MlDsa65Ed25519SecretKey` and `MlDsa65EcdsaP256SecretKey`, write the ML-DSA-65 seed and expanded key and the Ed25519 or ECDSA P-256 key directly into memory from a caller-selected `Allocator` and return `Box<_, A>`. Moving the key then moves only a pointer and leaves no by-value copy, and signing through the box reads the key in place. Each returns the same errors as its by-value form, and a rejected key is cleared and freed before the call returns. `prepare` fills a caller-owned `MlDsa65Ed25519PreparedSecretKeyStorage` or `MlDsa65EcdsaP256PreparedSecretKeyStorage` with the prepared ML-DSA-65 key and a copy of the traditional key, and `prepare_in` builds that storage in such memory. The prepared key holds only its storage, so moving it moves no secret.

- Add allocation-free gather encryption for AES-128-GCM, AES-256-GCM, and ChaCha20-Poly1305 through
  `AeadGather`. Ordered plaintext slices share one counter sequence and authentication tag. The expert
  nonce API supports initialized output or spare capacity without staging plaintext. AES-GCM nonce
  counters and fresh-random-nonce encryption also support gathered plaintext.

- Add HPKE Base mode from RFC 9180 behind the new `hpke` leaf feature, part of `key-exchange`. `hpke` enables only `hkdf`; each suite also needs its KEM and AEAD features. `HpkeX25519HkdfSha256Aes128Gcm` is DHKEM(X25519, HKDF-SHA256) with HKDF-SHA256 and AES-128-GCM (`hpke`, `x25519`, `aes-gcm`), the suite that client ECH uses. `HpkeXWingHkdfSha256ChaCha20Poly1305` is X-Wing (`0x647A`) with HKDF-SHA256 and ChaCha20Poly1305 (`hpke`, `x-wing`, `chacha20poly1305`); its KEM identifier and `DeriveKeyPair` follow draft-ietf-hpke-pq-05. `HpkeSender::setup` and `HpkeReceiver::setup` return typed contexts that seal or open messages in order and export secrets; `HpkeSuite::seal` and `HpkeSuite::open` handle one message. A context stops at its last sequence number with `HpkeError::MessageLimitReached`, and a failed open leaves it unchanged. A sender seals only in the process that set it up: in a fork child, each seal returns `HpkeError::MessageLimitReached` and the sequence number does not change, because a copy would reuse nonces. The contexts and `HpkeX25519PrivateKey` are not `Clone`, clear their secrets on drop, and redact `Debug`. With `alloc`, `setup_in` and `derive_keypair_in` build the context or the key directly in a box from a caller-selected `Allocator`. HPKE needs neither allocation nor operating-system entropy. RFC 9180 erratum 7121 is not applied: an X25519 private key is the unclamped `DeriveKeyPair` output, as draft-ietf-hpke-hpke-06 and the published vectors specify, and no byte on the wire changes.

- Add `HmacSha256::finalize_into` and `HmacSha384::finalize_into`. Each writes the current tag into a caller-owned
  array without consuming or resetting the state, so secret-derived output, such as key material, never becomes a
  copyable tag value. The caller owns the array and its cleanup.
  
  Initialize keyed outer hash states in place during SHA-2 HMAC finalization.

- Add the QUIC-LB connection-ID cipher of draft-ietf-quic-load-balancers-22 as `aead::expert::quic_lb`, behind `aes-gcm`. `QuicLbKey` holds the 16-octet configuration key, and `QuicLbCipher::new` takes it with a server-ID length of at least 1 octet and a nonce length of at least 4, with a total of at most 19, and returns `None` for other lengths. `encrypt` encrypts the server ID and nonce at the start of a 19-octet buffer in place: one AES-128 block for a 16-octet total, and the draft's four-pass Feistel network for every other total. `decrypt_server_id` leaves the server ID at the start of the buffer and zeroes every later octet. Decryption takes three AES passes when the server ID is no longer than the nonce, and four otherwise. The octets after the plaintext keep their values through encryption, and neither result depends on them. Neither operation allocates or fails. On x86-64 and AArch64, all Feistel passes run in one AES-NI or AES-CE scope with the round keys in registers. Single-pass decryption uses a new AES-128 inverse cipher on every backend: AES-NI, AES-CE, CPACF KM, POWER8, RISC-V Zvkned and Zknd, the portable cipher, and a bitsliced inverse on RV64 and IBM Z without AES hardware. The key and the cipher clear on drop, are not `Clone`, and redact `Debug`. The capability does not expose general AES block encryption or decryption. `ct.toml` gives both forms a `ct-intended` constant-time claim, `aead.quic_lb`, with DudeCT cases for single-pass and four-pass encryption and decryption.

- Add the opt-in `RsaSigningWorkspace` for repeated RSA signing with one key. It holds the private-operation scratch and a blinding pair that it reuses for up to 32 signatures, squaring the pair before each reuse, as AWS-LC does, instead of drawing, inverting, and exponentiating a new factor for every signature. Factors within an epoch are therefore correlated. `RsaPrivateKey::signing_workspace` creates it. `RsaPrivateKey::sign_signature_with_random_fill_and_workspace` takes two caller entropy sources: one for the PSS salt and one for each blinding refresh, so a shared workspace and each signature can draw from different owners. `sign_signature_with_workspace` uses `getrandom` for both and does not allocate. A workspace belongs to the key that created it: another key gets `RsaPrivateOpError::InvalidScratch` before any entropy request. Any signing error or a process fork (`platform::ProcessOrigin`) draws a new factor. The workspace is not `Clone`, shows only its width and use count in `Debug`, and zeroizes its pair on error and drop.

- Add SipHash-1-3 and SipHash-2-4 keyed hashing behind the `siphash` feature, part of `macs`. SipHashKey holds the 128-bit key and clears it on drop. SipHash13 and SipHash24 hash one byte string or act as a core::hash::Hasher. SipRandomState is a BuildHasher for HashMap and HashSet that keys SipHash-1-3 from caller entropy (try_new_with) or the operating system (try_new), so tables keyed by attacker-chosen values, such as QUIC connection IDs, resist collision flooding.

- Add in-place SLH-DSA secret-key constructors behind `alloc`, for every pure and HashSLH-DSA profile: `generate_keypair_in`, `try_from_slice_in`, and `from_pkcs8_der_in`. Each builds the key in a box from the caller's allocator, so moving the key moves only a pointer and leaves no copy of SK.seed or SK.prf. The checks and errors match `generate_keypair`, `try_from_slice`, and `from_pkcs8_der`.

- Add the optional rand_core feature: ChaCha20Rng implements rand_core 0.10's TryRng, TryCryptoRng, and SeedableRng, so rand and other rand_core consumers use it directly. The trait methods return the inherent stream, from_rng and fork write the seed straight into the new generator, and seed_from_u64 panics because a 64-bit value is not a 256-bit seed. The feature enables chacha20-rng and adds only the rand_core dependency.

- Add the X-Wing hybrid KEM of ML-KEM-768 and X25519 from draft-connolly-cfrg-xwing-kem-11, behind the new `x-wing` leaf feature, part of `key-exchange`. draft-irtf-cfrg-concrete-hybrid-kems-04 names the same construction MLKEM768-X25519, and its HPKE KEM identifier is `0x647A`. `XWing` implements `Kem`. `XWingEncapsulationKey`, `XWingDecapsulationKey` (the 32-byte seed), `XWingCiphertext`, and `XWingSharedSecret` use the draft's raw encodings, which are also the HPKE serializations. Every `XWingEncapsulationKey` passed the FIPS 203 modulus check of its ML-KEM-768 part: `try_from_slice`, serde, and key derivation run it, and the key has no unchecked constructor. `XWingEncapsulationKey::prepare` prepares the key for repeated encapsulation, `XWingPreparedEncapsulationKey::try_from_slice` checks and prepares raw bytes in one pass, and `XWingDecapsulationKey::prepare` (or `prepare_in` with `alloc`) expands the key one time for repeated decapsulation. The expanded keys have no encoding, because the draft forbids their transfer. The one difference from the -11 text: encapsulation and decapsulation reject an all-zero X25519 shared secret with `XWingError::InvalidEncapsulationKey` or `XWingError::InvalidCiphertext`, as X-Wing pull request 39 and RFC 9180 specify. X25519 clamps its scalar, so that result depends only on the public key or ciphertext. X-Wing needs neither allocation nor operating-system entropy, and builds on rscrypto's ML-KEM-768, X25519, SHAKE256, and SHA3-256.

- Add XXH32 and XXH64, the original xxHash algorithms that LZ4 and Zstandard frames use for checksums, behind the new `xxh32` and `xxh64` leaf features, part of `fast-hashes`. `Xxh32` and `Xxh64` implement `FastHash` with 32-bit and 64-bit seeds and outputs. `Xxh32Hasher` and `Xxh64Hasher` hash incrementally in a fixed-size state without `alloc` or `std`, and `reset` keeps their seed. Both are portable Rust and non-cryptographic: a frame checksum detects accidental corruption, but gives no authentication and no flood resistance. XXH3 is unchanged.

- Breaking: RsaPublicKeyPolicy's constructors now name the moduli they accept, because the policy also gates private-key import and key generation, not only verification. legacy_verification() and LEGACY_VERIFICATION become modulus_2048_to_8192() and MODULUS_2048_TO_8192; modern_verification() and MODERN_VERIFICATION become modulus_3072_to_8192() and MODULUS_3072_TO_8192. The accepted moduli, the exponent rule, and Default (3,072 to 8,192 bits) are unchanged; rename the calls.

- Add `platform::ProcessOrigin`, which records the process that created a value. In a copy that a process fork made, `ProcessOrigin::is_current` returns false, and the check is async-signal-safe. On Linux and Android (x86-64, AArch64, 64-bit POWER, 64-bit RISC-V, IBM Z), the check is one function call with one atomic load from a page that the kernel gives as zeros to a fork child. On Apple targets, a fork handler clears the same kind of word in each fork child. The word holds a generation above those of all ancestors, so a descendant never matches an ancestor's origin, even with a recycled process ID. If the kernel refuses the page or Apple refuses the handler, and on other Unix targets, the check compares process IDs. Targets that cannot fork always report the current process. Without `std`, no fork is detected. `ProcessOrigin::try_current` returns `ProcessOriginUnavailable` where the check would compare process IDs or detect no fork, for state that no descendant may continue.
  
  Security behavior change: `aead::NonceCounter` issues nonces only in the process that created it. In a fork child, `next_nonce` and each `encrypt` method return `NonceCounterExhausted` and consume no nonce, because a copied counter would repeat AES-GCM nonces under one key. Create a new key and counter in the child.
  
  Breaking: `NonceCounter::new` for AES-128-GCM and AES-256-GCM is no longer a `const fn`, because it records the creating process. Migration: a `static` that holds a counter, for example `static COUNTER: Mutex<NonceCounter<Aes256Gcm>> = Mutex::new(NonceCounter::new(prefix))`, becomes `static COUNTER: LazyLock<Mutex<NonceCounter<Aes256Gcm>>> = LazyLock::new(|| Mutex::new(NonceCounter::new(prefix)))`, or the counter is built at run time.

- ECDSA public keys no longer build a verification table. `EcdsaP256PublicKey` and `EcdsaP384PublicKey` hold only the point, are `Copy`, and verify through the single-use path; `prepare()` returns the new `EcdsaP256PreparedPublicKey` or `EcdsaP384PreparedPublicKey`, which keeps the table for a key that verifies many signatures. `verify_sec1`, `verify_sec1_sha384`, and `verify_sec1_sha256` are removed: `from_sec1_bytes` followed by `verify` now does the same work. Deriving a public key from a secret key therefore builds no table either; on an Apple M1 Pro, P-256 derivation takes 7.9 µs instead of 91.6 µs, and P-384 derivation 53.3 µs instead of 238.0 µs.

- License rscrypto under Apache-2.0. Earlier releases offered MIT OR Apache-2.0; from this release the crate and its owned sources carry only the Apache License 2.0. Three ChaCha20-Poly1305 assembly files adapted from AWS-LC and BoringSSL keep their upstream ISC license, so the package license is `Apache-2.0 AND ISC`. The package ships LICENSE and LICENSE-ISC in place of LICENSE-APACHE and LICENSE-MIT. Other code adapted from upstream projects keeps its upstream notices. The package no longer includes `CONTRIBUTING.md`.

- ML-KEM keys are valid by construction. `MlKem*EncapsulationKey` and `MlKem*DecapsulationKey` no longer have `from_bytes`, `validate`, or `FromStr`. Build them with `try_from_slice`, DER import, serde, or key generation; each runs the FIPS 203 input check once (sections 7.2 and 7.3). Deserialization of these keys now rejects an invalid key; before, it accepted any value of the right length. `MlKem*Ciphertext::validate` is removed, because the type check is the length. Encapsulation and decapsulation no longer repeat the key check, so each decapsulation skips one SHA3-256 of the embedded encapsulation key. Preparation cannot fail: `prepare`, `prepare_in`, `MlKem*::prepare_encapsulation_key`, `MlKem*::prepare_decapsulation_key`, and the conversions to prepared keys (now `From`, before `TryFrom`) return the prepared key. Prepared ML-KEM decapsulation and `MlKem*::decapsulate_prepared` return the shared secret.

- Rebuild the CRC engine. Every CRC runs one carryless-multiply folding engine per architecture, which takes the width (8 to 64 bits), the polynomial, and the bit order. Compile-time code derives every table and constant from the polynomial. CRC-24/OpenPGP folds MSB-first natively and no longer reverses the bits of each byte. CRC-32 and CRC-32C fuse the AArch64 CRC instructions, and CRC-32C fuses the x86-64 SSE4.2 instruction, with folding in rounds. Each CRC selects one kernel per process, and the kernel handles every input length. combine multiplies by precomputed powers of x instead of exponentiating a GF(2) matrix. Breaking: checksum::config::CrcForce and CrcConfig replace Crc16Force, Crc24Force, Crc32Force, Crc64Force, and their Config types. The Sve2Pmull force is removed, because no SVE2 kernel existed. The RSCRYPTO_*_FORCE variables keep their names and values, and clmul names the base carryless-multiply tier of the architecture. Kernel names that kernel_name_for_len and checksum::diag report change. CRC outputs are unchanged.

- Replace the `RSCRYPTO_FORCE_AVX512` environment variable with
  `platform::expert::allow_hybrid_avx512`. On Intel hybrid CPUs (Alder Lake through Arrow Lake),
  detection removes AVX-512 and AVX10 even when CPUID reports them, because the E-cores lack them. A
  process whose every core implements AVX-512, for example with the E-cores disabled in firmware, now
  keeps them by calling the `unsafe` `allow_hybrid_avx512()` before the first `platform::caps()` call.
  Setting `RSCRYPTO_FORCE_AVX512` no longer has any effect, so such systems keep AVX-512 masked until
  they make that call. x86-64 capability detection no longer reads the environment or allocates.

- Accept valid Ed25519 signatures under public keys with a small-order component. Verification
  computed [S]B + [L - k]A, which differs from [S]B - [k]A when A has a small-order component, so it
  rejected every such signature. It now checks [S]B = R + [k]A on the whole group on every backend.
  It still rejects small-order and non-canonical A and R, S of at least L, and signatures that only
  the cofactored check accepts.

- Aead::ciphertext_len rejects a length above isize::MAX, because no byte buffer can hold it. Thus on 32-bit targets, encrypt_to_vec, seal_random_to_vec, and HpkeSender::seal_to_vec return a length error before they allocate. They no longer panic.

- Keep AArch64 AES-GCM authentication state in its clearing owner and borrow GHASH tables across
  AAD and batch helpers. Avoid the reviewed saved-register and short-batch accumulator copies,
  and construct padded GHASH tails without memory-helper calls while H and state are live.

- Clear AES-GCM's materialized CTR keystream buffers on return and unwind in the portable,
  batched, and native tail paths. Run generic CTR work in a borrowed-only worker, then clear
  3 KiB of its dead stack in one pass to remove compiler-created copies. Generated-code coverage
  stays target and compiler bound; live registers retain their separate qualification limits.

- Clear the native SIMD scratch used to copy ML-DSA prepared-key seed fields on macOS and Linux AArch64 and x86-64.

- Clear native AES-GCM authentication state at its Rust ABI boundary and erase the Linux x86-64
  GHASH power workspaces before releasing their stack frames. Native saved-register slots are
  cleared after restoring the caller's registers. This does not claim erasure of every register
  or compiler-created copy.

- Clear AArch64 RSA Montgomery reduction's local parameter array after use, including copied
  private CRT inverse words and intermediate multipliers. Apply the typed volatile wipe to
  both Linux and non-Linux schedules.

- Clear the padded Keccak state that fixed-output finalization copied before permuting and left on the stack. That copy could retain absorbed secret input, such as SLH-DSA's SK.seed in SHAKE PRF calls or HMAC-SHA3 key material. Finalization now pads, permutes, and clears one local state in place; outputs are unchanged.

- Add the SLH-DSA guide, `docs/slhdsa.md`, and the `slhdsa_update_verify` example. The guide names SLH-DSA-SHA2-128s as the profile for trust roots and update keys, and SLH-DSA-SHA2-192s for security category 3, and lists the sizes, the API flow, the evidence, and the open limits of each set. The example pins a root key as its RFC 9909 SubjectPublicKeyInfo, signs an update manifest under a context, and verifies it from the pinned DER, as a device does. SLH-DSA-SHA2-128s key generation, signing, and verification now have stack bounds on the five Linux CI targets. Native residue runs on macOS AArch64 and on Linux x86-64 and AArch64 find no derived secret after each call. `ct.toml` adds DudeCT cases for SHA2-128s key generation and deterministic signing. SLH-DSA keeps its best-effort entry and has no timing claim. Keys, signatures, and the API are unchanged.

- Document that a RapidHash seed is not a key. `RapidHash64::hash_with_seed`, `RapidStreamHasher::with_seed`, and
  `RapidSeededState` keep RapidHash's public secrets under every seed, so families of keys share one hash under every
  seed, even a secret one. Use `RapidRandomState` for keys an attacker can choose. `FastHash::hash_with_seed` now
  states that a secret seed does not prevent chosen-input collisions unless an implementation documents otherwise.
  Hashes are unchanged.

- ECDSA verification adds the generator term into the key chain, so it needs no doublings of its own: on an Apple M1 Pro, P-256 verification with a prepared key runs 11% faster and P-384 14% faster. On x86-64 CPUs with BMI2 and ADX, P-256 verification multiplies and squares with owned MULX assembly. On x86-64 Linux and Windows, ECDSA P-384 signing and key derivation run the owned P-384 ECDH fixed-base kernel instead of the generic comb.

- encrypt_to_vec, seal_random_to_vec, decrypt_to_vec, try_sign_to_vec, HpkeSender::seal_to_vec, and HpkeReceiver::open_to_vec clear their output vector on error and on unwind. Before, a panic in an external AEAD or signer implementation freed the vector with its plaintext or partial output.

- On riscv64 CPUs with the Zkne scalar AES extension but without Zvkned, AES-GCM, AES-GCM-SIV, AES-SIV-CMAC, and AEGIS-256 now give correct results. The Zkne backend packed each 64-bit half of the AES state and of each round key big-endian, but `aes64es` and `aes64esm` read state byte i from bits 8i+7..8i, as the ratified scalar cryptography specification defines. Earlier releases gave wrong ciphertexts and tags on such CPUs. CPUs with Zvkned and other targets are unchanged.

- Reduce Linux AArch64 RSA private-operation overhead with paired Montgomery strip loads and fixed
  five-bit exponent windows that reuse existing scratch capacity. Give 16-limb CRT reduction a
  register window, normalize within the kernel, and omit the cancelled lowest product. Expose
  the 16-limb portable kernels and existing five-bit window schedule on POWER, IBM Z and RISC-V.
  Keep the original scalar kernels and the four-bit fallback when the existing scratch does not
  hold the wider table.

- Speed up ML-DSA polynomial arithmetic and public matrix expansion on Linux x86-64 with AVX-512,
  and ML-DSA-65 public matrix expansion on Linux AArch64 with SHA3.

- Compute POWER RSA multiply-accumulate carries directly with integer carry instructions. Keep the
  portable-only Rust path and the same fixed private-arithmetic schedule.

- Keep secret SHA-384 and SHA-512 finalization work in clearing storage.

- Keep the work of every Arm data-independent timing (`PSTATE.DIT`) scope between the DIT writes with compiler barriers, and detect `FEAT_DIT` without `std` on Linux, Android, and Apple targets. On AArch64, a scope that returns a secret by value, such as HPKE `setup`, keeps one more uncleared stack copy of it; the `*_in` forms do not.

- Make CPU capability detection lock-free and owned. std builds no longer initialize detection
  through a std `OnceLock`: every build caches it the same way, each first caller detects on its own
  stack, and one compare-and-swap publishes the result. A panicking probe now leaves the cache
  uninitialized instead of blocking other threads forever in `no_std` builds. Linux AArch64, POWER,
  and IBM Z read their hardware capabilities with `getauxval` instead of opening `/proc/self/auxv`,
  and Apple AArch64 reads its `sysctl` keys directly instead of the standard library's detector.
  First-call detection on those targets performs no file I/O or heap allocation. The AArch64
  data-independent-timing guard caches its own FEAT_DIT probe, which capability overrides and
  `portable-only` builds do not disable.
  Cached dispatch choices, including the CRC configurations, use the same lock-free cache. AES-GCM,
  AES-GCM-SIV, ChaCha20-Poly1305, XChaCha20-Poly1305, and `ChaCha20Rng` select their GHASH and
  POLYVAL multiply, Poly1305 block, and ChaCha20 keystream kernels from the cached capabilities at
  each call, then call the kernel directly instead of through a cached function pointer.

- On POWER, IBM Z, RV64, and RV32, a build that selects no feature with a nightly backend now compiles on stable Rust 1.100 without portable-only. For example, websocket-sha1 alone builds on stable RV64 and IBM Z. docs/platforms.md lists the features that need nightly Rust on each target.

- On RISC-V, ECDSA no longer branches on secrets in two places. LLVM compiled the masked final subtraction of each P-384 field multiply and square to a conditional branch on the reduction borrow, and native DudeCT found the timing difference in P-384 public-key derivation. LLVM also compiled the final sign selection of the P-256 and P-384 safegcd order inversion, which computes the signing nonce inverse, to a branch on the sign of a secret-derived value.

- On riscv64 CPUs with Zbc or Zbkc but without Zvbc, AES-GCM, AES-GCM-SIV, GHASH, and POLYVAL now give correct results. The scalar carry-less multiply let the compiler place its low product in an input register that the high product still read. The Zvbc CRC folds had the same operand constraint, which this build did not miscompile; it is fixed too.

- Replace the adapted AWS-LC x86-64 RSA Montgomery assembly with owned MULX/ADCX/ADOX kernels in
  Rust inline assembly. They serve every x86-64 OS with BMI2 and ADX and every modulus width that
  is a multiple of 512 bits. On Granite Rapids, RSA public-key operations run about 3% faster than
  with the replaced assembly. Windows public-key operations, and private operations without
  AVX-512 IFMA, now use these kernels instead of portable code.

- `RapidRandomState` derives its secret schedule once, when the state is created, instead of on every byte-slice
  hash, so a hash no longer pays six serial derivation steps before it reads its input. The state grows from 16 to
  64 bytes. Hashes are unchanged.

- Reduce AArch64 AES-GCM setup work and HMAC-SHA256/SHA384 finalization copies, and use a stack-free SHA-512 hardware kernel on little-endian AArch64.

- Reduce stores in aligned 64-byte secret wipes on GNU/Linux AArch64.

- With the `diag` feature, `hashes::introspect::kernel_for` reports the Keccak kernel that SHA-3, SHAKE, and cSHAKE run: the AVX-512 or BMI rounds on x86-64, the SHA3 instructions on Apple AArch64, the lazy-rotation rounds on other AArch64, and KIMD on IBM Z. Before, it read a separate table and reported `portable` on every CPU.

- RSA key generation derives lcm(p - 1, q - 1) and the private exponent with fixed-work arithmetic: a binary GCD and long division with fixed iteration counts, and a masked scan that inverts the public exponent. The previous Euclid and inverse search ran in time that depended on the secret primes.

- Secret-key FromStr decodes hexadecimal without a branch or table index on the secret characters. Only a string that is not valid hex takes a branch, to report its first invalid character.

- Speed up AES-128-GCM, AES-256-GCM, and ChaCha20-Poly1305 for short messages, message tails, and
  TLS-record-shaped gathers on x86-64. With VAES and AVX-512, one finishing pass encrypts the final
  blocks together with the tag block and folds GHASH with one reduction, so short records, the end
  of long records, and the short second record of a 16 KiB TLS write no longer take single-block
  paths. With AVX-512, ChaCha20-Poly1305 runs owned kernels at every length, and
  the ChaCha20 keystream's final blocks no longer fall back to four-way or portable code. Short
  opens check the tag before writing plaintext. The new x86-64 workers scrub the stack they spill to.

- Speed up AEGIS-256 on RISC-V CPUs without AES extensions and on POWER. On RISC-V, each state update now
  bitslices its round inputs straight from the state instead of copying blocks through intermediate
  arrays: sealing and opening take 54–62% less time at every message size. On POWER, the AES round is
  scheduled with the surrounding state updates, which takes 1–4% less time.

- Speed up AES-128-GCM and AES-256-GCM key setup on x86-64. With AVX-512 and VPCLMULQDQ, the GHASH
  key powers are computed four at a time; other x86-64 CPUs with PCLMULQDQ use a balanced recurrence
  with a shorter dependency chain than the previous eight chains. Each context keeps one
  64-byte-aligned power table, 128 powers on Linux and Windows and 16 on other x86-64 targets, instead of six
  separate tables, and clears it on drop. On Granite Rapids, constructing a key and encrypting 64
  bytes takes about 54% less time, and resumed TLS 1.2 AES-GCM handshakes take 9 to 12% less.

- Speed up AES-GCM and AES-GCM-SIV on RISC-V CPUs without AES and carryless-multiply extensions, and on
  POWER. On RISC-V, GHASH and long POLYVAL transcripts share one reduction per four blocks, and short CTR
  tails share one AES call. On a T-Head C910, AES-GCM at 4 KiB and 1 MiB and AES-GCM-SIV at 16 KiB now run
  1.03–1.09x as fast as RustCrypto; AES-GCM messages of up to 256 B still take about 1 µs longer. On POWER10,
  opening AES-GCM-SIV messages of 256 B and more takes 33–61% less time, and AES-GCM messages of one to three
  blocks take 16–40% less.

- Speed up BLAKE2b and BLAKE2s on x86-64 and AArch64. On AMD Zen 5, runtime dispatch now selects the
  scalar kernel, which is about twice as fast as the vector kernels there, including builds that
  enable AVX2 or AVX-512 at compile time. On Intel CPUs with AVX-512VL, BLAKE2b is 16–20% faster and
  BLAKE2s 12–20% faster: the rounds are unrolled, message vectors come from vector loads instead of
  gathers, and the diagonal step no longer adds a permute to the dependency chain. On non-Apple
  AArch64, the scalar rounds are 7–9% faster: each XOR-and-rotate step puts one shifted-register
  `EOR` on the dependency chain instead of two instructions.

- Speed up Blake3::update_reader and Blake3Subtree::update_reader, which no longer allocate, zero, and clear a 1 MiB buffer on every call. Reads start at 1 KiB and grow as the reader fills them, storage is zeroed only as reads need it, and inputs up to 64 KiB use stack storage without allocating. Serial hashing uses 16 KiB buffers at first and grows to 1 MiB reads for long inputs and files; hashers that may use threads still receive whole 1 MiB buffers. Every byte passed to the reader is still cleared before release, including bytes written by a reader that then fails. Outputs, returned counts, and error behavior are unchanged.

- Speed up SHA-3, SHAKE, cSHAKE, KMAC, and HMAC-SHA-3 by 16–24% on non-Apple AArch64, measured on
  Graviton4. The scalar Keccak permutation applies every ρ rotation through the rotated operand of an
  `EOR` or `BIC` instead of rotating lanes separately, and its 24 rounds are unrolled. ML-KEM and ML-DSA
  run 2–6% faster there. Apple targets keep their existing Keccak paths.

- Speed up SHA-3, SHAKE, cSHAKE, KMAC, and HMAC-SHA-3 on Apple Silicon. The single-state Keccak permutation
  runs as inline assembly with a fixed register allocation, about 10% faster than the previous kernel, whose
  compiled rounds spilled a lane on the critical path. On M1 Pro, one-shot SHA-3 of up to one block takes
  151–157 ns instead of 170–211 ns.

- Speed up SHA-3, SHAKE, cSHAKE, KMAC, and HMAC-SHA-3 on Intel x86-64 CPUs with AVX-512. The single-state
  Keccak permutation runs in AVX-512 registers and absorbs complete blocks without storing the state between
  them. On Granite Rapids, SHA-3 of 1 KiB to 1 MiB runs 11–13% faster, 1.05–1.08x AWS-LC instead of
  0.95–0.98x; on Sapphire Rapids it runs 3–4% faster. Other x86-64 CPUs with BMI1 and BMI2, such as AMD CPUs
  and Intel CPUs without AVX-512, run the portable rounds compiled with `RORX` and `ANDN`. On Granite Rapids,
  that kernel ran KMAC, cSHAKE, and HMAC-SHA-3 7–9% faster and SHAKE about 3% faster than the previous rounds.
  AMD Zen 5 is unchanged, and AMD CPUs do not run the AVX-512 kernel, which is slower there.

- Speed up one-shot KMAC and cSHAKE for short messages on every target: 9–14% for KMAC and 10–15% for cSHAKE
  on Apple M1 Pro, and 9–10% for KMAC and 4–6% for cSHAKE on Intel Granite Rapids. One-shot calls now build a
  single sponge instead of cloning reset states, `bytepad` skips its zero padding instead of absorbing it, and
  partial input lanes are assembled in a register. A KMAC state now holds two Keccak sponges instead of four.
  One-shot calls also finalize that sponge in place instead of copying it into a reader, and absorb the SP 800-185
  length encodings without a separate call each.

- Speed up RSA private operations on AVX-512 IFMA CPUs by exposing the fixed vector count in
  Montgomery carry normalization. Preserve the arithmetic, table access, dispatch and scratch sizes.

- Speed up RSA public-key operations with an imported key. A one-time operation enters the Montgomery domain
  with one long division by the modulus instead of computing R² mod n, and each public-key operation leaves it
  with its final multiplication instead of a separate reduction. Verification with a newly imported key costs
  about a third less on x86-64 and AArch64. RsaPublicKey::public_scratch computes R² mod n once with two such
  divisions, and RsaPublicScratch::new now only allocates. Results and errors are unchanged.

- Speed up RSA private window selection on AVX2-capable x86-64 processors while retaining full table scans and the portable fallback. Keep scalar selection on soft-float targets.

- Speed up standalone `Poly1305`. On 64-bit targets it now keeps a radix-2^64 accumulator and passes all
  full blocks of each update to one kernel call. Short inputs take a scalar kernel. Longer inputs take an
  AVX-512 IFMA kernel on x86-64 with AVX-512F and AVX-512 IFMA, a NEON kernel on AArch64 (beside four scalar
  chains for long inputs), or four independent scalar chains on other 64-bit targets. Tags are unchanged.
  32-bit targets and `portable-only` builds keep the radix-2^26 portable implementation.

- Speed up AES-128-GCM-SIV and AES-256-GCM-SIV on x86-64 CPUs with VAES and VPCLMULQDQ. Sealing and opening
  now run key derivation, the key schedule, POLYVAL, and CTR in one fused path for every message length, and
  derive only the hash powers each length needs. On Intel Granite Rapids and AMD Zen 5, messages from 64 B to
  1 KiB take 36–60% less time and longer messages 7–30% less. Opening below 64 B takes 51–64% less time, and
  AES-256 sealing below 64 B 52–62% less; AES-128 sealing below 64 B, which already had a fused path, stays
  within 9% of its previous time.

- Speed up XXH3-64 and XXH3-128 for inputs of 4 KiB and more on x86-64: about 1.3–1.7x on Intel
  CPUs with AVX-512 and 1.3–2.3x on AMD Zen 5. The AVX-512 and AVX2 kernels keep each stripe's term
  off the accumulator, sum each block's stripes into independent partial sums, and step through
  blocks without per-stripe checked offset arithmetic.

- Use the AVX2 and AVX-512 ML-DSA backends on Windows x86-64, as on Linux x86-64, after the same cached CPU and OS capability detection. On Granite Rapids under Windows, ML-DSA signing runs about 4x and verification about 3x faster than the portable arithmetic it replaces; key generation runs about 1.35x faster.

- Windows x86-64 now runs the same System V VAES-512 assembly as Linux x86-64 for AES-128-GCM and AES-256-GCM sealing and opening, and for AES-GCM-SIV counter mode, on processors with VAES, VPCLMULQDQ, and AVX-512. Windows calls the kernels through `extern "sysv64"`; before, it ran intrinsics only.

- Windows x86-64 now runs the same System V assembly as Linux x86-64 for ECDSA P-256 and P-384 signing and public-key derivation, P-256 ECDH, and X25519. Windows calls these routines through `extern "sysv64"`; before, ECDSA and X25519 there ran portable arithmetic, and P-256 ECDH ran separate Microsoft x64 wrapper copies of the same assembly.

- x86-64 runtime detection now reports a capability only together with every feature that Rust's target feature implies for it, so an incomplete CPUID, such as a hypervisor mask, can no longer select a kernel whose implied instructions the CPU lacks.
## [0.12.0](https://github.com/loadingalias/rscrypto/compare/v0.11.0...v0.12.0) - 2026-10-24
- Move legacy RSAES-PKCS1-v1_5 decryption behind `rscrypto::auth::rsa::expert::RsaPkcs1v15Decrypt`
  and implement implicit rejection from draft-irtf-cfrg-rsa-guidance-10 section 7.
  Import that trait to keep calling the four `decrypt_pkcs1v15*` methods on `RsaPrivateKey`.
  The inherent methods and explicit padding-failure form are removed; the root decryption API is OAEP only.
  
  Invalid padding now returns a deterministic synthetic message derived from the private key and ciphertext,
  instead of an error. Authenticate the recovered message before using it. Public length and representative
  errors remain errors, and `RsaPrivateOpError::DecryptionFailed` now applies only to OAEP.
  TLS 1.2 fixed-length premaster-secret handling is not provided by this trait.

- Add an AVX-512 IFMA Poly1305 path for ChaCha20-Poly1305 and XChaCha20-Poly1305. On x86-64 with AVX-512F and
  AVX-512 IFMA, text of at least 256 bytes that does not take the fused assembly is authenticated eight blocks
  at a time in radix 2^44. Ciphertexts, plaintexts and tags are unchanged.

- Add EcdsaP256PublicKey::verify_sec1 and verify_sec1_sha384, which verify with an uncompressed SEC1 key used once. They reach the same decisions as from_sec1_bytes followed by verify or verify_sha384, without building the verification table that a parsed key keeps for repeated use. P-256 verification on AArch64 also uses assembly field addition and subtraction.

- Add EcdsaP384PublicKey::verify_sec1 and verify_sec1_sha256, which verify with an uncompressed SEC1 key used once. They reach the same decisions as from_sec1_bytes followed by verify or verify_sha256, without building the verification table that a parsed key keeps for repeated use. P-384 verification and public-key import use P-384-specific field and point arithmetic, with Montgomery multiplication, squaring, addition, and subtraction in assembly on AArch64. Verification results and public-key tables are unchanged.

- Add generate_prepared_keypair_in to MlKem512, MlKem768, and MlKem1024. It returns the encapsulation key and a prepared decapsulation key built from the same matrix expansion, equal to generate_keypair_in followed by prepare_in without expanding the matrix or hashing the encapsulation key again. Use it for ephemeral key shares that decapsulate once.

- Expand ML-KEM matrices two SHAKE128 streams at a time when importing encapsulation and decapsulation keys, and four at a time for ML-KEM-768 key generation on Apple silicon. Keys, ciphertexts, and shared secrets are unchanged.

- Fix compiler-introduced secret branches in portable P-256 ECDH: the signed-window table selection on RISC-V, and signed-digit correction and point doubling on IBM Z. Keep the selection masks opaque and add a blocking compiled-code check and, on AArch64, a bounded signed-selector proof. Results are unchanged.

- Remove compiler-introduced secret branches from ML-KEM implicit rejection on RISC-V, ECDSA arithmetic on RISC-V and IBM Z, and Curve25519 field normalization on those targets. Replace the Curve25519 zero test's early exit with a fixed limb reduction. Signing, key agreement, and decapsulation results are unchanged.

- RSA Montgomery arithmetic on AArch64 now uses rscrypto's own assembly instead of kernels adapted from AWS-LC, and AArch64 Windows gains the assembly path. Results are unchanged.

- Restructure AES-GCM key setup. Constructing an AES-128-GCM or AES-256-GCM key computes its GHASH powers once
  and takes every window table from them instead of building each table serially. On x86-64 and on macOS and
  Linux AArch64, the powers above H^8 come from eight independent chains. Ciphertexts and tags are unchanged.

- Speed up AES-128-GCM and AES-256-GCM on POWER8 and later. Whole 128-byte chunks run eight AES blocks together with counters, data, and GHASH input kept in vector registers, then fold the eight ciphertext blocks into GHASH with one reduction. Ciphertexts and tags are unchanged.

- Speed up ECDSA P-256 verification and public-key import. Verification and comb-table construction use P-256-specific field and point arithmetic, with flag-chained Montgomery multiplication and squaring in assembly on AArch64, and verification accumulates its generator and key terms in independent chains. Verification results and public-key tables are unchanged.

- Speed up ECDSA P-384 verification on targets without P-384 field assembly, including RISC-V, POWER, IBM Z and portable builds: the portable Montgomery reduction uses the field prime's special limbs instead of multiplications, and squaring has its own kernel. P-256 and P-384 public-key import now checks the curve equation in the verification field, which removes the fixed-work software multiply from key import on RISC-V and IBM Z. Verification results and accepted keys are unchanged.

- Speed up ECDSA signing and key generation on 64-bit RISC-V. Secret limb products now use the hardware multiplier with both operands' top bits set, as RISC-V ECDH already does, instead of a fixed-work software multiply. 32-bit RISC-V and IBM Z keep the software multiply. Native constant-time evidence qualifies the change; results are unchanged.

- Speed up ML-DSA signing and verification. Verification decodes and bounds the response once and inverts one
  number-theoretic transform per row, encodings pack fixed-width groups, signing hashes its mask polynomials two
  SHAKE256 streams at a time, and matrix expansion pairs SHAKE128 streams, also across rows.
  
  On Linux x86-64, the AVX2 transforms use signed Montgomery arithmetic with lazy reduction and merged stages.
  On macOS and Linux AArch64, NEON runs Barrett-form transforms, the pointwise products, matrix rejection
  sampling, hint application, and a fused row product for prepared signing. Both vector backends run the norm
  checks, HighBits, the low part of Decompose, the hint loop, and the constant-time SampleInBall scans for each
  challenge candidate and its placement. On Intel Granite Rapids, the AVX2 SampleInBall scans alone made
  ML-DSA-65 signing about 20% faster and an ML-DSA-65 TLS 1.3 handshake about 12% faster.
  Signatures and verification results are unchanged.

- Reduce the multiplications in ECDSA P-256 field arithmetic. The Montgomery reduction uses the field prime's
  special limbs, which turns eight of its multiplications into shifts and additions, and squaring has its own
  kernel, so a point doubling computes 98 64-bit limb products instead of 192. Signatures are unchanged.

- Speed up RSA Montgomery setup and private operations. `R² mod n` now takes about one modular doubling per
  limb and six Montgomery squarings instead of about 64 doublings per limb, and new scratch copies a key's
  precomputed value. Verifying with a newly imported RSA-2048 key drops from 123 µs to 20 µs on Intel Granite
  Rapids, and creating private-key scratch no longer repeats the computation. Private operations reduce their
  CRT inputs with one Montgomery reduction instead of a bit-serial reduction, so RSA-3072 and RSA-4096 signing
  is about 20% faster. On Linux x86-64 with BMI2 and ADX, private exponentiation squares with the dedicated
  square kernel, a further 15–22% for signing on Granite Rapids before the AVX-512 IFMA path below.
  The per-operation blinding-factor inverse runs batches of 62 Bernstein–Yang divsteps on every target except
  RISC-V and IBM Z, a further 5–10% for signing. On x86-64 with AVX-512 IFMA, 2048-, 3072- and 4096-bit
  private operations run both CRT exponentiations together in radix 2^52. On Intel Granite Rapids, RSA-4096,
  RSA-3072 and RSA-2048 signing take 66%, 61% and 49% less time. Results are unchanged.
  
  Blinded private operations invert the blinding factor multiplied by a fresh random mask, then multiply the
  result by the mask, so the inverse never reads the factor itself on any target. Native timing tests on
  Graviton4 and Apple Silicon separated a fixed factor from random ones in the unmasked 62-bit inverse.
  Each blinding attempt with a valid candidate also requests a modulus-width mask, redrawn while it is zero or
  not below the modulus, so the `sign_*_with_random_fill*` methods call their entropy callback at least once
  more per attempt. A failed mask request returns `EntropyUnavailable`.

- Speed up RSA on targets that use the portable Montgomery arithmetic, including POWER, RISC-V, IBM Z, WebAssembly, and x86-64 outside Linux. Squaring has its own kernel with half the cross products, multiplication folds the per-row shift into its reduction pass, and limb products no longer carry overflow checks. Results are unchanged.

- Speed up RSA private operations on AArch64. The constant-time fixed-window table selection merges each entry under vector-compare masks in NEON assembly instead of scalar volatile reads; it still reads every entry in a fixed order, and its results are unchanged.

- Speed up RSA private operations on Apple AArch64. Keys whose two CRT primes share a width of 1024, 1536, or 2048 bits run both CRT exponentiations together, one in each lane of the vector unit. Loop counts, branches and addresses depend only on the public prime width, the exponents select table entries through lane masks, and the results are identical. Other AArch64 targets keep the scalar Montgomery kernels.

- Speed up RSA private-key operations on 64-bit RISC-V and IBM Z. The 31-bit blinding-factor inverse multiplies words with the hardware multiplier, as the RSA exponentiation already does, instead of a 64-step software multiply; on RISC-V it sets both operands' top bits. 32-bit RISC-V keeps the software multiply. Native constant-time evidence qualifies each target; results are unchanged.

- Stop HKDF-Extract from leaving secret copies on the stack. `HkdfSha512::extract` left a copy of its pseudorandom key (PRK), and extract for every hash left copies of the HMAC prefix states, which are as sensitive as the PRK. Extract now writes the HMAC tag into a PRK copy that it clears, and the prefix setup, which `from_prk` shares, gives the compression function only scratch that it clears. Residue tests on RV32 and Cortex-M3 under QEMU find no PRK or prefix-state bytes after extract. Outputs are unchanged.
## [0.11.0](https://github.com/loadingalias/rscrypto/compare/v0.10.0...v0.11.0) - 2026-10-14
- Add `Argon2idPassword::verify_password_with_memory`, `Argon2idPassword::verify_password_with_context_and_memory`, and `ScryptPassword::verify_password_with_memory`. They verify PHC records in a reusable block slice that the caller owns, from any allocator, with the same record limits, opaque failures, and workspace cleanup.

- Add pseudorandom-key import and multi-part `info` expansion to `HkdfSha256` and `HkdfSha384`. `from_prk` builds the expansion state from an existing hash-length PRK, such as a TLS 1.3 secret, without repeating HKDF-Extract. `expand_vectored` expands over `info` given as several slices, such as a TLS 1.3 `HkdfLabel`, without concatenating them, and keeps the `HkdfOutputLengthError` bound of `expand`. `extract` now clears its working copy of the PRK once the state holds it.

- Add RFC 9881 PKCS #8 import and export for ML-DSA private keys. `SecretKey::from_pkcs8_der` and `from_pkcs8_der_in` accept the seed, expanded, and both forms in a version 1 container or a version 2 container with a public key, check that redundant fields agree, and reject attributes as the new `MlDsaKeyError::UnsupportedEncoding`. The new `MlDsa44Seed`, `MlDsa65Seed`, and `MlDsa87Seed` owners keep the recommended seed form: `generate`, `keypair`, `keypair_in`, `from_pkcs8_der`, and `to_pkcs8_der_into`. `SecretKey::to_pkcs8_der_into` writes the expanded form. Exports write into caller-owned fixed-size buffers, and nothing allocates except the `_in` constructors.

- Add RFC 9881 SubjectPublicKeyInfo import and export for ML-DSA public keys: `from_spki_der`, `to_spki_der`, and `SPKI_DER_LENGTH`. Import accepts only the unique DER encoding and reports `MlDsaKeyError::MalformedDer`, `UnsupportedAlgorithm`, or `InvalidPublicKey`. Neither direction allocates.

- Add RFC 9935 key encodings for ML-KEM. `EncapsulationKey::from_spki_der` and `to_spki_der` handle SubjectPublicKeyInfo with the FIPS 203 modulus check. `DecapsulationKey::from_pkcs8_der` and `from_pkcs8_der_in` accept the seed, expanded, and both forms in a version 1 container or a version 2 container with a public key; an expanded key also passes a deterministic pairwise consistency check, which rejects a secret vector that FIPS 203's hash check accepts. Raw `try_from_slice` keeps exactly the FIPS 203 checks. The new `MlKem512Seed`, `MlKem768Seed`, and `MlKem1024Seed` owners keep the recommended `d || z` seed form, and `DecapsulationKey::to_pkcs8_der_into` writes the expanded form. Import failures use the new `MlKemKeyError`; KEM operations keep `MlKemError`. Nothing allocates except the `_in` constructors.

- Add SLH-DSA (FIPS 205) behind the new `slh-dsa` leaf feature, also enabled by `signatures`. All 12 parameter sets ship, each as a pure profile such as `SlhDsaSha2_128s` and an RFC 9909 HashSLH-DSA profile such as `HashSlhDsaSha2_128sWithSha256`, whose keys are distinct types that never sign or verify for the other profile. Signing is hedged with caller randomness or deterministic, takes a context of up to 255 bytes, and writes into a caller-provided buffer; a failed call zero-fills it. Verification takes the signature as a byte slice. Secret-key import regenerates the public root, and keys have RFC 9909 SubjectPublicKeyInfo and PKCS #8 import and export. Nothing allocates. Failures use the new `SlhDsaError` and `SlhDsaKeyError`.

- Add standard key encodings for ECDSA and Ed25519. `EcdsaP256SecretKey` and `EcdsaP384SecretKey` gain `from_pkcs8_der` (RFC 5958 with an RFC 5915 ECPrivateKey), `from_sec1_der`, and `to_pkcs8_der_into`, which writes the OpenSSL form with the public key. Every public key an encoding carries must match the key derived from the scalar. `EcdsaP256PublicKey` and `EcdsaP384PublicKey` gain `to_spki_der`, and `EcdsaP256Signature` and `EcdsaP384Signature` gain `to_der_into` for DER signatures. `Ed25519SecretKey` gains RFC 8410 `from_pkcs8_der` and `to_pkcs8_der_into`, and `Ed25519PublicKey` gains `from_spki_der` and `to_spki_der`, with the new `Ed25519KeyError`. PKCS #8 import accepts a version 1 container, or a version 2 container with a matching public key, and rejects attributes as the new `EcdsaError::UnsupportedEncoding` or `Ed25519KeyError::UnsupportedEncoding`. Exports write into caller-owned fixed-size buffers, and nothing allocates.

- Avoid repeated public-key decoding during Ed25519 verification on Linux
  and macOS AArch64 without enlarging key types.

- Add a bounded Bao combined-stream decoder under `hashes::expert::bao` with
  `std`. Verify each chunk before returning it and reject corrupt or truncated
  encodings against an independently trusted BLAKE3 root.

- Add `Blake3::keyed_digest_batch` and `Blake3DeriveContext::derive_key_batch`. They hash independent inputs into caller-provided outputs, in order, without allocation, through the existing one-shot tree paths.

- Allow `Blake3::digest_const` to hash inputs longer than one chunk using portable compression and a fixed tree stack, without allocation.

- Add allocation-free `Blake3Tree::merge_level` for batched non-root parent merges
  in every BLAKE3 mode. Validate all child pairs before changing output and clear
  the bounded child and parent scratch on return or unwind.

- Speed up BLAKE3 streaming updates that end inside a chunk after complete chunks, at
  chunk counters divisible by 16. One SIMD pass now hashes those chunks and the leading
  blocks of the partial chunk, and their chaining values reduce together; a later update or
  finalization resumes the partial chunk. NEON covers 3, 7, 11 or 15 complete chunks;
  AVX-512 covers 3 or 15. Digest bytes and public APIs are unchanged, and keyed and
  derive-key scratch is cleared.

- Add `Blake3::update_reader` and `Blake3Subtree::update_reader` under `std`:
  buffered BLAKE3 input reading, with bounded readers for caller-scheduled subtrees. Preserve successfully read input on I/O errors and
  clear the owned input buffer before deallocation.
  
  With `parallel`, plain readers on little-endian Linux AArch64 can hash complete
  aligned buffers through the current Rayon pool.

- Clear decoded block words and compression-output scratch after keyed and derive-key
  BLAKE3 root output in the shared fallback. Digest bytes and public APIs are unchanged.

- Speed up BLAKE3 on WebAssembly builds that enable `simd128` at compile time.
  Chunk hashing, parent reduction, and equal-length `digest_batch` runs use four
  SIMD128 lanes. Builds without `simd128`, and `portable-only` builds, keep the
  portable path. Digests and keyed and derive-key cleanup are unchanged.

- Breaking: ML-DSA prepared keys no longer borrow their source key and are generic over their storage. `MlDsa{44,65,87}PreparedSecretKey<S>` and `MlDsa{44,65,87}PreparedPublicKey<S>` replace the borrowed `<'a>` handles: `prepare(&mut storage)` call sites are unchanged and return a prepared key in `&mut` storage (`&` for public keys), while the new `SecretKey::prepare_in` and `PublicKey::prepare_in` allocate the storage from a caller-selected `Allocator`, prepare it in place, and return a prepared key that owns the box and can be kept and shared across threads after the source key is dropped. Secret storage now also holds the key's rho, K, and tr (28,800, 48,256, or 81,024 bytes) and clears K with the transformed secrets. A borrowed prepared public key stays `Copy`; its `Debug` output no longer prints the public key. Code that names `MlDsa65PreparedSecretKey<'a>` or `MlDsa65PreparedPublicKey<'a>` must name `MlDsa65PreparedSecretKey<&'a mut MlDsa65PreparedSecretKeyStorage>` or `MlDsa65PreparedPublicKey<&'a MlDsa65PreparedPublicKeyStorage>`; ML-DSA-44 and ML-DSA-87 follow the same pattern.

- Breaking: ML-DSA public- and secret-key imports (`try_from_slice`, `try_from_slice_in`) return the new `MlDsaKeyError`, which separates import failures, including matrix-expansion `RejectionLimit`, from generation, preparation, and signing failures. `MlDsaError::InvalidPublicKey` is removed; `MlDsaError::InvalidSecretKey` now reports only an invalid stored key found during signing or preparation.

- Remove 32-bit x86 support, including i586/i686 detection and `platform::Arch::X86`. The later `Arch` variants' implicit numeric discriminants decrease by one. These targets now fail compilation with an explicit diagnostic. Use an x86-64 target for x86 deployments.

- Build `portable-only` on POWER, IBM Z, RV64, and RV32 with the declared MSRV by excluding nightly-only backends. Preserve portable fallbacks and check these target and feature combinations in the compatibility lane.

- Precompute the AVX2 and IFMA fixed-base tables used by the Rust Ed25519 and X25519 backends, trading 160 KiB of read-only data for faster signing and public-key derivation. Keep both table selectors in separate AVX2 functions for binary constant-time verification.

- Reduce field arithmetic in P-384 ECDH mixed addition, accelerating agreement and public-key derivation without new assembly or allocation.

- Report well-formed SubjectPublicKeyInfo keys of other algorithms, such as RSA or Ed25519, as `EcdsaError::UnsupportedAlgorithm` instead of `EcdsaError::MalformedDer`.

- Keep RSA modular restoration masked through optimization to prevent the observed secret-dependent branches in CRT reduction on x86-64 Linux.

- Standalone Poly1305 and ChaCha20-Poly1305 now share one bounded, checked arithmetic core, and each feature still builds alone. Bulk throughput is unchanged on Graviton4; 15-byte standalone Poly1305 authentication is about 9% slower there.

- Speed up ECDSA P-256 and P-384 signature verification by taking the
  generator term from the existing fixed-base signing table, with unchanged
  keys and results.
## [0.10.0](https://github.com/loadingalias/rscrypto/compare/v0.9.0...v0.10.0) - 2026-10-03
- Make short AES-128-GCM-SIV sealing faster on x86-64 CPUs with VAES and VPCLMUL.
  Secret cleanup does not change.

- Use the portable Argon2 compression on AArch64.
  Native measurements showed that it is faster than the NEON backend.

- Add `Argon2Block`, `Argon2Params::memory_blocks`, and these methods on `Argon2d`, `Argon2i`, and `Argon2id`: `derive_with_memory`, `derive_with_context_and_memory`, and `verify_with_memory`.
  They borrow work memory from the caller instead of allocating it.
  Callers can reuse the memory across operations, or take it from any allocator.
  The operation ignores the initial contents, and clears every block it uses before it returns.
  If the memory is too short, the operation returns the new `Argon2Error::MemoryTooSmall`.

- On AArch64 cores with `FEAT_DIT`, set Arm data-independent timing (`PSTATE.DIT`) during X25519, Ed25519, ECDSA,
  P-256 and P-384 ECDH, ML-KEM, ML-DSA, RSA private operations, Argon2, scrypt, and PBKDF2.
  The caller's state is restored after each operation.
  Add `traits::ct::with_data_independent_timing`, which sets DIT for a scope that the caller selects.
  Use it to cover short symmetric operations without a toggle on each call.

- The package now pins the upstream source and SHA-256 of the ChaCha20-Poly1305 and BLAKE3 x86-64 assembly that
  derives from AWS-LC and BLAKE3, as it already did for the RSA and signature assembly.
  The x86-64 ChaCha20-Poly1305 assembly now carries the CloudFlare copyright notice of its upstream source.

- Add `Blake3::digest_batch`, which hashes many independent inputs in one call.
  Runs of inputs with equal length, from 1 to 1,024 bytes, share SIMD lanes
  (SSE4.1, AVX2, AVX-512, and NEON).
  Other inputs, and targets without those kernels, use the one-shot path.
  For every input, the output is equal to `Blake3::digest`.

- Add `Blake3DeriveContext`, a BLAKE3 key-derivation context that is hashed only once, with `Blake3::derive_key_with` and `Blake3::new_derive_key_from`.
  Build it at compile time with `Blake3DeriveContext::new_const` (for contexts of at most 1,024 bytes), or at run time with `Blake3DeriveContext::new`.
  The outputs are equal to `Blake3::derive_key` and `Blake3::new_derive_key`, without hashing the context on each call.

- Add `Blake3::digest_const`, which computes the unkeyed BLAKE3 digest of at most 1,024 bytes in a constant context.
  Callers can use it to build digest tables at compile time.
  It uses the same portable compression code as the runtime portable backend.
  Longer inputs panic, which makes the build fail in a constant context.

- Make keyed BLAKE3 one-shot hashing faster.
  It no longer repeats dispatch, input handling, secret-key handling, or full compression-output work.
  Cleanup does not change.

- Add BLAKE3 subtree hashing in `hashes::expert::blake3_tree`.
  `Blake3Tree` hashes chunk-aligned parts of one input independently into `Blake3ChainingValue`s.
  It then merges them into the same root hash, keyed hash, derived key,
  or XOF output as one-shot hashing.
  Each chaining value records its input range and mode.
  An invalid offset, an oversized subtree,
  or a merge that is not a BLAKE3 parent node returns a `Blake3SubtreeError` instead of an unrelated hash.

- Add `Blake3XofReader::position` and `Blake3XofReader::set_position` for random access into BLAKE3 output.
  A seek moves to any byte offset of the output stream, forward or backward,
  without producing the bytes before it.
  It matches `OutputReader::set_position` of the upstream `blake3` crate in hash, keyed, and derive-key modes.

- Reduce the CRC-32 and CRC-64 selection diagnostics to these fields: polynomial, input length,
  architecture, selection reason, effective force setting, and selected kernel.
  Remove old policy thresholds, stream counts, capability flags,
  and placeholder values that no longer described active dispatch.
  Remove the unused `SelectionReason::BelowSmallThreshold` and `BelowSimdThreshold` variants.
  The numeric discriminants of the remaining selection reasons change.
  Checksum computation and backend selection do not change.

- Remove the migration guide and the broad API tours.
  Keep the current API contracts, feature selection, secret ownership,
  and focused runnable examples in the documentation that owns them.
  Correct the platform coverage and the limits of retained evidence.
  Update the installation examples for v0.10, and remove temporary notes about development versions.
  Rewrite the guides in short, direct technical English, and correct stale evidence statements.
  Document the modulus lengths that `RsaPrivateKey::generate` accepts, and how to generate an RSA-2048 compatibility key.

- Add `EcdsaP256PublicKey::verify_sha384` and `EcdsaP384PublicKey::verify_sha256` for explicit P-256/SHA-384 and P-384/SHA-256 signature verification.
  The existing `verify` methods keep their P-256/SHA-256 and P-384/SHA-384 behavior.

- Keep masked ECDSA point selection on AArch64 and Windows,
  and masked secret selection in portable P-256.
  Use ECDSA table traversal with fixed bounds.
  Keep RISC-V generator-table loads unconditional under LLVM optimization.
  Signature behavior does not change.
  
  Make portable P-256 public derivation and agreement faster with RV64-shaped multiplication,
  sparse field arithmetic, and shared fixed-base tables.
  ECDH and signature behavior do not change.

- Remove secret-dependent branches from Ed25519 scalar arithmetic on RISC-V.
  On RV64GC, checked 128-bit additions on secret-derived carries compiled to branches.
  The bounded arithmetic now uses wrapping operations.
  Signatures and public APIs do not change.

- Expose fallible P-256 and P-384 blinded signing
  and public-key derivation with entropy from the caller.
  Remove `public_key_blinded` and `try_sign_blinded`.
  The supported entry points are `try_public_key_blinded_with` and `try_sign_blinded_with`.
  They report an entropy failure before any private arithmetic.
  
  Add direct-fill constructors for `SecretBytes` and `SecretVec`,
  and ownership transfer from `Vec` and `String` that keeps the existing allocation.

- Keep Ed25519 and X25519 building on x86-64 Linux with every supported compiler
  when the assembly backend owns fixed-base dispatch.
  Keep standalone AEAD features lint-clean on Linux.
  When SIMD128 is disabled, exclude SIMD backends from scalar WebAssembly hash, AEAD,
  and Argon2 dispatch.

- Limit ordinary `diag` builds to capability and backend-selection introspection.
  Remove benchmark, forced-kernel, constant-time, zeroization,
  and component operations from ordinary public module paths, re-exports, and associated methods.
  This covers AEADs, MACs, KDFs, password hashing, signatures, key agreement, RSA, ML-KEM,
  and cryptographic hashes.
  It includes the RSA seeded diagnostic encryption methods, the BLAKE3 diagnostic selectors,
  the SHA-256 benchmark compression helper, and the diagnostic-only `Argon2Error::BackendUnavailable` variant.
  Removing that variant changes the numeric discriminant of `VerificationLimitTooLow` in ordinary `diag` builds with `phc-strings`.
  
  Repository evidence tools keep explicit internal access.
  Internal PBKDF2 verification probes now exercise the primitive,
  instead of being rejected by the application password policy because of their fixed parameters.
  Application cryptographic operations do not change.

- Copy complete SHAKE output lanes directly into the caller's buffer.
  Do not use a temporary lane byte array when extracting a short output tail.

- Make ML-DSA forward and inverse transforms faster with NEON on macOS AArch64.
  The portable fallback and byte-for-byte results do not change.
  Merge the portable forward-transform conversion into the first butterfly to remove repeated
  arithmetic.
  
  Make fixed-work ML-DSA challenge selection parallel, with a minimum reduction.
  Memory access stays independent of secrets, and failure stays bounded.
  
  Make matrix-product accumulation faster with four-lane NEON on macOS AArch64.
  
  Batch public matrix expansion through paired SHAKE on macOS AArch64.
  `portable-only` and other targets keep scalar expansion.
  Private polynomial cleanup does not change.
  The accelerated row path uses one more public polynomial buffer.

- Require evidence for the ML-DSA secret kernels in the constant-time harness.
  Cover all parameter sets with production timing adapters, retained linked-binary roots,
  and a bounded proof root for the portable Montgomery multiplication.
  The existing sample budgets and thresholds do not change.
  Whole signing keeps its variable retries, and stays outside a strict constant-time claim.
  
  Protect x86-64 scalar selections and secret sampler masks from branches that the compiler creates.
  The standard arithmetic and sampling order do not change.
  
  Follow direct tail transfers when building linked-code call closures,
  so that optimized evidence wrappers cannot hide the production kernel from assembly review.

- Add original ML-DSA arithmetic for Linux IBM Z and little-endian POWER8,
  with CPU and OS capability checks.
  Add it also for RISC-V32 and RISC-V64 with compile-time M support.
  The targets share the vector transform schedule.
  The portable fallback, public APIs, encodings, canonical coefficients,
  and secret-owner cleanup do not change.
  
  Keep scalar ML-DSA reduction and selection masks opaque to the compiler on IBM Z and RISC-V,
  including `portable-only` builds, without forcing the masks through memory.
  Protect the secret-candidate minimum of the challenge sampler on these targets too.

- Clear the dead stack below ML-DSA's private SHAKE256 helper after each call.
  This removes Keccak lane spill copies that the compiler creates and
  that named state wipes cannot reach.
  Capability detection now runs before the helper.
  The first call in a process therefore no longer initializes the detection cache below the cleared
  region.
  Outputs and public APIs do not change.

- Make ML-DSA transforms and matrix-product accumulation faster: with AVX2, selected at run time,
  on Linux x86-64, and with compile-time NEON on Linux AArch64.
  The portable fallback, public APIs, encodings, and byte-for-byte results do not change.
  The Linux NEON inverse middle stage stays out of line,
  to prevent the coefficient spills seen in the reviewed build.

- Remove secret-coefficient branches from ML-DSA secret-noise coefficient mapping in IBM Z release
  builds.
  The eta=2 reduction now uses a multiply-shift without comparisons.
  The final modular correction uses the shared register-barrier reduction.
  Outputs, sampling order, and public APIs do not change.

- Add original portable ML-DSA-44, ML-DSA-65, and ML-DSA-87 signatures under the `ml-dsa` feature.
  They support explicit deterministic and hedged signing, contexts, HashML-DSA, strict encodings,
  prepared keys, and core-only operation.
  
  With `alloc`, `keypair_from_seed_in`, `generate_keypair_in`, `try_generate_keypair_in`, and `SecretKey::try_from_slice_in` write the secret key directly into a box from an allocator
  that the caller selects.
  Moves then leave no by-value copies of the key.
  
  Prepared keys fill storage that the caller owns, in place.
  Construct `MlDsa{44,65,87}Prepared{Secret,Public}KeyStorage::new()` where the storage should live, then call `prepare(&mut storage)`.
  Preparation needs at most 4 KiB of measured stack, instead of holding two copies of a prepared owner
  (up to 163 KiB for ML-DSA-87).
  
  Remove unguarded byte-array temporaries from the partial Keccak lane extraction
  that secret SHAKE operations use.
  
  Decode prepared ML-DSA signing state directly into its caller-owned storage,
  without secret-bearing construction temporaries.
  
  Remove repeated inverse-NTT reductions.
  Outputs stay canonical.
  
  Do not compute unused low remainders when ML-DSA signing needs only the high bits.

- Protect POWER ML-DSA scalar selections and sampler masks from secret-dependent branches
  that the compiler creates.
  The register barrier applies to native and `portable-only` builds.
  Arithmetic, sampling order, and timing-test requirements do not change.
  
  Blind the POWER vector forward NTT of secret polynomials with a mask derived from the secret seed,
  so that repeated small coefficients never reach the vector multiplier.
  Signatures and keys do not change.

- Keep the ML-DSA secret-noise acceptance masks and counts inside zeroizing scratch owners.
  Sampling order, bounded work, public APIs,
  and the existing timing and cleanup claim boundaries do not change.

- Keep ML-DSA SHAKE256 finalization and squeezing inside a local zeroizing reader,
  so that no temporary with secret state is returned.
  Sampler output, public hash APIs,
  and the existing cleanup and constant-time claim boundaries do not change.

- Add the ML-KEM functions `generate_keypair_in`, `try_generate_keypair_in`, `DecapsulationKey::try_from_slice_in`, and `DecapsulationKey::prepare_in`.
  With `alloc`, they take an `Allocator` and write the decapsulation key or prepared key directly into its `Box`,
  so that no by-value copy of the secret stays behind.
  On QEMU RV32 and Cortex-M, generating, importing,
  or preparing a key by value leaves up to a full secret-key copy in the caller's dead stack.
  The new constructors leave none, on the stack or in the freed allocation.
  The by-value constructors stay for core-only use.

- Clear the dead stack below ML-KEM's secret SHA-3 and SHAKE calls
  (G, J, and the PRF) after each call, as ML-DSA does.
  This removes Keccak lane spill copies of seeds, messages,
  and the implicit-rejection secret that the compiler creates and that named state wipes cannot reach.
  Outputs and public APIs do not change.
  Public SHA-3 and SHAKE hashing is not scrubbed.

- Mask the decryption inverse NTT in prepared ML-KEM decapsulation keys.
  Preparation derives a secret dense polynomial from the implicit-rejection secret.
  Decryption adds it before the inverse NTT, and the fused final pass of the transform removes it.
  A ciphertext therefore cannot make the transform process sparse data.
  Outputs and the work for each call do not change.
  One-shot decapsulation does not change.

- Add standalone `no_std` P-256 ephemeral Diffie-Hellman under the `p256-ecdh` feature.
  It validates canonical uncompressed SEC1 peer points,
  generates scalars with a bounded fallible loop, and uses zeroizing secret owners that are not `Clone`.
  Assembly derived from s2n-bignum accelerates it on Apple and Linux AArch64,
  and on Linux and Windows x86-64 (baseline and BMI2/ADX).
  RV64 uses accelerated field arithmetic.
  Other targets use the safe Rust implementation.

- Add the `p384-ecdh` feature with ephemeral P-384 Diffie-Hellman key agreement: `P384EphemeralSecret`, `P384PublicKey`, `P384SharedSecret`, `P384KeyGenerationError`, and `P384PublicKeyError`.
  Peer keys must be canonical uncompressed SEC1 points on the curve.
  The `key-exchange` umbrella feature now enables `p384-ecdh`.

- With the `portable-only` feature, or under Miri, ECDSA no longer calls its AArch64 and x86-64 assembly.
  It uses the portable Rust implementation, as other targets do.
  HKDF-SHA256 uses its AArch64 SHA2 single-block path only when the build enables `target_feature = "sha2"` and not
  `portable-only`.

- Keep the standalone fuzz and evidence-tool lockfiles at the `rscrypto` version during release preparation.

- Remove Intel macOS from the supported target catalog.
  Apple Silicon is now the only supported macOS architecture.

- Remove `verify_with_policy` and `verify_password_with_policy` from PBKDF2-SHA256 and PBKDF2-SHA512.
  Explicit password policies use `verify_with_policy_bounded` and `verify_password_with_policy_bounded`, which need an upper iteration limit.
  Default password verification and explicit primitive operations stay.
  
  Bounded PBKDF2 verification now limits total work, not only the iteration count.
  Each `OUTPUT_SIZE` block of `expected` costs one full run of `iterations`, so verification fails before derivation when `iterations * expected.len().div_ceil(OUTPUT_SIZE)` exceeds the limit.
  Before, a stored record with a long `expected` value could multiply verification time without bound.
  `verify` and `verify_password` apply the same rule with `MAX_VERIFY_ITERATIONS`.

- Remove the retired performance chart and its withdrawn claims from crate packages.

- RSA decryption now requires `out` to hold the longest message the padding admits: `k - 11` bytes for PKCS#1 v1.5 and `k - 2 * profile.digest_len() - 2` bytes for OAEP, for a `k`-byte modulus.
  A shorter `out` returns `RsaPrivateOpError::InvalidLength` before decryption, whatever the ciphertext.
  Before, a short `out` returned `InvalidLength` only when the padding was valid and `DecryptionFailed` otherwise, so an attacker could tell valid padding from invalid padding.
  An `out` of modulus length, as in the examples, still works.

- Raise the minimum supported Rust version to 1.100.0,
  the release that stabilizes the allocator API subset.
  Until Rust 1.100 is stable, build with the 1.100 beta or a newer nightly.
  POWER, IBM Z, and RISC-V builds still need a nightly compiler after that.
  `docs/platforms.md` lists their unstable features.
  
  Exclude x86 SIMD backends on soft-float x86-64 targets, such as `x86_64-unknown-none`.
  Those targets never selected them, because their compile-time capabilities lack SSE2.
  The portable backends stay.
  Rust is phasing out `#[target_feature]` SSE functions on soft-float targets.

- Add `ScryptBlock`, `ScryptParams::memory_blocks`, `Scrypt::derive_with_memory`, and `Scrypt::verify_with_memory`.
  They borrow work memory from the caller instead of allocating it.
  Callers can reuse the memory across operations, or take it from any allocator.
  The operation ignores the initial contents, and clears every block it uses before it returns.
  If the memory is too short, the operation returns the new `ScryptError::MemoryTooSmall`.

- Require both SHA and SSE4.1 for SHA-224 SHA-NI dispatch.
  SHA-224 now uses the same compression capability policy as SHA-256.

- Move the shared RSA verification fixtures out of the benchmark tree.
  Document the provenance, integrity, inventory,
  and consumers of the checked-in external test corpora.
  Make ChaCha20 forced-backend differential runs report production-derived backend IDs, availability,
  and the number of cases run.
  Add source, toolchain, suite, environment, and artifact provenance to coverage reports.
## [0.9.0](https://github.com/loadingalias/rscrypto/compare/v0.8.1...v0.9.0) - 2026-08-27

- Add a misuse-resistant AES-SIV-CMAC-256 nonce-based AEAD profile with allocation-free in-place seal/open operations, typed keys, non-empty borrowed nonces, opaque failed-open errors, and complete rejected-plaintext cleanup.

- Add caller-supplied entropy APIs for RSA profile and TLS signing, a fixed-schedule batched blinding inverse, and half-width CRT assembly dispatch while preserving bounded blinding, fault checks, output cleanup, and allocation-free scratch reuse.

- Add Debug output for Ed25519 verification diagnostic snapshots.

- Add Debug output for AES-GCM nonce-counter state.

- Add narrow AES-128, AES-256, and ChaCha20 header-protection generators with allocation-free mask operations and distinct non-exportable key types.

- Group caller-supplied RSA blinding inputs in `RsaBlindingPair` and add redacted `Debug` output for borrowed RSA private-key inputs.

- Add an allocation-free RFC 6455 WebSocket accept-digest capability behind the explicit `websocket-sha1` feature without exposing general-purpose SHA-1.

- Document checksum and digest I/O adapter state and ownership methods.

- Document SHAKE128 and SHAKE256 state and output-reader APIs.

- Harden the x86 and POWER8 AEGIS-256 backends against out-of-bounds pointer formation while preserving oracle-compatible ciphertext and tags.

- Harden Blake2b length handling, state cleanup, and portable diagnostics.

- Harden Blake2s length handling, state cleanup, and portable diagnostics.

- Harden BLAKE3 tree and SIMD kernel arithmetic, bounds, and assembly ABI validation.

- Harden ECDSA limb arithmetic, endian conversion, diagnostic documentation, and fixed-work RISC-V and s390x multiplication while preserving P-256 and P-384 signature semantics. On s390x, wide nonce reduction now avoids secret-fed multiplication, while caller blinding masks projective, inversion, and final order arithmetic against operand-dependent timing.

- Harden Ed25519 scalar encoding, fixed-base table validation, table selection, and AVX2/AVX-512 IFMA safety boundaries while preserving signature and verification results.

- Harden IBM Z AES key setup and portable fallback code generation, and replace generic ECDSA scalar-order reduction and inversion with faster fixed-shape arithmetic while preserving signatures and public APIs.

- Harden ML-KEM encoding, arithmetic bounds, and key-layout validation.

- Harden PBKDF2 block indexing and document portable verification diagnostics.

- Remove the unused RISC-V CRC-64 Zbc/Zvbc force modes and dead accelerated backend; RISC-V CRC-64 continues to use the portable slice-by-16 implementation until target evidence justifies acceleration.

- Return `Argon2Error::BackendUnavailable` when a forced diagnostic backend is unsupported.

- Restore release assurance with an attributable RSA fixed-width exponent timing gate, FEAT_DIT hardening for AArch64 private exponentiation, and RISC-V-compatible XXH3 backend tests.

- Make the forced hardware ChaCha20 diagnostic functions `unsafe`; callers must establish the documented CPU capabilities before invoking them.


## [0.8.1](https://github.com/loadingalias/rscrypto/compare/v0.8.0...v0.8.1) - 2026-08-11

- Align canonical install examples and the security support matrix with rscrypto 0.8.0.

- Allow Argon2idPassword and ScryptPassword to generate canonical PHC records from a caller-owned entropy source without enabling getrandom. Add exact-width HMAC-SHA256 verification for protocols that specify a 64-bit truncated tag.

## [0.8.0](https://github.com/loadingalias/rscrypto/compare/v0.7.8...v0.8.0) - 2026-08-02

- Avoid duplicate Ed25519 secret expansion and repeated HKDF prefix-state copies without changing outputs.

- Bound default password-record PBKDF2 verification work while keeping raw
  derivation and compatibility policies unbounded. Custom record policies can
  set an explicit ceiling with `verify_with_policy_bounded` or
  `verify_password_with_policy_bounded`.

- Argon2 and scrypt password verification now reject noncanonical or over-budget
  PHC records before decoding, allocating, or running a KDF. The pre-1.0 API is
  split into verifier-owned `Argon2idPassword` and `ScryptPassword` records and
  raw `derive` operations with valid-by-construction parameters; legacy public
  PHC parsing, unbounded verification, builder, version-selection, and
  caller-supplied-salt password helpers have been removed.

- Changed-test planning now runs the workspace test suite when planner output is
  unavailable, invalid, or ambiguous; only a valid explicit empty scope skips
  tests.

- Clear ECDSA accelerated reduction and inversion scratch after use.

- Clear ML-KEM secret SHA-3 and SHAKE state after use.

- Clear portable AEAD authentication state after use.

- Clear RSA private-key validation buffers on every return path.

- Collapse RapidHash to portable `RapidHash64`, `RapidStreamHasher`,
  `RapidHasher`, `RapidSeededState`, and fallible `RapidRandomState`. Remove the
  `RapidHash` alias, 128-bit/native-endian variants, `RapidBuildHasher`, duplicate
  cores, placeholder dispatch, and direct/default `RapidHasher` construction;
  collection hashers now come from an explicit state.

- Constant-time release evidence now inspects production equality paths in final
  linked binaries and binds disassembly, symbols, timing, formal results,
  provenance, and hashes to the exact release commit and build configuration.

- Correct AES-GCM-SIV RFC input bounds.

- Correct cSHAKE and KMAC byte padding at exact rate boundaries.

- Correct x86 CRC-16 and CRC-24 four-way tails, x86 and POWER capability detection, and cached initialization after a
  panic.

- Document Ascon-AEAD128 per-key nonce, data, and failed-decryption limits from final SP 800-232.

- Fix `diag` builds when CRC-32 and CRC-64 are enabled independently.

- Immutable releases now bind a protected tag and exact commit to a deterministic
  source archive, crate, evidence, checksums, and pinned toolchain in an attested
  manifest.

- Reduce RapidHash overhead for fixed-size collection keys without changing hash outputs or allocation behavior.

- Make cryptographic boundaries misuse-resistant: keyed BLAKE2 uses validated borrowed key types and variable outputs fail with typed errors, normal AEAD sealing owns nonce issuance while caller nonces require an expert import, entropy and platform override failures no longer panic, and diagnostic or dangerous capabilities no longer clutter the crate root.

- Normalize RSA CRT exponents before private operations.

- Secret comparison is now owned by fixed-size cryptographic key, tag, and
  shared-secret types. The public generic `ConstantTimeEq` trait, arbitrary-slice
  comparison helper, and slice/array implementations have been removed;
  `SecretBytes` and `SecretVec` no longer provide equality.

- Preserve a scalar declassification boundary for fixed-size secret-owner equality so optimized x86 builds remain covered by constant-time binary proofs.

- Rebind reusable RSA scratch state when switching between same-width keys.

- Panic before absorbing SHA-384, SHA-512, or SHA-512/256 input that would
  exceed the FIPS 180-4 length field instead of wrapping the encoded bit length.

- Reject RSA private-key imports with nonstandard-width factors or factors that fail probable-prime screening.

- Release validation now separates routine assurance from exact-commit evidence, completes focused RSA Miri proofs within the gate, and avoids redundant feature and fuzz execution.

- Remove the unselected diagnostic-only AArch64 Poly1305 kernel and unused ML-KEM phase benchmarks. Production
  dispatch, portable fallbacks, retained constant-time probes, FIPS 203 behavior, and cryptographic outputs are
  unchanged.

- Remove unselected architecture kernels and unused diagnostic hooks. Production dispatch and portable fallbacks are
  unchanged.

- Releases now include an attested snapshot of the enforced default-branch
  controls, and maintainers can detect live ruleset drift before tagging with
  `just check-repository-controls`.

- Require security-strength KMAC tags in default verification APIs and provide explicit primitive verification for protocol-defined shorter tags.

- Release notes now contain only reviewed user-facing entries from `.changes/`;
  commit history is no longer appended as generated changelog noise.

- Secret-bearing fixed-size keys, shared secrets, keypairs, authentication tags,
  and keyed BLAKE3 outputs no longer implement `PartialEq` or `Eq`. Their inherent
  `ct_eq` methods return an opaque `CtDecision`; callers must explicitly consume
  it with `declassify()` when revealing equality is intended. Verification APIs
  continue to return an opaque `Result`. Diagnostic HMAC and Ascon tag-comparison
  helpers now return `CtDecision` instead of `bool`. Custom `Mac` implementations
  must now provide `verify`; `Mac::Tag` no longer requires `Eq`.

- Secret-bearing HMAC, HKDF, KMAC, and PBKDF2 states no longer implement
  `Clone`. Keyed BLAKE2 parameter builders and the variable-output Blake2b state
  also no longer do, because they can retain a MAC key. The `Mac` trait no longer
  requires `Clone`; reuse or share one owner, or construct another keyed state
  explicitly.

  Secret-bearing SHA/HMAC, Ed25519, Keccak, BLAKE2, and BLAKE3 temporaries now
  clear at their actual finalization, reset, transfer, or drop boundary, including
  keyed XOF and parallel heap scratch. The optimized zeroization gate covers
  success, error, early-return, move, reuse, and drop shapes. Secret-key hex and
  generic ECDSA random-source errors no longer echo input or payload bytes through
  `Debug`, `Display`, or the standard error-source chain. Their public fields and
  variants still allow explicit recovery when callers deliberately inspect them.

- The `check` and `check-all` recipes now report formatting and lockfile drift
  without modifying pre-existing source or `Cargo.lock` changes.

- RSA JWT/JWS verification is now bound to one verifier-owned
  `RsaJwtAlgorithm`. Peer-controlled `alg` metadata can only match that fixed
  policy; string-to-profile helpers and runtime algorithm-name signing and
  verification APIs have been removed.

- Verify imported assembly and cryptographic test vectors against immutable upstream sources and deterministic transforms.

## [0.7.8](https://github.com/loadingalias/rscrypto/compare/v0.6.4...v0.7.8) - 2026-07-15

### Security and compatibility

- Hardened P-256 and P-384 signing so secret arithmetic remains fixed-work on
  s390x and RISC-V and caller blinding is established before secret-selected
  points enter field arithmetic. Extended release evidence to cover the affected
  native timing and assembly paths.
- Private RSA DER exports now return `SecretVec`, which wipes its allocation on
  drop and requires `into_unprotected_vec()` for ordinary extraction. Secret
  keys, shared secrets, keypairs, and AEAD cipher contexts no longer implement
  `Clone`; use `duplicate_secret()` when another owned secret is required.
- Constant-time claims are now limited to configurations with passing evidence
  in the matching attested release bundle; `ct.toml` records intent rather than
  proof by itself.

### APIs and performance

- Added HKDF-SHA512, HMAC-SHA3, KMAC128, standalone Poly1305, cSHAKE128,
  `getrandom` key-generation helpers, allocating AEAD helpers, generic signature
  traits, and focused AEAD, signature, RSA, and ML-KEM examples.
- Replaced heap-buffered RapidHash and XXH3 streaming with fixed-size,
  allocation-free state. Added collection-oriented RapidHash support and
  XXH3-128 streaming, with accelerated long streams on AVX2, AVX-512, NEON, VSX,
  and z/Vector.

## [0.6.4](https://github.com/loadingalias/rscrypto/compare/v0.6.2...v0.6.4) - 2026-07-07

- Refreshed the development lockfile to remove the crossbeam-epoch advisory from
  test tooling.
- Updated the ECDSA differential-test oracles for the current `p256` behavior.

## [0.6.2](https://github.com/loadingalias/rscrypto/compare/v0.6.1...v0.6.2) - 2026-07-04

### 🏗️ Build

- decouple asm ownership check from task notes ([c31d405](https://github.com/loadingalias/rscrypto/commit/c31d40564a9723c9301369f7a7a88c7bb70dbf69))
- scope dev-machine recipes and ignore task notebooks ([7236a1f](https://github.com/loadingalias/rscrypto/commit/7236a1f23f8c460ef6007889de563d11ffcb1a8b))

### 📦 Other Changes

- benchmarks: refresh July 4 performance overview and chart ([878999c](https://github.com/loadingalias/rscrypto/commit/878999cbb7c48f368e1dc8d753cf88ff9b536732))
- auth: harden RSA private CRT arithmetic aead: gate forced ChaCha20 kernels on runtime caps ([596498f](https://github.com/loadingalias/rscrypto/commit/596498f0e07e869eac71fd31c157aa1b22186239))
- auth: fix aarch64 ML-KEM bounded SampleNTT stores ([73eb536](https://github.com/loadingalias/rscrypto/commit/73eb53611f762ab2c6dadad1c81a07f47fa4972b))
- crypto: revert aarch64 ML-KEM matrix XOF split route ([6e0a871](https://github.com/loadingalias/rscrypto/commit/6e0a87146c9a187cf5c9d6225ae4452d06504edf))
- crypto: route aarch64 ML-KEM matrix XOF around x3 hybrid ([7cefb0d](https://github.com/loadingalias/rscrypto/commit/7cefb0d50464b392fdc9d312316026c83de75e9f))
- Revert "crypto: feed aarch64 ML-KEM sampler from triple SHAKE state" ([bc21ad6](https://github.com/loadingalias/rscrypto/commit/bc21ad6cfe15e840183ec02ab218e71701852d1c))
- auth: batch aarch64 ML-KEM fused chunk accumulation ([81f2184](https://github.com/loadingalias/rscrypto/commit/81f2184d9dadbe0e3706320a48b4430c04d95e17))
- hashes: revert regressing aarch64 Keccak x3 assembly ([342356e](https://github.com/loadingalias/rscrypto/commit/342356e10248e643248b2d412b17d128c5a648bc))
- hashes: add owned aarch64 Keccak x3 assembly ([481105a](https://github.com/loadingalias/rscrypto/commit/481105a8b86c43c4d43cfeb8ad74ef41ac02d763))
- hashes: restore aarch64 Keccak hybrid batch dispatch ([4887c16](https://github.com/loadingalias/rscrypto/commit/4887c161439b91e0eb7183811df1c69c5cd769ed))
- hashes: route aarch64 Keccak batches through paired SHA3 lanes ([bad0bc6](https://github.com/loadingalias/rscrypto/commit/bad0bc68f80456bd096445ebb83368588493149f))
- auth: batch aarch64 ML-KEM triple rejection parsing ([dae2b42](https://github.com/loadingalias/rscrypto/commit/dae2b42e90eb5345379b22e97b7921026cda45d5))
- auth: keep AArch64 ML-KEM SampleNTT asm on Linux ([883f255](https://github.com/loadingalias/rscrypto/commit/883f2550443dd85038ad462173d3ca24ff744247))
- auth: add bounded AArch64 ML-KEM SampleNTT tail parser bench: expose ML-KEM three-block sampler diagnostics ([a74f9cb](https://github.com/loadingalias/rscrypto/commit/a74f9cb1ad64b6bc16bcfe4f19b61463a98d6fcd))
- aead: restore x86 and POWER ChaCha20-Poly1305 open fast paths bench: expose x86 ChaCha20-Poly1305 open diagnostic row ([e05a270](https://github.com/loadingalias/rscrypto/commit/e05a27056a951faec4607c7bbf58e58685e3d192))
- aead: add measured Linux ChaCha20-Poly1305 fast paths ([f26ef5d](https://github.com/loadingalias/rscrypto/commit/f26ef5d6a15a4931df278b1ae7d1bd0736945e63))
- aead: gate x86 ChaCha20-Poly1305 asm by measured thresholds ([57fe253](https://github.com/loadingalias/rscrypto/commit/57fe253fecf58353ac2e86225a46e88e123b6c06))
- auth: route x86 P-384 signing through complete comb ([1bcc2d1](https://github.com/loadingalias/rscrypto/commit/1bcc2d19cf7b2df93ad3e814a1763ab9ce7e84b4))
- aead: batch owned AArch64 ChaCha20-Poly1305 par4 bulk ([b09e389](https://github.com/loadingalias/rscrypto/commit/b09e38924a432aac293b311c9a182aac24d125d2))
- aead: add owned AArch64 ChaCha20-Poly1305 par4 diagnostics bench: compare owned AArch64 ChaCha20-Poly1305 par4 rows ([1ffcf00](https://github.com/loadingalias/rscrypto/commit/1ffcf00ea01574d9a59818948c2f864aa8c6d5e7))
- auth: expose Ed25519 verify phase diagnostics bench: add Ed25519 verify phase rows ([dbeff3d](https://github.com/loadingalias/rscrypto/commit/dbeff3d1c363732f26352d17da3a47deb8988a82))
- auth: split ML-KEM-1024 row sampling by aarch64 platform bench: expose ML-KEM-1024 quad row sampler comparator ([a6315a2](https://github.com/loadingalias/rscrypto/commit/a6315a21afa57e7b54da80acfd88b10174d82c78))
- auth: batch ML-KEM-1024 materialized row sampling through quad XOF bench: compare ML-KEM-1024 row sampler schedules ([77e0543](https://github.com/loadingalias/rscrypto/commit/77e0543011f589c164719cd1b28ff00f7d792a78))
- auth: expose ML-KEM sampler phase diagnostics bench: add ML-KEM sampler phase rows ([1b3ec7c](https://github.com/loadingalias/rscrypto/commit/1b3ec7c7ef40f90f61713a086745cd335c05b011))
- auth: expose ML-KEM-1024 materialized keygen split diagnostics bench: add ML-KEM-1024 materialized matrix split rows ([2f103b9](https://github.com/loadingalias/rscrypto/commit/2f103b97a63decff488d762d36aa92fe43182037))
- auth: expose forced ML-KEM keygen matrix diagnostics bench: add ML-KEM keygen matrix split rows ([9843d86](https://github.com/loadingalias/rscrypto/commit/9843d8645c73eb374f4aa15a14e700abc883e700))
- auth: batch aarch64 ML-KEM matrix sampling through triple XOF hashes: add Linux aarch64 Keccak x3 permutation support bench: expose ML-KEM triple matrix sampling rows ([22a3fda](https://github.com/loadingalias/rscrypto/commit/22a3fda51838e07f070a8d7b9f31724546803eaf))
- auth: tune aarch64 ML-KEM keygen finalization ([7775a8d](https://github.com/loadingalias/rscrypto/commit/7775a8d847d971d550f6807242df82a9c90674c4))
- auth: route aarch64 ML-KEM NTT through owned NEON ([816e919](https://github.com/loadingalias/rscrypto/commit/816e9190864ab49e8ed94a5b5fc58a6f746808c5))
- auth: shortcut P-384 signing r path and delete dead x86 asm ([2a54d93](https://github.com/loadingalias/rscrypto/commit/2a54d933ed46c752988344223d7609d2ffd6b75b))
- hashes: clear x86 Blake3 and introspection clippy lints ([ae22843](https://github.com/loadingalias/rscrypto/commit/ae22843cd938313784cd1f4967f55cd68eaffc9a))
- aead: tune owned AArch64 ChaCha20-Poly1305 path hashes: clear BLAKE3 diag clippy lints docs: record assembly replacement tuning decisions ([c8f6bfb](https://github.com/loadingalias/rscrypto/commit/c8f6bfb91b6fe7cb8c22f4cb9728a98a8abcf47e))
- hashes: delete Darwin SHA-2 assembly for owned aarch64 kernels aead: expose owned ChaCha20-Poly1305 diagnostic path auth: widen public RSA CIOS threshold and add portable diagnostics bench: split AEAD and RSA assembly replacement benchmarks benchmarks: refresh BLAKE3 overview and README perf chart docs: track assembly ownership notebook decisions ([76f4fa3](https://github.com/loadingalias/rscrypto/commit/76f4fa343412c39c8c6a3bd1b7f3e866a42513aa))
- hashes: retarget BLAKE3 x86 compression and expose diag kernels aead: mark AES-GCM assembly as rscrypto-owned auth: mark RSA assembly as rscrypto-owned bench: add BLAKE3 diagnostic benches and gap report build: gate assembly provenance with ledger check ([e643fe5](https://github.com/loadingalias/rscrypto/commit/e643fe55af7311aa2ccf17f18613e8a63871d08a))

## [0.6.1](https://github.com/loadingalias/rscrypto/compare/v0.6.0...v0.6.1) - 2026-06-24

### 📦 Other Changes

- crypto: validate platform overrides and gate s390x AEGIS ([83bcde8](https://github.com/loadingalias/rscrypto/commit/83bcde865334691387c2d7abb5242f1cfc3479e1))

## [0.6.0](https://github.com/loadingalias/rscrypto/compare/v0.5.0...v0.6.0) - 2026-06-23

### 📦 Other Changes

- auth: add Darwin aarch64 ML-KEM assembly paths ([7832c94](https://github.com/loadingalias/rscrypto/commit/7832c944cc8b6456654b2d7de338a88c16ca0532))
- Revert "auth: add aarch64 ML-KEM quad rejection parser" ([133627a](https://github.com/loadingalias/rscrypto/commit/133627a0b1494eec746c2c434affc968f7113f9a))
- auth: port aarch64 ML-KEM k3 basemul schedule ([2d65c61](https://github.com/loadingalias/rscrypto/commit/2d65c6116a30e468c03c04f49691e7fba55684f2))
- auth: port aarch64 ML-KEM k4 basemul schedule ([abcf8d8](https://github.com/loadingalias/rscrypto/commit/abcf8d86943167ed98c40c17c5ada1b480d517bb))
- Revert "auth: reschedule aarch64 ML-KEM basemul accumulation" ([5bd2052](https://github.com/loadingalias/rscrypto/commit/5bd2052457b7f95bfa1f79dbe88f07ba8ed6e7f2))
- auth: tighten aarch64 ML-KEM inverse final scale ([551f1b6](https://github.com/loadingalias/rscrypto/commit/551f1b6c6fd62ed649b792b4c8067da4a6bd79a4))
- auth: unroll aarch64 ML-KEM inverse NTT asm ([2d725d0](https://github.com/loadingalias/rscrypto/commit/2d725d0152bd40f4a819575e6ea91b56eaffcbbe))
- auth: precompute aarch64 ML-KEM inverse reducers ([7271015](https://github.com/loadingalias/rscrypto/commit/72710156bd95b3b47a9315c330e403fa1e8c3b9e))
- auth: include inverse add asm in aarch64 gate filter ([766132e](https://github.com/loadingalias/rscrypto/commit/766132e858136ba3659c5b825dd4969d09bd6091))
- auth: add Linux aarch64 ML-KEM inverse NTT asm diagnostics ([133b8b6](https://github.com/loadingalias/rscrypto/commit/133b8b62bfc7f7b740ce0a4ceeee4b6629b22029))
- Revert "auth: fuse aarch64 ML-KEM inverse NTT final scale" ([5c79304](https://github.com/loadingalias/rscrypto/commit/5c79304898cf740bcdf473682c2e12a077ae0b20))
- auth: dispatch fused ML-KEM1024 PKE matrix path ([369e422](https://github.com/loadingalias/rscrypto/commit/369e4220553f14730bcad23acde835bb3ab5ba74))
- auth: compact ML-KEM fused rejection into NEON chunks ([9708c1d](https://github.com/loadingalias/rscrypto/commit/9708c1d51bf5707137c89d750ccea4238b3339a9))
- auth: add aarch64 K2 ML-KEM row-dot path ([e28eaee](https://github.com/loadingalias/rscrypto/commit/e28eaee8ad1e5ccb7d9ea828706210eab099d1b5))
- hashes: use paired SHA3 fallback for aarch64 quad Keccak ([d712967](https://github.com/loadingalias/rscrypto/commit/d71296723386e7ce8d7ab5cb53cd46013acdb6ad))
- crypto: add aarch64 triple SHAKE path for ML-KEM sampling ([2f00fa7](https://github.com/loadingalias/rscrypto/commit/2f00fa79bf24c67d1f44fdbbd75f1b01bec4eb58))
- auth: feed fused ML-KEM products from compact aarch64 rejection ([a05a23b](https://github.com/loadingalias/rscrypto/commit/a05a23b1917215f46ea65324656f5d2a8681197a))
- auth: compact aarch64 ML-KEM rejection lanes ([13a50c8](https://github.com/loadingalias/rscrypto/commit/13a50c85bc64de3774cd57b5f31834f67e2fb14c))
- auth: add aarch64 ML-KEM rejection parser ([951be2c](https://github.com/loadingalias/rscrypto/commit/951be2c86d846afcaee2003453768a6596fd9070))
- Revert "hashes: route aarch64 Keccak x4 through SHA3 pairs" ([7e81d7f](https://github.com/loadingalias/rscrypto/commit/7e81d7f75df0b86c83d6b4e52133fc36d1985c7d))
- auth: keep aarch64 ML-KEM sample candidates in registers ([5a94fbe](https://github.com/loadingalias/rscrypto/commit/5a94fbe4e256a923cf0b92ee98e2e5796d3f49ee))
- auth: parse aarch64 ML-KEM sample tails from XOF state ([75b1551](https://github.com/loadingalias/rscrypto/commit/75b155165683ec34555a7f170b83ead8e6a93005))
- hashes: schedule Linux aarch64 ML-KEM batching ([9c6ecb9](https://github.com/loadingalias/rscrypto/commit/9c6ecb9b24b949c9f3b501542df6ff1497b177a9))
- hashes: add Linux aarch64 SVE2-SHA3 Keccak x4 ([315cc93](https://github.com/loadingalias/rscrypto/commit/315cc93f02762662d038e8e904bb954fd369e737))
- auth: parse aarch64 ML-KEM quad samples from XOF state ([56e234a](https://github.com/loadingalias/rscrypto/commit/56e234ab9fd14497265e21300fae59e292996997))
- auth: add aarch64 ML-KEM SampleNTT NEON extractor ([c7c2d89](https://github.com/loadingalias/rscrypto/commit/c7c2d89294cd40135c312d1db2ef114346e0b66f))
- auth: fuse aarch64 ML-KEM K-way accumulate ([95ea2e5](https://github.com/loadingalias/rscrypto/commit/95ea2e5da68a0f4597d6d5dcd505845174449c83))
- auth: tighten aarch64 ML-KEM product-domain reduction ([bf5bfe5](https://github.com/loadingalias/rscrypto/commit/bf5bfe5b3b1e7c3606c3d80435ce8c77dc9229f0))
- auth: vectorize aarch64 ML-KEM product-domain conversion ([c665306](https://github.com/loadingalias/rscrypto/commit/c66530630cee3c9e02c6800123ec1896dd158045))
- auth: fix aarch64 ML-KEM NTT canonicalization ([1e41083](https://github.com/loadingalias/rscrypto/commit/1e41083b9bb0f95177c5e04bde36b674c17c3fbd))
- auth: dispatch Linux aarch64 ML-KEM NTT asm ([67cee6d](https://github.com/loadingalias/rscrypto/commit/67cee6d5276d7d6fef0e38f9fd94f756eb9034b4))
- auth: add fused aarch64 ML-KEM basemul diagnostics ([67caab7](https://github.com/loadingalias/rscrypto/commit/67caab7a540ceb96f80612e8d3098b2afa9d5923))
- auth: vectorize s390x ML-KEM product-domain conversion ([6453f04](https://github.com/loadingalias/rscrypto/commit/6453f042b8fa5a3a4d4bb6bd5f018e533218dcd3))
- auth: batch s390x ML-KEM dot products under CT roots ([4b8f7f4](https://github.com/loadingalias/rscrypto/commit/4b8f7f4c10a2d5a26cfd11877acd84465de86a32))
- auth: prove s390x ML-KEM vector kernels in CT artifacts ([26f80ac](https://github.com/loadingalias/rscrypto/commit/26f80ac29ebdf5dbefaa47a7d971882b226e0bc1))
- auth: add s390x z/Vector ML-KEM NTT kernels ([39cfe62](https://github.com/loadingalias/rscrypto/commit/39cfe62aefef6b8f5df92e7574deb787b2b59a61))
- auth: use materialized ML-KEM matrix path on s390x ([420517b](https://github.com/loadingalias/rscrypto/commit/420517b69742b176fb7ce27657a21f76460021e9))
- auth: fix s390x ML-KEM barrier build mode ([75e7d0a](https://github.com/loadingalias/rscrypto/commit/75e7d0a8821a4cdaa89082e1fef3e00f9334fcd5))
- auth: harden s390x ML-KEM constant-time arithmetic ([446e3d4](https://github.com/loadingalias/rscrypto/commit/446e3d46fc2b3298b79d502904bab4bb0131e1c8))

## [0.5.0](https://github.com/loadingalias/rscrypto/compare/v0.4.1...v0.5.0) - 2026-06-14

### 📝 Documentation

- prepare public docs for v0.5.0 release ([1ba0795](https://github.com/loadingalias/rscrypto/commit/1ba0795447f755ab820d3514cfcd0e06debef5e2))

### 📦 Other Changes

- auth: fix RSA-2048 leakage fixture policy ([c8f6886](https://github.com/loadingalias/rscrypto/commit/c8f6886f343c3771d7bdab14261b703b7277b8a4))

## [0.4.1](https://github.com/loadingalias/rscrypto/compare/v0.4.0...v0.4.1) - 2026-06-13

### 📝 Documentation

- make public docs user-facing and add ECDSA migration guides benchmarks: refresh 2026-06-12 benchmark evidence ([4a3f4e8](https://github.com/loadingalias/rscrypto/commit/4a3f4e88ba04c324f215785b26b934b7f6133e22))

### 📦 Other Changes

- auth: route RSA blinding inverse through fixed scratch ([a33fc67](https://github.com/loadingalias/rscrypto/commit/a33fc67613dde3640139863b3668d808ad53d71f))
- auth: route macOS aarch64 HKDF-SHA256 through SHA2 compression hashes: batch Apple SHA3 Keccak absorb blocks bench: scale README perf chart axis from benchmark data benchmarks: refresh 2026-06-12 benchmark evidence ([f9ab35f](https://github.com/loadingalias/rscrypto/commit/f9ab35f19f3601b8f32b64efec4dd0d738975284))
- auth: add ECDSA P-256/P-384 signing and CT coverage ([f24375d](https://github.com/loadingalias/rscrypto/commit/f24375d31784527ee0964b9dd871d64d5c0a6991))

## [0.4.0](https://github.com/loadingalias/rscrypto/compare/v0.3.1...v0.4.0) - 2026-06-09

### 📦 Other Changes

- crypto: harden asm dispatch and backend equivalence gates ([643dd44](https://github.com/loadingalias/rscrypto/commit/643dd44a9ebecefa5de99f73bc4934fa86846144))
- hashes: fix Blake2b diag multiblock oracle ([053c810](https://github.com/loadingalias/rscrypto/commit/053c8106401ea1cc0078e869f8883ab6059d23fc))
- auth: clear CT helper slice lints hashes: clear Blake2b diagnostic slice lints ([32f0e12](https://github.com/loadingalias/rscrypto/commit/32f0e12c5cfb5b0a15e72651d8aff57af8c66a9a))
- auth: align RSA keygen with FIPS 186-5 A.1.3 ([5ceb703](https://github.com/loadingalias/rscrypto/commit/5ceb703cea4b5355eff022fbb1013f2bdcf30e19))

## [0.3.1](https://github.com/loadingalias/rscrypto/compare/v0.3.0...v0.3.1) - 2026-06-01

### 📦 Other Changes

- bench: add Ascon coverage and refresh HMAC measurement shape ([b06b946](https://github.com/loadingalias/rscrypto/commit/b06b946d217248d634c43688211c9ebe5c2692e8))

## [0.3.0](https://github.com/loadingalias/rscrypto/compare/v0.2.0...v0.3.0) - 2026-05-28

### 🏗️ Build

- allow dev-only RustCrypto rsa audit oracle ([ea83045](https://github.com/loadingalias/rscrypto/commit/ea8304559ea2b4f917c30f462376f49c55481d7c))

### 📦 Other Changes

- auth: drop brittle RSA scratch allocation setup count ([ee4c7fb](https://github.com/loadingalias/rscrypto/commit/ee4c7fb2b136ff8fd11a9e5f5cf8401d0ad2add3))
- workspace: refresh RSA package metadata and docs benchmarks: refresh 2026-05-27 Linux scorecard bench: add RSA scorecard row to README chart auth: clear RSA public clippy lints ([e65cb1c](https://github.com/loadingalias/rscrypto/commit/e65cb1c125f87633254e16895b72b4a2793aa458))
- auth: clear RSA portable-only clippy lints ([cc12c7c](https://github.com/loadingalias/rscrypto/commit/cc12c7cdaa89e69216c0c5714cf39d0434eb4698))
- auth: defer RSA public Montgomery precompute and widen 8192-bit verify backends ([3b2a991](https://github.com/loadingalias/rscrypto/commit/3b2a9911ec7a50654b01ef2ee18aadc239062e9e))
- auth: complete RSA private ops, protocols, and assembly backends ([218d15c](https://github.com/loadingalias/rscrypto/commit/218d15c7c4bf154a90f86c036d777d4875472c96))
- workspace: allow dev-only RustCrypto rsa advisory oracle ([8a7d608](https://github.com/loadingalias/rscrypto/commit/8a7d608e8a7cc81071fce980e42f9ce9b94c2543))
- auth: add RSA verifier, vectors, fuzzing, and Ed25519 assembly backends bench: add RSA verification benchmarks and fixtures workspace: wire RSA dependencies and tracked fuzz corpora ([a3d1e79](https://github.com/loadingalias/rscrypto/commit/a3d1e7920776c7bd9dc751de137f223016673451))
- workspace: refresh README release snippets and local asset ignores ([1d838fe](https://github.com/loadingalias/rscrypto/commit/1d838febe1e8d2d751b8c38d32d838b9a5c2db04))

## [0.2.0](https://github.com/loadingalias/rscrypto/compare/v0.1.1...v0.2.0) - 2026-05-17

### 📦 Other Changes

- benchmarks: refresh 2026-05-17 release scorecard ([3a3a479](https://github.com/loadingalias/rscrypto/commit/3a3a47946d3aa7b3ff0de979a802bfba3fb7a972))
- aead: fuse POWER AES-GCM CTR and GHASH paths hashes: route x86 SHA-256 native streaming before compile-time kernels bench: reuse HMAC state in SHA-384 and SHA-512 benches build: parameterize Linux dev machine just aliases ([1c30a68](https://github.com/loadingalias/rscrypto/commit/1c30a68b667f964982a519a938065f98989322b2))
- bench: cfg-gate aead kernel bench by arch ([2cc1000](https://github.com/loadingalias/rscrypto/commit/2cc1000751a68ec3613a38b078f20f1441d42fb8))
- benchmarks: refresh overview and harden chart parsing ([36b252b](https://github.com/loadingalias/rscrypto/commit/36b252be035f4a589c8813a68cf38afc32b5d0b2))
- aead: extend aarch64 AEAD assembly to Linux auth: add s2n-bignum X25519 assembly backends hashes: remove AES hash primitive from fast hashes bench: drop gxhash competitor benches and fix X25519 aws-lc output benchmarks: refresh benchmark overview after full extraction workspace: drop AES-hash feature and competitor deps ([59b2b37](https://github.com/loadingalias/rscrypto/commit/59b2b374815c063263f50ddebf7870d07cf65581))
- aead: fuse aarch64 ChaCha20-Poly1305 and batch Poly1305 NEON ([7609841](https://github.com/loadingalias/rscrypto/commit/7609841719881f8387f8453fe51581e42ffecbf1))
- aead: fuse x86 AES-GCM assembly with vector counters ([56f75c5](https://github.com/loadingalias/rscrypto/commit/56f75c5f8679325bc6eba89cdf69d5cf5f050ded))
- aead: add AArch64 and x86-64 AES-GCM assembly kernels benchmarks: refresh AES-GCM status ([11ebc4a](https://github.com/loadingalias/rscrypto/commit/11ebc4aed956710955f83100aa438c435b3aaaf9))
- crypto: drop s390x target-feature inline hints ([ff3060e](https://github.com/loadingalias/rscrypto/commit/ff3060e2c0a696884e531a6c18616df828457a5a))
- aead: drop aarch64 AES-GCM scheduling barrier ([4702023](https://github.com/loadingalias/rscrypto/commit/4702023bc56edef99b04b0e7492af8c1d10d7a9e))
- aead: format aarch64 AES-GCM chunk helpers ([31339f2](https://github.com/loadingalias/rscrypto/commit/31339f2cc954ab3e3a066b0bb7c48e5b28a60659))
- aead: batch AES-GCM and GCM-SIV arch kernels ([2088e3f](https://github.com/loadingalias/rscrypto/commit/2088e3f8fd731640772e7162594f6bfe45b493b4))
- bench: fix AEAD required feature gate build: restore s390x inline target-feature gate ([48c75d6](https://github.com/loadingalias/rscrypto/commit/48c75d61782ed186e48ca084fad853b2c0efe8be))
- workspace: gate gxhash dev-dependency on AES SIMD targets bench: skip gxhash competitor rows on unsupported targets ([dc3cf94](https://github.com/loadingalias/rscrypto/commit/dc3cf94f11e0c73f50ad989039c16b617cf1d414))
- aead: ship AES-128-GCM and AES-128-GCM-SIV with full SIMD kernel coverage hashes: add Blake3KeyedHash type with constant-time equality bench: add aws-lc-rs, ring, dryoc, gxhash, ahash, and foldhash competitor rows workspace: wire competitor dev-deps, ungate internal hex module, refresh docs ([0a39948](https://github.com/loadingalias/rscrypto/commit/0a39948a73df05c816163dc7c49b043efc976326))
- workspace: sharpen adoption docs and publish migration guides ([30f9846](https://github.com/loadingalias/rscrypto/commit/30f9846d52a8e6ce0a3d39adf9e0dacfda5cd5f4))

## [0.1.1](https://github.com/loadingalias/rscrypto/compare/v0.1.0...v0.1.1) - 2026-05-02

### 🏗️ Build

- trim tests/testdata/benches from published crate include list docs: fix README quick start imports and add Xxh3 FastHash trait workspace: wire README into doctest harness via ReadmeDoctests hook ([f16a44f](https://github.com/loadingalias/rscrypto/commit/f16a44f5db5527f77ad294e717c64f1b12930bdb))

## [0.1.0](https://github.com/loadingalias/rscrypto/releases/tag/v0.1.0) - 2026-05-02

### 🐛 Bug Fixes

- AESE for subword during key expansion ([09f2ace](https://github.com/loadingalias/rscrypto/commit/09f2ace9f39d0433249648294d58f6508687774a))
- removing the dead code 'square_wide' in favor the the 'square_and_negate_d_wide'. ([8f4dc6c](https://github.com/loadingalias/rscrypto/commit/8f4dc6c23994d9991bd28f4e4b08fbb75f7c02d9))
- removing the dead code around IFMA cleanup ([04c3c41](https://github.com/loadingalias/rscrypto/commit/04c3c415c340ee43f38a7fa30922ce68b878bf1d))
- **auth**: reduce before second mul in AVX2 double — vpmuludq ×19 overflow ([bda61b6](https://github.com/loadingalias/rscrypto/commit/bda61b6791666cc50a6d384f48c367643f42e2f7))
- **auth**: revert AVX2 verify dispatch — AVX2 Straus has a latent bug ([af32c11](https://github.com/loadingalias/rscrypto/commit/af32c11c43cf4ecae97d1ee62806ca73def1afd5))
- **auth**: remove broken IFMA field arithmetic — vpmadd52luq truncates products to 52 bits ([4880a42](https://github.com/loadingalias/rscrypto/commit/4880a42b8df6e0b7b77f685459f94c854c18c823))
- **aead**: emit raw VCIPH bytes on s390x — LLVM lacks the mnemonic and .insn vrr ignores %v<N> operands ([f161381](https://github.com/loadingalias/rscrypto/commit/f1613819b2bb36a0ddead7f6c4d69331253799ec))
- s390x accel: vciph {out}, {block}, {rk} with vreg register class ([81f5125](https://github.com/loadingalias/rscrypto/commit/81f5125d10b223094afe7340e76285689e2d67ac))
- **aead**: pin AEGIS-256 s390x VCIPH registers to V0-V2 ([4b15ae5](https://github.com/loadingalias/rscrypto/commit/4b15ae5f884b458fb40f8770be08c5f1be114b10))
- wrap x86_64 intrinsic bodies in unsafe blocks ([3c8602c](https://github.com/loadingalias/rscrypto/commit/3c8602c2e3fc39a8ebbb9bb27fc0905df83da3e2))
- gate platform-specific test helpers to silence warnings on s390x/power aead: add aes-256-gcm-siv with portable constant-time aes and polyval ([7d4ef59](https://github.com/loadingalias/rscrypto/commit/7d4ef59d192416f219c5efd8e0d5454a43a9b724))
- strict_* arithmetic across checksum module ([a11c7cd](https://github.com/loadingalias/rscrypto/commit/a11c7cd759f7cef4a57b2f8015e8464ae3092c92))
- add #[cfg_attr(miri, ignore)] to hashes prefetch inline-asm tests ([824c2c2](https://github.com/loadingalias/rscrypto/commit/824c2c2aca4cc826b9f6ba692c38f2a4db2f3ff5))
- gate bench streaming_dispatch_info behind parallel feature ([e10f9b1](https://github.com/loadingalias/rscrypto/commit/e10f9b1d74dbfa5496cd8eb07916122953682ebc))
- **checksum**: add missing extern crate imports in crc32 x86_64 tests ([08dc6e4](https://github.com/loadingalias/rscrypto/commit/08dc6e459a333bfb92762c4de8c672a46ed7bc39))
- **platform/backend**: refactor platform && add backend; fix UB in no_std dispatcher ([dbf2e3b](https://github.com/loadingalias/rscrypto/commit/dbf2e3b66810d78b16ef513159a98964faed0430))
- **checksum**: align x86_64 SIMD CRC implementations with ARM approach ([a088d2d](https://github.com/loadingalias/rscrypto/commit/a088d2d1b9ae5b82b459cdc9c33545473d238efb))

### 🏗️ Build

- pin nightly-2026-04-18; raise MSRV to 1.95.0 and trim stale nightly gates checksum: use cold_path for tiny CRC oneshots ([def943a](https://github.com/loadingalias/rscrypto/commit/def943a55a376755b43bf18008a9df97c9e64539))

### 📝 Documentation

- rewrite release.md with full test/security inventory and focused v0.1.0 plan ([6850028](https://github.com/loadingalias/rscrypto/commit/68500288551fc6cd3782f547ed879e1c5ecec329))

### 📦 Other Changes

- checksum: gate aarch64 PMULL EOR3 tables out of Miri ([7d50e3b](https://github.com/loadingalias/rscrypto/commit/7d50e3b7239bbb0f4f7a097f770193cb9dae1230))
- workspace: satisfy fuzz support dependency audit ([d9593fb](https://github.com/loadingalias/rscrypto/commit/d9593fb27abc5d6b18fda2ad8c2dad6bbd3e0e1f))
- workspace: gate fuzz replay tests and forward AEAD support ([268860c](https://github.com/loadingalias/rscrypto/commit/268860c94b97198add71aa57745a3cc17b092601))
- hashes: format Keccak platform cfg ([dff5817](https://github.com/loadingalias/rscrypto/commit/dff5817834fa412ed08e9ddf62a018e2e7821379))
- hashes: split Blake2b counters and prune stale XXH3 diagnostics ([f1a6e96](https://github.com/loadingalias/rscrypto/commit/f1a6e967a4653abdf66b55d712ec6f61e2e4c6b7))
- aead: fix AEGIS aead-only cfg on s390x and riscv64 hashes: clear POWER RapidHash clippy lint ([0047046](https://github.com/loadingalias/rscrypto/commit/004704622b3e4be7f851254f434e1c8e22e0bc15))
- workspace: gate riscv64 blake3 portable SIMD feature ([f5c6ff7](https://github.com/loadingalias/rscrypto/commit/f5c6ff7cb80b3cd168998dd152e934751817ec0d))
- Update mod.rs ([65a3c32](https://github.com/loadingalias/rscrypto/commit/65a3c322e5cfe68ff44a4ec6a72acf26373f95f5))
- hashes: mark losing Blake2 kernels diagnostic-only ([7d2d811](https://github.com/loadingalias/rscrypto/commit/7d2d8119622af1f2f77a5c2d2a9bd9457dc76298))
- hashes: fix POWER sha256 correctness and ascon cfg linting ([a70c659](https://github.com/loadingalias/rscrypto/commit/a70c659672a2e3fd0bf7808a99cda8544db36e1c))
- hashes: restore ppc64 sha256 and tighten ascon hot paths ([abfbb8f](https://github.com/loadingalias/rscrypto/commit/abfbb8ff1ce19ce1b1dd6def85dfd3c324c56a14))
- workspace: split crypto backends and harden validation ([1a0bf2d](https://github.com/loadingalias/rscrypto/commit/1a0bf2dbbb2f535ad5a2ef97775576dd377a95cd))
- auth: fix pbkdf2 oracle digest-version mismatch ([7792145](https://github.com/loadingalias/rscrypto/commit/77921456944302f9ab745ebdfba713dd24a2aee5))
- checksum: keep riscv64 crc64 auto portable and drop stale riscv gates workspace: bump rayon, getrandom, and pbkdf2 deps ([07a38d0](https://github.com/loadingalias/rscrypto/commit/07a38d04bb073529cd8ae7342d3eda20306f81a5))
- clippy ([98eb8df](https://github.com/loadingalias/rscrypto/commit/98eb8df84bcf07d2d4ef35f3bd800fbaca33078a))
- auth: use fixed-base Edwards path for x25519 public keys ([84674be](https://github.com/loadingalias/rscrypto/commit/84674bee13bc5ef9d26a304869d43204d9a38333))
- blake3: byte-pack short root output and refresh benchmark overview ([e8c4b66](https://github.com/loadingalias/rscrypto/commit/e8c4b66d5a1432387aedabecdefaf2de69586ce3))
- aead: batch riscv64 vperm AES ECB blocks checksum: widen riscv64 crc64 zbc folding to 8-way hashes: fast-path xxh3-64 empty input ([21a84f1](https://github.com/loadingalias/rscrypto/commit/21a84f1fe582e3ae7a5beeb3edffd2845456a6f9))
- hashes/aead: fix s390x/ppc64le rotate direction bug in Blake2s and ChaCha20 ([d873e91](https://github.com/loadingalias/rscrypto/commit/d873e91debb6a8be4ea1efa0ad2cfd5fc71e6a0d))
- hashes: clear Blake2 params clippy lints ([b56684d](https://github.com/loadingalias/rscrypto/commit/b56684da2b494fb431b8c219fa3b9d5508cdbfd8))
- clippy ([7572ff7](https://github.com/loadingalias/rscrypto/commit/7572ff7d5b16c52fb70f4555f4e1b99743aedf88))
- hashes: align Blake2 API, add params block, tune Blake2s NEON ror8 ([3e1ea72](https://github.com/loadingalias/rscrypto/commit/3e1ea728935f95fec88dcf816fa61f7575e8ab03))
- hashes: fix s390x Blake2b diagonal lane permutation ([d4de4ee](https://github.com/loadingalias/rscrypto/commit/d4de4ee507c0c99569a123a8414885f95de2b825))
- hashes: disable ppc64le Blake2 VSX and fix s390x test unsafe ([5bc3d90](https://github.com/loadingalias/rscrypto/commit/5bc3d9012bc561cdae222c66bc858e05e2f6c1f6))
- clippy ([6642a7c](https://github.com/loadingalias/rscrypto/commit/6642a7c166aa3cd1f75ab0f05f68a3a2fc6a0d03))
- crypto: harden Blake2/PBKDF2 and tighten AEAD fast paths ([e4b7ff6](https://github.com/loadingalias/rscrypto/commit/e4b7ff6a6b70bb89df7ec2f9b104b016e10f0489))
- hashes: complete Blake2 backends and harden PBKDF2 quality gates ([2453e09](https://github.com/loadingalias/rscrypto/commit/2453e09141aedd229442ddd400b5e707cb6c7b48))
- fix AEAD/BLAKE2 warnings and cross-target unsafe lints ([106b35e](https://github.com/loadingalias/rscrypto/commit/106b35ecdb3cc04d62e582a9d83d7bdb0b1e3cd0))
- pbkdf fix ([a807fdc](https://github.com/loadingalias/rscrypto/commit/a807fdc4b3dda8f03dbb6e55365359061cb80bbf))
- clippy ([fdf620e](https://github.com/loadingalias/rscrypto/commit/fdf620e56317d1b51188fa32ffe5f25637be7fc0))
- auth: add PBKDF2-HMAC-SHA256/SHA512 with precomputed prefix states, direct compress loops, and constant-time verify APIs aead: add Hamburg vperm AES backends for s390x and riscv64 V, route AEGIS-256 and AES-256-GCM-SIV through the new RISC-V backend tier, and tighten fallback security notes hashes: add Blake2b/Blake2s implementations with portable + multi-arch kernel dispatch; optimize Blake3 XOF/oneshot block paths; reorder aarch64 SHA-256 schedule batching; bypass RVV xxh3 long-path dispatch overhead on riscv64 workspace: add `blake2` dependency, wire `pbkdf2`/`blake2b`/`blake2s` features into bundles, and re-export new auth/hash types ([4e24772](https://github.com/loadingalias/rscrypto/commit/4e24772a54fef3f6932e171f815dadb7cd0e3e8d))
- api: harden key/tag security contracts, close no_std feature-matrix gaps, add oracle tests and trait docs ([2c1f7c0](https://github.com/loadingalias/rscrypto/commit/2c1f7c0a4873afea27e1dede028622d7a00c5314))
- fuzz: align scoped harnesses with the feature model ([9a054b0](https://github.com/loadingalias/rscrypto/commit/9a054b00e1e656d039ce0438bef3f5e0dcaeda08))
- aead: fix cross-arch test import warnings ([b240ab7](https://github.com/loadingalias/rscrypto/commit/b240ab78d38531924607cf39d1d85783f101ebb4))
- clippy ([3abe206](https://github.com/loadingalias/rscrypto/commit/3abe2063f83da98745df47b0f30dbe863712c2ba))
- clippy ([6067e26](https://github.com/loadingalias/rscrypto/commit/6067e2628ff5095a38f0195d8567ef4b7eebea31))
- workspace: harden feature graph and release contracts via refining the feature selection into real leaf and bundle boundaries, split shared Curve25519 internals so x25519 stands alone, tighten checksum leaf builds, and add public API/error contract coverage. ([0d4afb2](https://github.com/loadingalias/rscrypto/commit/0d4afb237f43986f5bfe2874a662c71a26c38450))
- aead: remove inline(always) from target_feature helpers ([251ae70](https://github.com/loadingalias/rscrypto/commit/251ae70210163537e24effca0fe542e4e42ca13d))
- checksum: add real riscv crc ladders and split crc64 strategy hashes: blake3 fast-path short xof first-block emission aead: enforce riscv backend ladder for aes-gcm-siv ([57059da](https://github.com/loadingalias/rscrypto/commit/57059dab3fbf37c586811ca620c4ac3fb841bd66))
- revert xxh3 riscv work ([e810843](https://github.com/loadingalias/rscrypto/commit/e8108437b6ff481451a00f4e90525ffe65cc8f00))
- riscv: fuse XXH3 RVV stripe loop and demote CRC64 Zbc to portable ([5e5da61](https://github.com/loadingalias/rscrypto/commit/5e5da61ded11dda98e9089595465f9b44aadbb88))
- riscv: add XXH3 RVV kernel and retune CRC/AEAD dispatch thresholds ([9e4ca10](https://github.com/loadingalias/rscrypto/commit/9e4ca10acc47557554f109e28534e348a7ecb666))
- riscv: add scalar crypto backends and enable full target validation ([b6f0b27](https://github.com/loadingalias/rscrypto/commit/b6f0b272658f29988369f903f8d1e5d2b030ff47))
- lib: expose std in test builds for no_std feature-matrix lanes ([bc71974](https://github.com/loadingalias/rscrypto/commit/bc71974eb4e10f854967c6b3aa56b9605ca52c0d))
- auth: qualify ISA detection macros and silence reduced-feature Ascon warnings ([412a511](https://github.com/loadingalias/rscrypto/commit/412a511464923a88a66381b6b81aae5e1f9d75a7))
- hashes: allow dead code for Ascon x86 batch kernels in no_std builds ([d6aedaf](https://github.com/loadingalias/rscrypto/commit/d6aedaf570bc1902f22776d4844cb65bf10e19bc))
- workspace: add fuzzing infrastructure and close auth performance gaps ([a2d544f](https://github.com/loadingalias/rscrypto/commit/a2d544fd8662309d5f61430d6eabf9c88ed5a31a))
- sha256, hmac, xxh3: eliminate dispatch overhead at near-boundary sizes ([ce78300](https://github.com/loadingalias/rscrypto/commit/ce7830095bc63ec63d2f06e3b9433952ff85428f))
- hkdf: raw-state expand loop to eliminate per-iteration Sha256 overhead hmac-sha256: merge compress calls and batch zeroization for small inputs docs: bench updates for Blake3 small/keyed and the ([b4cf488](https://github.com/loadingalias/rscrypto/commit/b4cf488ef5fa0f25fc76885e03c24299615fbc31))
- aegis256: VEX-encode x86 AES rounds and widen all HW loops to 4-block ([2cfa192](https://github.com/loadingalias/rscrypto/commit/2cfa1923ff8d3cc7743e706ca23a95ab3b4fbed2))
- blake3: use avx-512 compress for all x86 size classes on avx-512 cpus ([2b8f600](https://github.com/loadingalias/rscrypto/commit/2b8f6001b21a42372a923883c8e856fc80bd77a4))
- blake3: use assembly compress for all x86 oneshot blocks ([0da76b4](https://github.com/loadingalias/rscrypto/commit/0da76b4eed8683563efe337d3ddc5521617bfa05))
- sha2: align kernel coverage with reachable dispatch backends ([fb571ed](https://github.com/loadingalias/rscrypto/commit/fb571ed66c1c84687546c770fb90fb02a49028ab))
- sha2: restrict kernel tests to runtime-reachable backends ([342141b](https://github.com/loadingalias/rscrypto/commit/342141b14850348a63aa2487e83d8a7122a0f2aa))
- sha2: fix truncated sha512 x86 dispatch and restore kernel coverage ([602efeb](https://github.com/loadingalias/rscrypto/commit/602efeba9dc2b6ff5f4a55fda356dc5fc84dff24))
- blake3: fix x86 XOF root-output crash and restore kernel coverage ([c24b255](https://github.com/loadingalias/rscrypto/commit/c24b25590b49c5c3de3d5bb88f6d8129708f753b))
- auth,hashes: tighten Ed25519 verify and speed up Ascon hash/xof ([e6c36cb](https://github.com/loadingalias/rscrypto/commit/e6c36cb2718009e9767b1c1e8d3c1c8afda2d725))
- ascon: eliminate dispatch indirection and unroll permutation ([7fecdee](https://github.com/loadingalias/rscrypto/commit/7fecdee2bc40127b623cc001c6dd9a3355e868f8))
- bench: fixing the formatting; adding crc16-ibm and aegis workspace: bumping competitors to latest versions; adding ASCON competitor; fixing APIs for hmac/hkdf updated deps ([b85cc4b](https://github.com/loadingalias/rscrypto/commit/b85cc4be10f256a7ecec838a458051ee7fbcbd5b))
- auth/ed25519: switch x86 AVX2 verify fallback to wNAF Straus ([8a8d894](https://github.com/loadingalias/rscrypto/commit/8a8d894c142d8a729badb1344d15328653010cf3))
- auth: reduce ed25519 verify and hkdf expand x86 overhead ([f05b393](https://github.com/loadingalias/rscrypto/commit/f05b3936dd2b8cb922ddfeda1d90691250c01035))
- benches: cleaning up ([44905e4](https://github.com/loadingalias/rscrypto/commit/44905e439734982d6249c41d5d787fe75f163034))
- clippy ([c6c2f96](https://github.com/loadingalias/rscrypto/commit/c6c2f9686d3e6be74a1b03c3f461c7adad792fc1))
- clippy fix ([d21aad8](https://github.com/loadingalias/rscrypto/commit/d21aad85ac704370ece0044ad8d849212ecb7b0c))
- clippy ([3ea14ff](https://github.com/loadingalias/rscrypto/commit/3ea14ff5a26818c02b66b728dfd98714c51e4ddb))
- diagnostics for the IBM 390x accel ([8d11a36](https://github.com/loadingalias/rscrypto/commit/8d11a36d924ab0e099354986e5a0fa1776fdbacb))
- aead: fix AEGIS-256 s390x byte order (swap i64x2 doubleword halves) ([69f16a7](https://github.com/loadingalias/rscrypto/commit/69f16a76489b6a8ce37d09efcdb15b26f0cce57a))
- aead: fix AEGIS-256 s390x VCIPH by pinning registers to V0-V15 ([00e3f5b](https://github.com/loadingalias/rscrypto/commit/00e3f5be3b5724507bb8ed29f53c68c4f6d39871))
- clippy ([315b66b](https://github.com/loadingalias/rscrypto/commit/315b66bde22491e884affdca81b9c26cea1963d4))
- clippy ([e5b7ae0](https://github.com/loadingalias/rscrypto/commit/e5b7ae07dc0c2ae931f575a53cd29360904e7b45))
- aead: fix AEGIS-256 s390x SIGSEGV (i64x2 vreg); keccak: aarch64 SHA3-CE single-state kernel ([7aa5a9a](https://github.com/loadingalias/rscrypto/commit/7aa5a9a1c01d4ad2667ff584d01bf41e21479b9f))
- aead: hardware acceleration for AEGIS-256 on s390x/ppc64; optimize XChaCha20 + GCM-SIV small sizes ([81b8ac5](https://github.com/loadingalias/rscrypto/commit/81b8ac5ae48cc22f45b48d38908825c3e0ee9cc9))
- aead: fix POWER8 AES register encoding for VSX instructions ([d259d6a](https://github.com/loadingalias/rscrypto/commit/d259d6ad74c0e1050cf4c97fbc41a923e2a41b50))
- aead: fix powerpc64le AES/POLYVAL endian handling ([88ac4c3](https://github.com/loadingalias/rscrypto/commit/88ac4c308d8ffccb3f4b026bc6570773ac7e2e26))
- docs ([ab7280c](https://github.com/loadingalias/rscrypto/commit/ab7280ca512a9a7939f10319807696a8397fc737))
- docs ([16612ae](https://github.com/loadingalias/rscrypto/commit/16612ae606e012d9881312405625327d0162745c))
- aead: hardware AES + CLMUL on s390x, powerpc64, riscv64; Apple M5 detection ([05e3a3e](https://github.com/loadingalias/rscrypto/commit/05e3a3e6b43f55faba51a9ee6b6556e664a4af4e))
- clippy/rustfmt ([a41a620](https://github.com/loadingalias/rscrypto/commit/a41a620aba8c915eaacbff68c4313653e007d4a0))
- aead: AEGIS-256 with AES-NI/AES-CE; ChaCha20 x86 SIMD transpose + vprold/vpshufb ([15e89d5](https://github.com/loadingalias/rscrypto/commit/15e89d5b66857056d9111706857c47111df02f71))
- aead: add Ascon-128 AEAD, VAES-512/VPCLMULQDQ wide paths, and POWER/s390x SIMD backends ([a43fa65](https://github.com/loadingalias/rscrypto/commit/a43fa6545b386e8b342aba426edd6d5fbbb092e1))
- clippy ([e6476d9](https://github.com/loadingalias/rscrypto/commit/e6476d9b8fce8cf6372ee3fe3f587249fc5522ec))
- clippy/unsafe comments ([f5ee551](https://github.com/loadingalias/rscrypto/commit/f5ee5513992606e8ccd358e3a15e5d6a836ef068))
- clippy ([5b55ed6](https://github.com/loadingalias/rscrypto/commit/5b55ed6f59229ac4f6863274c003dd1ed8897b7b))
- aead: add aes-256-gcm with ghash; ed25519: optimize field arithmetic ([8d4b65c](https://github.com/loadingalias/rscrypto/commit/8d4b65c8a169bf973a3fe37d3df80624c21a43f9))
- core: add chacha20-poly1305, cshake256, kmac256, ascon-cxof128; harden ed25519 ([481cf8a](https://github.com/loadingalias/rscrypto/commit/481cf8ae9b4d72f4aebfd4e83966a9b9b6481fec))
- core: remove dead dispatch and bench scaffolding from production paths ([e14540f](https://github.com/loadingalias/rscrypto/commit/e14540fb48e8cdf2e1dde94fc3d152ba6545a3bc))
- hashes: xxh3: fix register pressure — remove empty early-return, align mix32_b with xxhash-rust ([75e7337](https://github.com/loadingalias/rscrypto/commit/75e733764884463a5a4edc618b7ac919644780a8))
- hashes: fused absorb-permute for Keccak — eliminate aarch64 write-then-reload round-trip ([5953ebf](https://github.com/loadingalias/rscrypto/commit/5953ebf87e14dea0925941623672dc4adb813101))
- docs + cleanup: update XXH3 bench data (37L→23L), gate arch-specific dead code ([e93491c](https://github.com/loadingalias/rscrypto/commit/e93491c7a8a283902971442048212d649586be0c))
- hashes: XXH3 flat dispatch + compile-time SIMD — eliminate branch/indirect-call overhead ([9fe0cba](https://github.com/loadingalias/rscrypto/commit/9fe0cba303cdceabf3cf31bfd4df93ead753b385))
- cleanup: remove dead code, redundant extern crate alloc, unused prefetch variants ([3ba7578](https://github.com/loadingalias/rscrypto/commit/3ba7578a2c4c5f2d4f1268d31878949b0b2f6218))
- hashes: XXH3 0B fast-return + SHA-3 sponge absorb bypass ([4cc2228](https://github.com/loadingalias/rscrypto/commit/4cc2228675395f5bd45608972ac3ba7f54b7d046))
- clippy ([3f88c3e](https://github.com/loadingalias/rscrypto/commit/3f88c3eb08a186dc63ef8125d149d1bcad064034))
- hashes: XXH3 NEON accumulate — vuzpq deinterleave, broken dep chain, stripe prefetch ([961330d](https://github.com/loadingalias/rscrypto/commit/961330d03371a51a62e323c9ab409ac1b36e386d))
- auth: HMAC-SHA256 oneshot bypass — direct state + single dispatch resolve ([f2dc11e](https://github.com/loadingalias/rscrypto/commit/f2dc11eb22e1c82a295bd526a49c6943c0cd3ebd))
- clippy ([6bc5e60](https://github.com/loadingalias/rscrypto/commit/6bc5e60f09fb7792b0c19f5dde1d9306ed54a16b))
- checksum: CRC32/CRC32C aarch64 3-tier dispatch — EOR3 kernel for large buffers, hardware CRC for small ([cda6a87](https://github.com/loadingalias/rscrypto/commit/cda6a87e04c6d20c7727c62d94e3852beba46c4f))
- clippy ([e83cfba](https://github.com/loadingalias/rscrypto/commit/e83cfba20a84599fad8484b11aaa4b9fd1a50e8c))
- clippy ([5c04df1](https://github.com/loadingalias/rscrypto/commit/5c04df115e5e5c752c76bae482471a499aa3baac))
- hashes: add RapidHashFast64/128, fix benchmark, optimize codegen (no-avalanche variants) ([eeb8f64](https://github.com/loadingalias/rscrypto/commit/eeb8f64c70c70792f3eb8fd7c2ab7397d1b13c50))
- auth: add HMAC-SHA256, HKDF-SHA256, and Ed25519 + benches hashes: tune SHA-512 x86 dispatch for Zen 5 and add std-round kernels docs: add auth, aead, pqe-pqc, and release roadmaps ([eb7fb87](https://github.com/loadingalias/rscrypto/commit/eb7fb87d3eaaeb7fc782a1632eda7a2c574b1f99))
- hashes: xxh3 IBM POWER10 fix ([0b82f15](https://github.com/loadingalias/rscrypto/commit/0b82f150ace871cfddb596a7509d5be10299089d))
- xxh3: SIMD kernels for NEON, AVX2, AVX-512, POWER VSX, and s390x z/Vector ([3781e87](https://github.com/loadingalias/rscrypto/commit/3781e87e2f78b835214c2dee4a10e29f913cd4db))
- checksum: override Checksum::checksum() to bypass hasher construction ([4e9d67b](https://github.com/loadingalias/rscrypto/commit/4e9d67bccf4bf9581bf60d2903061c9cf0ad3c3c))
- keccak: cfg-gate portable permutation by register file width ([1822dd6](https://github.com/loadingalias/rscrypto/commit/1822dd61a67803a3bc8409e53658f10446c4bab3))
- keccak: rewrite portable permutation with array-based state access ([4dce302](https://github.com/loadingalias/rscrypto/commit/4dce30296662912ae2758d305a92685b8f92cdcc))
- sha512: stitched dual-block kernels with zero portable fallback ([da307b4](https://github.com/loadingalias/rscrypto/commit/da307b4092a8888af82547047188410830343e15))
- sha512: prefer AVX2 over AVX-512VL on all x86-64 vendors ([627dc00](https://github.com/loadingalias/rscrypto/commit/627dc006c8e38273b7fe1b5d9627075917681133))
- sha512: rewrite AVX2 kernel with stitched dual-block architecture ([5d966a2](https://github.com/loadingalias/rscrypto/commit/5d966a2ee11501a2c35a63ed24a62f25e69f8860))
- workspace: clearing out old scripts that are dead checksums: lower bytewise fast-path threshold from 64 B to 7 B ([da6797f](https://github.com/loadingalias/rscrypto/commit/da6797f6321409126a615e3d8062266bb2c74a78))
- checksums: inline bytewise fast-path for inputs ≤ 64 B ([22cd7b7](https://github.com/loadingalias/rscrypto/commit/22cd7b752744c5584ec22a0257778e35892a8999))
- rscrypto: simplify public API and make dispatch introspection size-explicit ([14bdbce](https://github.com/loadingalias/rscrypto/commit/14bdbce65a86fbe6fbdf9407eae821d15700620e))
- IBM s390x ([ba41ca5](https://github.com/loadingalias/rscrypto/commit/ba41ca52ad985c7f61802ea72658e8bf77f334a8))
- hashes: oneshot SHA-3 fast-path + scalar SHA3 CE kernel; blake3: fix XOF clippy three XOF small-output perf fix ([da1fb95](https://github.com/loadingalias/rscrypto/commit/da1fb95659e93bb0235d148eb0fa5d39509e86cd))
- Clippy ([b32e60e](https://github.com/loadingalias/rscrypto/commit/b32e60e3ed1daf48ea709176e299e64172540e2e))
- hashes: use portable kernel for single-state keccak on aarch64 ([7e117b1](https://github.com/loadingalias/rscrypto/commit/7e117b195186ac07cac56ca14ac469a9f8480793))
- hashes: add raw keccakf1600 isolation bench for sponge overhead diagnosis ([250a73f](https://github.com/loadingalias/rscrypto/commit/250a73f94384af339b16ae41c060ca61cd07e550))
- clippy ([42f4129](https://github.com/loadingalias/rscrypto/commit/42f4129927354fc21c7b1ebacca2e91992f988cb))
- hashes: replace keccak dispatch with direct-call permuters ([950698a](https://github.com/loadingalias/rscrypto/commit/950698ad37bb6550b87f6b8518aef9a3aabce4c3))
- ascon: add true batched SIMD hash/xof paths ([8571219](https://github.com/loadingalias/rscrypto/commit/85712193be666195010a63e1bb1dc978c24d332e))
- hashes: add SHA-256 s390x KIMD and ppc64 vshasigmaw kernels; rewrite bench suite; convert keccakf_portable from full unroll to loop ([47b0bc6](https://github.com/loadingalias/rscrypto/commit/47b0bc637e9affcb2d7a0acc7d3a4f93bcc906f7))
- hashes: general code efficiency ([21f6cba](https://github.com/loadingalias/rscrypto/commit/21f6cbab32039b2eeb665d5c3d819ea15b77f244))
- hashes: remove blake3 special-case short-xof prefix path hashes: add s390x KIMD absorb kernel, 2-state interleaved aarch64 SHA3 CE kernel, and Sha3_256::digest_pair ([3e023b4](https://github.com/loadingalias/rscrypto/commit/3e023b4457b80fa9c1dabd2f6add8f567c329ec4))
- hashes: add x86_64 AVX-512 Keccak-f[1600] kernel; add native blake3 root-output emitters across non-x86 backends ([494ebd0](https://github.com/loadingalias/rscrypto/commit/494ebd012342e541409959dc81a6a01e47161351))
- hashes: narrow blake3 xof emit retuning to large outputs ([b373504](https://github.com/loadingalias/rscrypto/commit/b373504f3566541755d68983eda1f8f5ebad0c20))
- hashes: decouple blake3 xof emission from streaming kernel choice ([c4d8701](https://github.com/loadingalias/rscrypto/commit/c4d87013c4eb623a5dd39296ea8a4ce0e498355d))
- checksum: remove redundant inner unsafe blocks from CRC-16 and CRC-24 x86_64 SIMD modules ([ffd128a](https://github.com/loadingalias/rscrypto/commit/ffd128a23e2b5cfcebcac15348ade35d08989513))
- checksum: remove redundant inner unsafe blocks from CRC-16 and CRC-24 x86_64 SIMD modules ([662fcfb](https://github.com/loadingalias/rscrypto/commit/662fcfb86ce4f839ea02ff573a28838f4ea012da))
- checksum: add missing unsafe_op_in_unsafe_fn allow to x86_64 and power SIMD modules ([6d39f4b](https://github.com/loadingalias/rscrypto/commit/6d39f4bae426c2418f4c1bad3796f6d796fa6128))
- hashes: SHA-512 family peak hardware dispatch — AMD vendor-aware, s390x KIMD, ppc64 vshasigmad hashes: fixing Blake3 regressions on 4096B perf checksums: clean up ([724e93d](https://github.com/loadingalias/rscrypto/commit/724e93d08bff3d0e3e77c80650b00afa165bcfd1))
- hashes: wire SHA-512 family per-kernel benchmarks and SHA-384/SHA-512-256 streaming ([389b6ae](https://github.com/loadingalias/rscrypto/commit/389b6ae12fb94f37531eae7db4f5d3a4dc23e1fb))
- hashes: perf: cascade AVX-512 sub-degree hash_many tail to SSE4.1 for ≤4 chunks - blake3 hashes: unify SHA-512 family compression; add aarch64 FEAT_SHA512 hardware kernel ([de1fbb0](https://github.com/loadingalias/rscrypto/commit/de1fbb09d051a676a5dc9a4ee54c88df9c0162f2))
- Clippy ([2230eff](https://github.com/loadingalias/rscrypto/commit/2230eff35438eb3be4edd83abcc9e96e6ca2d36c))
- hashes: wired sha224/256 wasm/risc-v; upgraded the blake3 XOF to improve streaming perf ([c10739b](https://github.com/loadingalias/rscrypto/commit/c10739b5f02125cbfedee19b5653678121f4f43a))
- benches: fixing the run-bench.sh script to fire w/ the 'parallel' feature for clean bench comparisons docs: update readme.md ([1f6aa14](https://github.com/loadingalias/rscrypto/commit/1f6aa140b63cb86ffbf9336be9f4f390deb71b7c))
- clippy ([1b2bf2c](https://github.com/loadingalias/rscrypto/commit/1b2bf2cfd7006877c4adec9433899d80b38c4052))
- clippy fixes ([8e7f6d5](https://github.com/loadingalias/rscrypto/commit/8e7f6d5b49f24f40ef0a2e481b21b0bfa0dc775c))
- clippy fixes ([04a853c](https://github.com/loadingalias/rscrypto/commit/04a853cc2a3afbf58c5733942c85c600a662e44e))
- rscrypto: Bump MSRV to 1.94 and add Debug impls ([8e5d481](https://github.com/loadingalias/rscrypto/commit/8e5d48146e3fafbb5d879078ae9551c6b1648bc8))
- flatten: merge workspace into single publishable crate ([f54f983](https://github.com/loadingalias/rscrypto/commit/f54f983065dcda14c636dad22601365b88a27e41))
- hashes: tighten blake3 one-chunk prefix compression workspace: update gitignore ([23e6fc8](https://github.com/loadingalias/rscrypto/commit/23e6fc89d357bbc6402706a533972d50a9ff3fd2))
- Update mod.rs ([5df7450](https://github.com/loadingalias/rscrypto/commit/5df7450ee8e1dc98bab87876b3fbbe88592823db))
- hashes: tighten blake3 short-chunk and large-input admission ([8f22f83](https://github.com/loadingalias/rscrypto/commit/8f22f836e7b950fd4ce402feefc89a9176320bd2))
- checksum,hashes: restore runtime dispatch caps and wire blake3 exact-chunk aarch64 path ([e1884a9](https://github.com/loadingalias/rscrypto/commit/e1884a94e0016a62572fd703d00f9def6fc40ad6))
- hashes: tighten blake3 little-endian word loads ([fe4cb88](https://github.com/loadingalias/rscrypto/commit/fe4cb881b1f33c27d3e157530f765832df1e1a44))
- hashes: simplify exact blake3 chunk update paths ([a93cd32](https://github.com/loadingalias/rscrypto/commit/a93cd32f782a04cb28bc8d40eca1a19da379812a))
- hashes: update exact blake3 x86 chunk prefix in place ([fa4fb5b](https://github.com/loadingalias/rscrypto/commit/fa4fb5bc2a57c8577afceb941ff79b89a97010ff))
- hashes: narrow blake3 update hot path back to frontier-only fast case ([8281724](https://github.com/loadingalias/rscrypto/commit/8281724bce37a15c344b2dc22806e67208afc4db))
- hashes: split blake3 digest update slow path from hot short path ([afaadd0](https://github.com/loadingalias/rscrypto/commit/afaadd0b37a2121b1be1ed6f42cfb5a74303017d))
- hashes: keep short blake3 streaming updates in chunk state ([7c82edc](https://github.com/loadingalias/rscrypto/commit/7c82edc4372e675a441d0053c2ce176f39ffdec1))
- hashes: revert blake3 exact-chunk start-flag loop reshaping ([541f1b8](https://github.com/loadingalias/rscrypto/commit/541f1b8e46473826b592541455e7390723c7152b))
- hashes: remove per-block start-flag branching from exact blake3 updates checksum,hashes: replace stale dead_code suppressions with cfgs ([89eb909](https://github.com/loadingalias/rscrypto/commit/89eb909a0639ea8c14947170119a4f9ff9faae19))
- hashes: add upstream-shaped portable exact-chunk blake3 update path platform: cleaning up ([f236375](https://github.com/loadingalias/rscrypto/commit/f23637506c144af6934c5d1610ba5f76c7da5f2c))
- hashes: remove redundant blake3 stream kernel and flags state ([0b5513d](https://github.com/loadingalias/rscrypto/commit/0b5513d004f0b7b21f34df27ce4f11141303255a))
- tune: replace TuneKind with explicit blake3 profiles and drop dead generators hashes: split blake3 empty-frontier update from short hot path ([a491791](https://github.com/loadingalias/rscrypto/commit/a491791d2286e94e32c06960aaad5a9bbc4e3347))
- platform,tune: remove platform::tune from runtime architecture hashes: add direct exact-chunk blake3 chunk-state update path ([93f0b51](https://github.com/loadingalias/rscrypto/commit/93f0b51c8253eb2f45c6f8bbfe1ecacbe710f08e))
- platform,tune: remove runtime tune from detection and dispatch hashes: keep blake3 exact-chunk streaming fast path x86-only ([2a86f4b](https://github.com/loadingalias/rscrypto/commit/2a86f4b8ac303898f1b6d586003d7c0bd2f5923d))
- hashes: restore simple aarch64 exact-chunk blake3 update policy workspace: fixing the facade ([7530777](https://github.com/loadingalias/rscrypto/commit/7530777e966e278b6b2cde8ddeda09bb25c5df28))
- hashes: write blake3 exact-chunk state directly into chunk state ([715da43](https://github.com/loadingalias/rscrypto/commit/715da43b0f256b4f3789428f8b8e55b33a68dc05))
- hashes: split blake3 chunk update hot path from general path ([8bc8349](https://github.com/loadingalias/rscrypto/commit/8bc8349d869a68bd1bd79c48f260ec8cf3629adb))
- hashes: narrow blake3 aarch64 exact-chunk streaming update path ([dab5e66](https://github.com/loadingalias/rscrypto/commit/dab5e66b6db7832756c66e79cabb5ab18669f90b))
- hashes: make blake3 aarch64 exact-chunk asm path input-alignment agnostic ([6b3d5d9](https://github.com/loadingalias/rscrypto/commit/6b3d5d9185e73473ad062d75407172ba05dfa7e3))
- hashes: cache blake3 stream kernel id for hasher construction ([d676420](https://github.com/loadingalias/rscrypto/commit/d676420584b75a6364a170e2570d0d3316292772))
- hashes: remove blake3 per-hasher dispatch snapshot ([def58c8](https://github.com/loadingalias/rscrypto/commit/def58c80cba54e0fdfd31f858219dbabe969aec3))
- hashes: simplify blake3 aarch64 exact-chunk update path ([eb9cf4a](https://github.com/loadingalias/rscrypto/commit/eb9cf4a382ea667eb6f9d9f9c960f97fa9200eae))
- hashes: collapse blake3 exact-chunk update dispatch to one match ([0136b52](https://github.com/loadingalias/rscrypto/commit/0136b52a74f5d88e16a18420682d6916fea61047))
- hashes: make blake3 aarch64 exact-chunk asm path output-alignment agnostic ([07d527d](https://github.com/loadingalias/rscrypto/commit/07d527d91855be6b31cf47f6b84bc7fa84d06016))
- hashes: restore correct neon exact-chunk blake3 update path ([2fe90ab](https://github.com/loadingalias/rscrypto/commit/2fe90ab359e9d89885f93868a3fd20665e8568c9))
- hashes: align exact-chunk blake3 update with upstream compressor policy ([d15569a](https://github.com/loadingalias/rscrypto/commit/d15569ab3673e5b8a362f39f773bbe9fd3279bea))
- hashes: remove blake3 exact-chunk streaming detour ([4bf5f58](https://github.com/loadingalias/rscrypto/commit/4bf5f58f0a40e0389282afcd3a277615c1409e14))
- hashes: store blake3 streaming kernels as ids in hasher state ([2f17f3f](https://github.com/loadingalias/rscrypto/commit/2f17f3fc084632d522ec739f32f687425f93034d))
- hashes: narrow blake3 exact-chunk xof update hot path ([53f18c8](https://github.com/loadingalias/rscrypto/commit/53f18c806554c80d002585026f5e11e399dccc3b))
- hashes: use size-class kernel for exact one-chunk blake3 xof updates ([a9131b4](https://github.com/loadingalias/rscrypto/commit/a9131b4b896ea9786e49c5edcd0ed0557514f876))
- hashes: split blake3 xof short-root finalize from slow merge path ([27eb0c2](https://github.com/loadingalias/rscrypto/commit/27eb0c288abd4e7bef32c9f02f1679798435b745))
- hashes: cleaning up the unnecessary hashes covered either by the Rust std lib or too niche/superseded to matter ([53d1b8f](https://github.com/loadingalias/rscrypto/commit/53d1b8f1283e881366ac1f68273edde732c2d4a3))
- clippy fixes; adding some kind of order to the hashes dev plan ([b1c13ad](https://github.com/loadingalias/rscrypto/commit/b1c13ad90a57f18b9b912dbde21bac4cca93bcd0))
- hashes: tighten blake3 xof short-root state and finalize path ([5accb4c](https://github.com/loadingalias/rscrypto/commit/5accb4c12be13495b4b3689122b56b64c6485b21))
- hashes: fix blake3 BP root emitter cross-target gating ([c0a783f](https://github.com/loadingalias/rscrypto/commit/c0a783f8605858d7950605f8c903f650992c0626))
- hashes: add dedicated blake3 root emitter xof path ([fa0f792](https://github.com/loadingalias/rscrypto/commit/fa0f792d6ae5f8650e7e1dbf9bde04e329d94b24))
- hashes: revert blake3 streaming-only frontier and record rejection ([6bf1013](https://github.com/loadingalias/rscrypto/commit/6bf10132ddd13110fb45e412f963a97bea75710a))
- hashes: extend blake3 short-update frontier across chunk rollover ([988d4f5](https://github.com/loadingalias/rscrypto/commit/988d4f558556ee26b82a5c505ae40cbed02a0941))
- hashes: revert blake3 frontier follow-up and record rejection ([8f979bb](https://github.com/loadingalias/rscrypto/commit/8f979bbe0e2717cb3e4b7030066791ad1165756f))
- hashes: extend blake3 frontier mode across short streaming and xof setup ([39de4b5](https://github.com/loadingalias/rscrypto/commit/39de4b529dc92a82b7f7271eb8476464c6861149))
- hashes: add blake3 frontier mode for short streaming and xof ([5f80d1a](https://github.com/loadingalias/rscrypto/commit/5f80d1a79208b1a0f4ebf4ec0ee5b70b34ceede8))
- hashes: record blake3 lazy tree sidecar rejection ([b79d5b5](https://github.com/loadingalias/rscrypto/commit/b79d5b5a4d26f6b4b2bce6ecec1b0a4a8741814f))
- hashes: record blake3 serial-ops snapshot rejection ([13700dd](https://github.com/loadingalias/rscrypto/commit/13700dd153c44f541378657bb6c726760b043da1))
- hashes: split blake3 serial short-update hot path from cold control flow ([b6bae5c](https://github.com/loadingalias/rscrypto/commit/b6bae5cddca6a46c8d06d79e9c62012e40909b0a))
- hashes: split blake3 serial short-update hot path from cold control flow ([4ae6bc3](https://github.com/loadingalias/rscrypto/commit/4ae6bc3fae8a8e67e080b83d25f8bf9a5954263d))
- hashes: rewrite blake3 serial streaming and xof core - reversion commit ([74a6245](https://github.com/loadingalias/rscrypto/commit/74a6245efff14f02172dad3ab3627022af25766d))
- hashes: rewrite blake3 serial streaming and xof core ([675f96a](https://github.com/loadingalias/rscrypto/commit/675f96a94de868e844711732a4b045bfff342fd2))
- hashes: revert blake3 serial xof rewrite and simplify failure map ([13e5e77](https://github.com/loadingalias/rscrypto/commit/13e5e77ef29915731a3210a3288752e7f064651c))
- hashes: rewrite blake3 serial xof setup path and add repeated-update diagnostics ([d5374db](https://github.com/loadingalias/rscrypto/commit/d5374db738898c2fd730a9989415c87b7de62cae))
- hashes: revert blake3 setup-state and bulk-dispatch candidate ([be10196](https://github.com/loadingalias/rscrypto/commit/be101962b2af98c55716938352c211580641a4e8))
- hashes: shrink blake3 setup state and localize bulk dispatch ([04ab0e8](https://github.com/loadingalias/rscrypto/commit/04ab0e8e54d847bd660354dbd1557258c607c51b))
- hashes: revert blake3 hot-state and single-chunk xof candidate ([05f3517](https://github.com/loadingalias/rscrypto/commit/05f3517a2a09daa3989d9e9f471b73572af48c90))
- hashes: shrink blake3 hot state and fast-path single-chunk xof ([1e5778d](https://github.com/loadingalias/rscrypto/commit/1e5778deeb593464e16fd2412a66c2d05a1777cc))
- hashes: revert blake3 compact xof reader experiment ([26afe13](https://github.com/loadingalias/rscrypto/commit/26afe135abd36b64a16d0092feac66ff3d80ddfd))
- hashes: Document Blake3 candidate BA and reject checksum: fix crc64 aarch64 aes feature contracts ([ea0734c](https://github.com/loadingalias/rscrypto/commit/ea0734c80f5a9120ea38e1a9b69972d4124bf0fb))
- hashes: revert blake3 short-read and in-chunk streaming candidate && bumping latest toolchain ([d9d7051](https://github.com/loadingalias/rscrypto/commit/d9d7051505053e3dfa0837054e4203392a5cf390))
- hashes: fix blake3 xof helper unsafe block documentation ([ab1bf11](https://github.com/loadingalias/rscrypto/commit/ab1bf115c6346b9115fec85a831c1802f79b74cc))
- hashes: tighten blake3 xof short reads and in-chunk streaming updates ([539d0de](https://github.com/loadingalias/rscrypto/commit/539d0dec80ed6fd2ffd7627d652d07be9cc79e07))
- hashes: refactor blake3 parallel batch API and fix bench clippy ([dde901a](https://github.com/loadingalias/rscrypto/commit/dde901a1cdefe17edca6eba9a47a955a1e5a5cda))
- hashes: slim blake3 hasher state and localize parallel scratch buffers ([3a5438b](https://github.com/loadingalias/rscrypto/commit/3a5438bee44d784b11f89f8efbaba2ec013f49fa))
- hashes: record AZ bench results and reject candidate ([df9138b](https://github.com/loadingalias/rscrypto/commit/df9138bc2ee780a1d5bc6d89410838b91133775c))
- Revert "hashes: keep aligned blake3 pending subtrees and fast-path single-block" ([f2a2cb6](https://github.com/loadingalias/rscrypto/commit/f2a2cb6875e411addae75299ee10afe7a186d3e3))
- Revert "hashes: reduce blake3 constructor dispatch overhead with shared hasher" ([3b5f51d](https://github.com/loadingalias/rscrypto/commit/3b5f51d70afd61f88d83e8525f7c84ddd46eb975))
- hashes: split blake3 xof-phase into new finalize and drop costs ([c5d3171](https://github.com/loadingalias/rscrypto/commit/c5d3171c4294c0b3d05355b4d6bcb7c0929b1f97))
- Revert "hashes: trim blake3 update/root-output fixed overhead on streaming+xof" ([0b2345b](https://github.com/loadingalias/rscrypto/commit/0b2345bc0c664877b848edd82a5ac32ff4c4a906))
- hashes: add phase-split blake3 xof benchmarks for update finalize and squeeze ([d5d9198](https://github.com/loadingalias/rscrypto/commit/d5d9198bc279333e2621dc8a729b5eaa14f5d008))
- hashes: revert AX intel avx2 stream policy and record regression ([5982369](https://github.com/loadingalias/rscrypto/commit/59823696277b732eb1b1e3fd550d971e92c55ca0))
- hashes: set blake3 intel spr/icl stream kernel to avx2 ([6ba2b95](https://github.com/loadingalias/rscrypto/commit/6ba2b95ce63a065906b6657c6979f75674c6fe28))
- hashes: revert AW xof first-read fast path and record run results ([2a63390](https://github.com/loadingalias/rscrypto/commit/2a6339038a92877f45789a19530cea0501f5fc91))
- hashes: optimize blake3 xof short first-read squeeze path ([4097712](https://github.com/loadingalias/rscrypto/commit/409771272c712c8799fd4dea64475f0474e58052))
- hashes: revert AV pending_chunk_cv removal and record bench regression ([6b9285c](https://github.com/loadingalias/rscrypto/commit/6b9285ccf8e74a59ac371b3887d5f7cdbf4ce543))
- hashes: revert blake3 candidate AU runtime-path simplification hashes: simplify blake3 streaming/xof hot path by removing deferred chunk CV ([abc1a2f](https://github.com/loadingalias/rscrypto/commit/abc1a2f07c21b249e469e1002c8f4c9e75f98891))
- hashes: simplify blake3 streaming/xof runtime paths ([6d508e6](https://github.com/loadingalias/rscrypto/commit/6d508e6a030582bb441bc1e7dbef78f8f660ae57))
- hashes/blake3: revert candidate AT after run 22645562535 regression ([dc522c2](https://github.com/loadingalias/rscrypto/commit/dc522c26c008c99013fedc7d750a50b293155c50))
- hashes/blake3: lock x86 tiny first-update path to stream kernel ([eb61536](https://github.com/loadingalias/rscrypto/commit/eb61536401be7d19433c0da87bcbd99578f790a8))
- hashes/blake3: revert candidate AS after run 22638507919 regression ([0e66733](https://github.com/loadingalias/rscrypto/commit/0e6673377c03af16da4622bdfcdc3df1c6ba9842))
- hashes/blake3: retune x86 stream policy and bypass x86 first-update defer ([6de31a0](https://github.com/loadingalias/rscrypto/commit/6de31a0999444bd66cc481fc5cc38f91fb1c968c))
- hashes/blake3: revert candidate AR after run 22637943751 regression ([25c6364](https://github.com/loadingalias/rscrypto/commit/25c63644a33cccec1c6a9178ea2b5af3f63dee08))
- hashes/blake3: simplify chunk-state streaming update control path ([1107ec6](https://github.com/loadingalias/rscrypto/commit/1107ec6f009a9d329b2aa5c51ccbf19d6f9ea77e))
- hashes/blake3: revert candidate AQ after run 22636554814 regression ([abf3ab8](https://github.com/loadingalias/rscrypto/commit/abf3ab874d6bad537b559186490962f0c583f277))
- hashes/blake3: add kernel-aware xof first-block root-hash fast path ([bf58df9](https://github.com/loadingalias/rscrypto/commit/bf58df99569450e3088650298e4947dc2140a4bf))
- hashes/blake3: revert candidate AP after run 22634499864 regression ([cd597ac](https://github.com/loadingalias/rscrypto/commit/cd597acfb8d09b22dea240da401312807f092014))
- - hashes: refactor blake3 xof_many helper arity ([a780ad1](https://github.com/loadingalias/rscrypto/commit/a780ad164e636ef81769ba685b80943f79e98c12))
- hashes/blake3: split xof single-block vs many-block dispatch and simplify output reader ([686773a](https://github.com/loadingalias/rscrypto/commit/686773a464368f26b3482e8291176f8ca0d92640))
- hashes: revert blake3 xof reader hot-path simplification ([d4ffe54](https://github.com/loadingalias/rscrypto/commit/d4ffe5427240cb1b5506a0508cbf7162912dc2ed))
- hashes: simplify blake3 xof reader hot path and cut short-output overhead ([ec296b8](https://github.com/loadingalias/rscrypto/commit/ec296b859d8ffe85c4de27ffe3c200e174c9b3df))
- hashes/blake3: revert AN and record run 22601614792 xof/streaming regression ([661da62](https://github.com/loadingalias/rscrypto/commit/661da62a39c33cdae751439455251e4f8b84a604))
- hashes/blake3: simplify streaming/xof hot paths and retune x86 stream kernels to avx512 ([56485ac](https://github.com/loadingalias/rscrypto/commit/56485accb7097ca3430e55d7c08ff996f5b404d0))
- hashes/blake3: revert AM linux sse41 asm wiring and record run 22600518259 regression ([097edf6](https://github.com/loadingalias/rscrypto/commit/097edf6ccecb60cfc09ae26d69f9a8a468a81d73))
- hashes/blake3: fix linux sse41 asm data section directive ([8885536](https://github.com/loadingalias/rscrypto/commit/8885536ac33f7124d622cd4a893286f3ed35cafa))
- hashes: wire Linux SSE4.1 asm into blake3 streaming/xof hot paths ([5a7df00](https://github.com/loadingalias/rscrypto/commit/5a7df005e72089ba6c3922a47682ea9e43157776))
- hashes/blake3: revert AL and record run 22593524598 regression ([71d45a1](https://github.com/loadingalias/rscrypto/commit/71d45a1b587fd070ae2b1d82712bafbf5043716f))
- hashes: simplify blake3 xof kernel path and add x86 one-chunk streaming fast path ([e7fbaf9](https://github.com/loadingalias/rscrypto/commit/e7fbaf99651169e2542b8a26402cccfb59606297))
- hashes/blake3: record AK xof/streaming regression from run 22588630907 ([9d32656](https://github.com/loadingalias/rscrypto/commit/9d326560d72f84ca610a2de2a6a70a99a6252f9d))
- Revert "hashes/blake3: debranch streaming chunk compression and simplify xof" ([b0c088b](https://github.com/loadingalias/rscrypto/commit/b0c088b48e262a4abc234a5cf62f2bdaadca1372))
- hashes/blake3: document AJ bench regression and reject via 70e7519 ([ea7f2c5](https://github.com/loadingalias/rscrypto/commit/ea7f2c5c9b6413e561bdbe01174e3c2602d74918))
- Revert "hashes/blake3: use kernel-aware xof root-hash path and retune x86" ([70e7519](https://github.com/loadingalias/rscrypto/commit/70e7519ec2670b53f46f32b0f347bb572bca1477))
- hashes/blake3: record AI regression from run 22559324946 and revert decision ([ddf5c5a](https://github.com/loadingalias/rscrypto/commit/ddf5c5ac25e440f5a26a46bb2e3b892d42f2a353))
- Revert "hashes: inline blake3 OutputState compress dispatch" ([a787d48](https://github.com/loadingalias/rscrypto/commit/a787d4811af15ed848dcf633a8b0cbde8f069e1e))
- hashes/blake3: revert AH lazy tiny xof tail-hint path; record 22556963869 regression ([800445d](https://github.com/loadingalias/rscrypto/commit/800445deda3f0634bfce48bbd1389a2b4fe9034a))
- hashes/blake3: lazily optimize tiny xof init+read with single-chunk tail hint ([03d9943](https://github.com/loadingalias/rscrypto/commit/03d9943e50fad6b5c7bbe5f9e09ace4d0fa6e7d8))
- hashes/blake3: revert AG xof cached-root precompute; record 22555765324 regression ([26ada2f](https://github.com/loadingalias/rscrypto/commit/26ada2f26aa63bf1f344871036c74592dbc35ce1))
- hashes/blake3: cache single-chunk xof root hash for tiny init+read path ([b1f25ea](https://github.com/loadingalias/rscrypto/commit/b1f25ea441b5ec0c20a7573342dcceb867788f9a))
- hashes/blake3: revert AF xof/streaming kernel changes; record 22554313539 full loss ([427a819](https://github.com/loadingalias/rscrypto/commit/427a81959af51f6c2c6fa5122215f56a2db13a46))
- hashes: retune blake3 xof finalize path and full-chunk streaming kernel selection ([c3eaa72](https://github.com/loadingalias/rscrypto/commit/c3eaa7220f9e1500543b2124d88f77c72d43a93e))
- hashes/blake3: revert AE xof/streaming kernel changes; record streaming regression ([e3c6960](https://github.com/loadingalias/rscrypto/commit/e3c6960418b1d673bfbced154c9dbbec72aca8e4))
- hashes/blake3: lift xof portable finalize path and switch x86 streaming to avx2 ([dd8be8e](https://github.com/loadingalias/rscrypto/commit/dd8be8e3be00132dc052685ea4bfad6f1564b280))
- hashes/blake3: narrow single-chunk xof kernel override to Intel portable states ([853fd53](https://github.com/loadingalias/rscrypto/commit/853fd5334a61dac914e275ca33b0b823d5d304e0))
- ashes/blake3: revert AC single-chunk xof kernel override; record AB/AC rejects ([450d782](https://github.com/loadingalias/rscrypto/commit/450d782d1d5e17ae45011d0c86845064bc1c80fc))
- hashes: select size-class kernel for single-chunk finalize_xof ([aea12be](https://github.com/loadingalias/rscrypto/commit/aea12be21542ba146af042819f0dd4546c4ec62a))
- ashes: revert Blake3Xof lazy scratch-buffer initialization ([19bc72b](https://github.com/loadingalias/rscrypto/commit/19bc72b286c43140a48497b9f06d1fa92753e156))
- hashes: lazily initialize Blake3Xof scratch buffers ([bd61c53](https://github.com/loadingalias/rscrypto/commit/bd61c5392b35289685ab277815aefa1414f93f83))
- hashes/blake3: optimize short streaming/xof paths and retune 64KiB+ parallel admission ([b493be1](https://github.com/loadingalias/rscrypto/commit/b493be1a0bb220ee01703aa9ba8f9c6d0e84acdc))
- checksum: add aarch64 crc16 pmull+eor3 kernels and wire graviton dispatch ([b34a9b9](https://github.com/loadingalias/rscrypto/commit/b34a9b9e0ede0b02661aef95847fe8a8006b9b5a))
- hashes: promote streaming kernel after first full chunk ([b160f5a](https://github.com/loadingalias/rscrypto/commit/b160f5acda892e6f4f4aa879bff7ed2736f2f2d5))
- checksum/hashes: remove hot-path overhead in arm crc16 2way and blake3 dispatch accessors ([171d60d](https://github.com/loadingalias/rscrypto/commit/171d60de8df636e0040257965ec5784fb07aed19))
- checksum: revert crc16 aarch64 2-way pointer-walk loop rewrite ([aa2979c](https://github.com/loadingalias/rscrypto/commit/aa2979ce3c7c77781e2e076e6d86be59fe5dd8a6))
- checksum: optimize aarch64 crc16 PMULL hot loops with pointer-walk folding ([8137efe](https://github.com/loadingalias/rscrypto/commit/8137efee91a3d211286b34bfc80d701051ea65b8))
- Update dispatch_tables.rs ([b6e2065](https://github.com/loadingalias/rscrypto/commit/b6e2065591683ad52f563295fcf3d36566c1783d))
- checksum: cache crc16 dispatch/table in hasher state ([b43a088](https://github.com/loadingalias/rscrypto/commit/b43a088f46b004ff40bf707550164835c880d22d))
- checksum: retune zen4 crc64 l dispatch with xz hybrid and nvme 2way ([96d25b3](https://github.com/loadingalias/rscrypto/commit/96d25b3432c1800c106096f0c3d8d00f370ffed7))
- checksum,hashes: cache crc64 dispatch in hasher state, retune x86 crc tables, and add s390x short-batch blake3 fallback ([2420ac8](https://github.com/loadingalias/rscrypto/commit/2420ac80552cfb829d4b0df83daef8a9aa644175))
- hashes: revert generic one-chunk compress-inline candidate ([8e78bd2](https://github.com/loadingalias/rscrypto/commit/8e78bd252d5781ea65498d809f777680574e2b00))
- hashes: inline generic one-chunk final compress dispatch ([99874ad](https://github.com/loadingalias/rscrypto/commit/99874ade34df2210a5745b5100968271a71c961e))
- hashes: remove BLAKE3 exact-tree copy-back in oneshot reduction ([3e9bac9](https://github.com/loadingalias/rscrypto/commit/3e9bac930dfadc7edf12bce2ff8898f2fe5dc2f5))
- hashes: trim BLAKE3 oneshot exact-tree overhead for small inputs ([5c52746](https://github.com/loadingalias/rscrypto/commit/5c5274615caf479f7fc71c607c5cb5da8030f645))
- checksum: add graviton3 crc16/ccitt l hybrid dispatch ([a94a8e7](https://github.com/loadingalias/rscrypto/commit/a94a8e7d192ba259fc8fd6791f697b08541ca9d2))
- Revert " checksum: unroll+prefetch aarch64 crc16 pmull 1-way fold loop" ([91a8f07](https://github.com/loadingalias/rscrypto/commit/91a8f07c5f591494dd99884fc11584142e9d1c88))
- checksum: retune graviton crc16 dispatch (g3 ibm hybrid, g4 m/l 2way) ([04009ce](https://github.com/loadingalias/rscrypto/commit/04009ce07f922f8bc3e43df328f2bb50ae6c6c7c))
- checksum: split graviton3/4 crc16 l-xl dispatch tables ([ee3aeb0](https://github.com/loadingalias/rscrypto/commit/ee3aeb0b6effd97ff8880c9ed2a74a9e5aefc5a6))
- checksum: retune graviton crc16 l/xl dispatch to pmull-2way ([a5a2c85](https://github.com/loadingalias/rscrypto/commit/a5a2c85ef5c03ae7f0ba3ee9d7db2064ce4de777))
- checksum: retune intel-icl crc32/ieee s dispatch to vpclmul-2way ([19a04e1](https://github.com/loadingalias/rscrypto/commit/19a04e1b778eda4005beed986c0b6cd68a2fada2))
- checksum: retune intel crc32 s dispatch (spr 2way, icl 8way) ([4eab23c](https://github.com/loadingalias/rscrypto/commit/4eab23c03474eb6cad5f55bad48862a271e868db))
- checksum: cache crc32/crc32c auto dispatch table in hasher state ([ee5eee4](https://github.com/loadingalias/rscrypto/commit/ee5eee46e46757de8ccddf2611b368b496c0fbb1))
- checksum: restore icl crc32 s vpclmul and rework aarch64 crc32 xs/s hot path ([db96691](https://github.com/loadingalias/rscrypto/commit/db96691e940af2ae1f19a0e81dc0859df6f5c84f))
- checksum: retune intel-icl crc32 s to vpclmul-2way and document focused gap plan ([3421e2a](https://github.com/loadingalias/rscrypto/commit/3421e2a0b335add88358965299cf0fc1740ec65e))
- checksum: revert intel-icl crc32 s dispatch to vpclmul ([362bbce](https://github.com/loadingalias/rscrypto/commit/362bbce3252326827a21965322c21d6e17f6f41e))
- checksum: revert Graviton4 hwcrc xs/s retune and record failed bench ([2e6f938](https://github.com/loadingalias/rscrypto/commit/2e6f938ea51796aaefd348b4ee8fdfa8f8cb5f6d))
- checksum: split Graviton4 table and retune crc32/ieee xs/s ([b0b9de7](https://github.com/loadingalias/rscrypto/commit/b0b9de75534b476cba9241f22ea142a0825655ae))
- Revert "checksum: cache CRC32/CRC32C dispatch in hasher state and mapping" ([1c171f1](https://github.com/loadingalias/rscrypto/commit/1c171f19246836f550f8ccb2794da66385214e23))
- hashes: revert rayon-aware blake3 parallel admission and 1MiB parallel gate ([8e070d1](https://github.com/loadingalias/rscrypto/commit/8e070d16fcec8074a7df4e46ff9ed840b8c33f43))
- hashes: make blake3 parallel admission Rayon-aware and add 1MiB parallel gate ([fede7b2](https://github.com/loadingalias/rscrypto/commit/fede7b2c772b9b7ef1fe428d768c8237f42bd46d))
- hashes: gate avx2 one-chunk hash_many fast path by x86 tune kind ([21f9c68](https://github.com/loadingalias/rscrypto/commit/21f9c682e63b9642a3a0c689d54f51187e395f1d))
- hashes: revert global avx2 one-chunk blake3 fast path and record candidate V regressions ([42d10e7](https://github.com/loadingalias/rscrypto/commit/42d10e78cda64f1d92792b4d5615dda946192229))
- hashes: add avx2 one-chunk exact-block hash_many fast path for blake3 oneshot ([b7c7984](https://github.com/loadingalias/rscrypto/commit/b7c7984361d190231e7a411f890fac3ee3120f37))
- hashes: route intel-spr short oneshot to avx512 and add avx512 one-chunk asm hash_many fast path ([01f80aa](https://github.com/loadingalias/rscrypto/commit/01f80aad26a3eb7db1f8dafca73ee758fb087bcf))
- hashes: revert candidate T avx512 short-path and record failed intel bench ([f2c61ad](https://github.com/loadingalias/rscrypto/commit/f2c61adb7635d920441e2d90b0ff41073fda8801))
- hashes: narrow blake3 avx512 short-block fast path to <=4 blocks ([77997e4](https://github.com/loadingalias/rscrypto/commit/77997e45507ec7b7eae49bc41f27fbd42794bbf4))
- hashes: revert candidate S short-block avx512/neon chunk-compress fast paths ([43dbe5c](https://github.com/loadingalias/rscrypto/commit/43dbe5c5544800c39bb7cc32e0164c3b0766b5d1))
- hashes: add blake3 short-block fast paths for avx512 and neon chunk compression ([9f4459a](https://github.com/loadingalias/rscrypto/commit/9f4459a89ce5f9fa5b3ab6c0afe05db6994b4ef4))
- hashes: revert power10 dispatch and one-chunk helper devirtualization ([086f99b](https://github.com/loadingalias/rscrypto/commit/086f99b49bc4d219ef0ce741bc43006cc1a7ed24))
- hashes: tune power10 short dispatch and devirtualize blake3 one-chunk x86/aarch64 paths ([7c0b8f5](https://github.com/loadingalias/rscrypto/commit/7c0b8f5de3f385741ce1004c48fe2922e6d4e492))
- hashes: optimize generic BLAKE3 one-chunk path with inline dispatch and zero-copy aligned tails ([ae6b775](https://github.com/loadingalias/rscrypto/commit/ae6b775c2f606331e975e5466a3ea8de44b78b19))
- hashes: add shared one-chunk BLAKE3 oneshot fast path and log candidate P results ([e28c9b9](https://github.com/loadingalias/rscrypto/commit/e28c9b9223b056cf87a94a24655248397f8a6084))
- hashes: enable BLAKE3 vector bulk dispatch for IBM Z and POWER profiles ([3a57016](https://github.com/loadingalias/rscrypto/commit/3a5701628d43a769fad3913a443788fa3b789107))
- hashes: revert noinline oneshot split and lock blake3 perf loop plan ([c445215](https://github.com/loadingalias/rscrypto/commit/c44521528b069a094cddb9267d5bf6c55cefb7ae))
- hashes: split blake3 oneshot hot paths into noinline helpers ([0b12fe3](https://github.com/loadingalias/rscrypto/commit/0b12fe36b99dcba32e6a0d5b959ba84c644e1cff))
- hashes: keep short blake3 inputs portable on aarch64 server profile ([99ce277](https://github.com/loadingalias/rscrypto/commit/99ce2779b54b4b1f09e745ac93f61943bb94ec38))
- hashes: reverting the attempt to optimize blake3 clone by copying only initialized cv stack ([649e58b](https://github.com/loadingalias/rscrypto/commit/649e58b24665372f003ede13aa46259767eda843))
- hashes: optimize blake3 clone by copying only initialized cv stack ([c0d736b](https://github.com/loadingalias/rscrypto/commit/c0d736ba289049a8a2d2cd518eac5970c0676256))
- Revert "hashes: remove aarch64 one-chunk helper kernel-id dispatch" ([c4ae105](https://github.com/loadingalias/rscrypto/commit/c4ae10564ab0a706cd29e39fe01ffd99f5c30a75))
- hashes: split blake3 oneshot fallback into cold helper ([1434fa2](https://github.com/loadingalias/rscrypto/commit/1434fa22c1f32b50a9e2ae824eaac4340fe5b935))
- hashes: stop inlining blake3 root_output_oneshot into digest_oneshot_words ([d21f59a](https://github.com/loadingalias/rscrypto/commit/d21f59a021bf934aff7cf262588d5250bea8067d))
- hashes: revert blake3 work on boundaries/policy and lock kernel-first perf plan ([6bb3279](https://github.com/loadingalias/rscrypto/commit/6bb32793b0129b0d3473d5a472f3fd8fad157ea1))
- hashes: narrow blake3 plain 1024 first-update override to intel avx512 ([84f8f07](https://github.com/loadingalias/rscrypto/commit/84f8f07d302ac6c590e3448a35c6c0ee96f43bce))
- hashes: add plain-mode x86 short split policy for blake3 oneshot/update ([da160b9](https://github.com/loadingalias/rscrypto/commit/da160b950b2ed1c965362812f86efb0cd485b1ad))
- Revert "hashes: add x86 exact-chunk fast path in blake3 ChunkState update" ([c6b36ed](https://github.com/loadingalias/rscrypto/commit/c6b36ed1d1ccdd0931913d6bc89e7974691d139e))
- Revert "hashes: add block-aligned single-chunk fast path for blake3 short" ([5b7497e](https://github.com/loadingalias/rscrypto/commit/5b7497ee031d1ae7f978d3b492701ce07bc0bb0b))
- hashes: revert blake3 x86 one-chunk inline path ([3f6ae9a](https://github.com/loadingalias/rscrypto/commit/3f6ae9a046e77fa6345bb5c3175b5f9375f1ade4))
- hashes: inline x86 one-chunk pre-final block compression in blake3 oneshot path ([e364abb](https://github.com/loadingalias/rscrypto/commit/e364abb64998208528559332ca158533f78ad086))
- hashes: unify blake3 public oneshot path for plain keyed and derive ([0f1b1b8](https://github.com/loadingalias/rscrypto/commit/0f1b1b82aa9d97a877836125d7954dad6b087711))
- hashes: add blake3 oneshot apples-to-apples attribution benches ([c54a494](https://github.com/loadingalias/rscrypto/commit/c54a49492dbf6638bbd4ddaacd05092435c2d95c))
- hashes: add first-update single-chunk fast path and drop s390x-specific finalize fallback ([b4f785f](https://github.com/loadingalias/rscrypto/commit/b4f785f7dbdffa1ef33e9be2eb1f0e14f71af54e))
- hashes: s390x fallback for 1024 single-chunk finalize ([6469d31](https://github.com/loadingalias/rscrypto/commit/6469d315d3b5146277a405541b1a56b955c65b91))
- hashes: candidate F fast-path blake3 single-chunk finalize root tail ([934ccde](https://github.com/loadingalias/rscrypto/commit/934ccdedefa14aa67339ea9bb374f82b3c438b2a))
- hashes: candidate E revert blake3 short-update escalation keep tiny finalize cleanup ([62668f2](https://github.com/loadingalias/rscrypto/commit/62668f20d11eeae29057287bc7e44e1009a25779))
- - hashes: candidate D optimize blake3 pristine short streaming path ([b55ad17](https://github.com/loadingalias/rscrypto/commit/b55ad178723dcb51f2d78edf02b8528fbd2a7374))
- hashes: revert blake3 x86 candidate-b and add candidate-c final-block fast path ([8b9f3d1](https://github.com/loadingalias/rscrypto/commit/8b9f3d1e4895cc3556529a2c8cd20ec429f8a5db))
- hashes: optimize blake3 x86 one-chunk short-path compression loop ([a39e33a](https://github.com/loadingalias/rscrypto/commit/a39e33a04ec4a6133114829540e2e220d095778f))
- hashes: simplify blake3 short-input one-chunk hot paths ([857485f](https://github.com/loadingalias/rscrypto/commit/857485f2f846865df509124c947500ba38d8d65d))
- hashes: route server aarch64 blake3 short oneshot classes to neon ([66457ee](https://github.com/loadingalias/rscrypto/commit/66457eee2d201c8c980b11f4bb43eb35b68ff4c5))
- hashes: add blake3 short-input attribution bench and baseline update ([664401e](https://github.com/loadingalias/rscrypto/commit/664401e7b6dc80c71e48b182b4aca52a5116d786))
- hashes: enable full blake3 gate diagnostics and record baseline tables ([4d35d53](https://github.com/loadingalias/rscrypto/commit/4d35d5307422e4572d471e418a64fd6ba05e53d5))
- rscrypto: cache busting ([fe99daf](https://github.com/loadingalias/rscrypto/commit/fe99daf335e04d63d98601bb9e9ab5a715f2de55))
- rscrypto: tuning updates to apply and applied ([c05b449](https://github.com/loadingalias/rscrypto/commit/c05b449abcd5fe93393b845d8086abc2dbb82cc2))
- rscrypto: fixing the massive stack allocation issue ([e47feee](https://github.com/loadingalias/rscrypto/commit/e47feee7b178a7534b119f0e89fca297d80e2630))
- rscrypto: expanding the tuning engine for Blake3 (w/ extensibility in mind for future hashes) to prioritize real workloads - latency - instead of ONLY throughput. ([100d5b5](https://github.com/loadingalias/rscrypto/commit/100d5b5924ebb545e10155158f7a7c13105cf704))
- rscrypto: profiling w/ cargo-asm, cargo-llvm-lines, and samply to try to get to the bottom of the perf story for Blake3. We're getting closer. ([3c8e19d](https://github.com/loadingalias/rscrypto/commit/3c8e19d757abbedcbf2f6503b805634012d68c63))
- rscrypto: hardening the test vectors to get a better output during failures. Cleaning up. Added a few lints to improve the perf/correctness/etc. improved the check-all command locally. ([2f8a4f8](https://github.com/loadingalias/rscrypto/commit/2f8a4f8aceeb2f78888ca0c1c93d4e8a97b8580f))
- rscrypto: tuning applied ([0144149](https://github.com/loadingalias/rscrypto/commit/0144149a180b064a6ddb3549c226ef4f13ff01dd))
- rscrypto: committing the latest tuning for the full wheel on Blake3 so far ([7ec3f49](https://github.com/loadingalias/rscrypto/commit/7ec3f49792efc3ae4bcaf59454f5524a5346154f))
- rscrypto: applying the Mac M1 tuning results ([6f820be](https://github.com/loadingalias/rscrypto/commit/6f820bef276b2f79b31536eb4c74fe9e66dfaedb))
- rscrypto: fixing the license issue w/ cargo-audit ([a22dfbd](https://github.com/loadingalias/rscrypto/commit/a22dfbd029a3a2925255626bc5c152fa171face2))
- rscrypto: fixing the tuning timeouts - fucking annoying, expensive, and sloppy on my part. ([43969b4](https://github.com/loadingalias/rscrypto/commit/43969b4c713b1ee16845eddfaad7beb75007ffce))
- rscrypto: fixing tuning engine again ([2fc38aa](https://github.com/loadingalias/rscrypto/commit/2fc38aad281c3997fd0ebb3b1bbd2ad798bd5035))
- rscrypto: fixing the tuning split ([0759071](https://github.com/loadingalias/rscrypto/commit/07590711717ef998d7cfa82fa54d00038b26792f))
- rscrypto: tuning improvements - cleaner split, better artifacts. ([0cc25be](https://github.com/loadingalias/rscrypto/commit/0cc25be1360cc9ab66e9ca41c607ef086e6ca553))
- rscrypto: split measurement/policy in the tuning engine to improve accuracy and efficiency. ([3227b16](https://github.com/loadingalias/rscrypto/commit/3227b1688ed7790eac05f6b35336b341fba6ede2))
- rscrypto: updating the tuning engine to hard error when the 'quick' flag is set to true. ([c4e2998](https://github.com/loadingalias/rscrypto/commit/c4e2998207daac1dbc97178c0c0b6a29d535c11a))
- rscrypto: fixing the tuning engine efficacy and updating the cross-arch stream misses issue w/ blake3 during tuning runs.So ([37a3aa8](https://github.com/loadingalias/rscrypto/commit/37a3aa83c96c985117d4a774c7ee838201490a83))
- rscrypto: addressing a few more gaps in perf for the Blake3 impl across arches ([28c9969](https://github.com/loadingalias/rscrypto/commit/28c996909a0726e3d7a777aa19ae856b261b1308))
- rscrypto: fixing the broken sse4.1 SIMD paths for x86-64 ([e241e4e](https://github.com/loadingalias/rscrypto/commit/e241e4e574bc721d6deedc87b06f5424a9f75e19))
- rscrypto: wired the ASM for AVX512; brought parity to the Graviton/Neoverse Blake3 impls becasue they're targeting server chips; started to fix the 'reuse' in critical paths issue. ([ddf900a](https://github.com/loadingalias/rscrypto/commit/ddf900ac9c84a00964416da94bb542ad1b45c47f))
- rscrypto: updating the benches for parity across the 'rscrypto/official/official-rayon' impls. Added the correct Blake3 tuning options so that we're not forcing one-shot on everything foolishly. Updated the hardcoded streamingTable definitions. ([33ef210](https://github.com/loadingalias/rscrypto/commit/33ef210b1471e4b277c688436d06a42900ba7861))
- rscrypto: fixing the Clippy lints for the Blake3 keyed/derive ([07f4433](https://github.com/loadingalias/rscrypto/commit/07f4433837819b2b5996e2ec78b28c98cb282e91))
- rscrypto: fixing the tiny/small keyed/derive perf for Blake3 ([8c5050b](https://github.com/loadingalias/rscrypto/commit/8c5050b063c67921bfc70541cbd54877a05c780f))
- rscrypto: fixing the buffered benches w/ 8KB. ([eecfaaf](https://github.com/loadingalias/rscrypto/commit/eecfaafb7ee963c0cf930acd809218ceb37c0fba))
- rscrypto: updating the machines from AWS for CRC parity w/ the crc-fast crate. ([16bed15](https://github.com/loadingalias/rscrypto/commit/16bed157089e48d0a24ea4b325d46accd0a0f2e4))
- rscrypto: adding the s390x/power arches to the zig cross-compilation checks and fixing the issues. ([85da199](https://github.com/loadingalias/rscrypto/commit/85da199707d9b0424bad17e4f3d5862c69159711))
- rscrypto: fixing the IBM clippy warnings and test failures ([61fe940](https://github.com/loadingalias/rscrypto/commit/61fe940ed4f7c3c365e08ae76013a569217ab17c))
- rscrypto: improving the IBM cache hits/speed, hopefully. ([e621ace](https://github.com/loadingalias/rscrypto/commit/e621ace5495f2d9ceb74edf36fa3b5129c688ba7))
- rscrypto: fixing the IBM issues ([f9589d0](https://github.com/loadingalias/rscrypto/commit/f9589d0ca2ee27ac954ab3670b87d758e019a64b))
- rscrypto: fixing parallel streaming and parallel admission policy; updating the comparitive deps. ([2c3b714](https://github.com/loadingalias/rscrypto/commit/2c3b714f65ba278bb2ce049802552d7a2f98a4f7))
- rscrypto: fixing the IBM specific implementations to avoid the compiler issues w/ s390x detection failures and Clippy lints ([f929005](https://github.com/loadingalias/rscrypto/commit/f92900530cc92ed65de84dfeb6754c8fcf24ef39))
- rscrypto: updating the Blake3 tuning ([4b85dbb](https://github.com/loadingalias/rscrypto/commit/4b85dbb33dc9ade156f1f21d38965a428c81e9d8))
- rscrypto: updating the GHA shas and updating the codebase's tooling. ([ff135a8](https://github.com/loadingalias/rscrypto/commit/ff135a81ca881655c9aa89b097c04868d8e86cd4))
- rscrypto: fixing the IBM caches and removing the unnecessary unsafe code in the x86-64 code. ([0cbcf39](https://github.com/loadingalias/rscrypto/commit/0cbcf39b1c5bade96720819f02db26e6c4be2e2d))
- rscrypto: fixing the rust toolchain for the s390x detection via the std lib on nightly. Removing the P9 in favor of P10/s390x being enough coverage. Fixing the types issue for P10 compilation. ([59c83a1](https://github.com/loadingalias/rscrypto/commit/59c83a13024d80d456b39cb36d0998c71f085d20))
- rscrypto: fixing the tuning ([e08541b](https://github.com/loadingalias/rscrypto/commit/e08541b70bab22e0f5e0ec639b6c872488cd5ef6))
- rscrypto: fixing again ([7f8c21a](https://github.com/loadingalias/rscrypto/commit/7f8c21acbc8d97f032f6c51d2f994dc9c621e66d))
- rscrypto: major infrastructure updates to esure the codebase can handle scaling and improvements over time. ([f8a993e](https://github.com/loadingalias/rscrypto/commit/f8a993eaef79cddd6dfbab966b77e7e5fc40c3ef))
- rscrypto: updating the dispatch, tuning, scripts/justfile. ([f00bbdb](https://github.com/loadingalias/rscrypto/commit/f00bbdb6cd3bc4b8fbbe033bbca9db575b665f70))
- rscrypto: improved the global detection and tuning systems. ([e298823](https://github.com/loadingalias/rscrypto/commit/e298823b7e9b2a582d7364b0f6a0f81872cda142))
- rscrypto: tuning improvements ([6fc7931](https://github.com/loadingalias/rscrypto/commit/6fc79317d4c058e758b99e0ce6509e9a9d9bf6aa))
- rscrypto: fixing tuning ([80ebf3b](https://github.com/loadingalias/rscrypto/commit/80ebf3b759d11649be97ec315b23baab0c47f254))
- rscrypto: swapping tuning ([1b5b2c7](https://github.com/loadingalias/rscrypto/commit/1b5b2c7ade0cb3b673b998a55ce7fcf27fcc72f3))
- rscrypto: hashes: make blake3 parallel policy truly tuned and remove legacy dispatch/streaming overhead ([54673f5](https://github.com/loadingalias/rscrypto/commit/54673f5f7f9bf6acb03d5a9f985b11f5543610d6))
- rscrypto: blake3/aarch64: optimize tails and keep asm chunk-compress hot on unaligned input ([dd6730e](https://github.com/loadingalias/rscrypto/commit/dd6730e9787874013d16d4d2802d79fa9935387a))
- rscrypto: hashes/platform/backend/tune: unify BLAKE3 dispatch+policy, tighten SIMD paths, and harden ARM64 detection ([2a6d906](https://github.com/loadingalias/rscrypto/commit/2a6d9061a56b1b8eb7bc3e27b48ddd58eb1215f7))
- rscrypto: fallback to NEON when alignment isn't assured for ASM ([44d6b14](https://github.com/loadingalias/rscrypto/commit/44d6b1494b3ac081e5d3629c3bbbe7991a41e4e7))
- rscrypto: blake3 cleanup and perf wins ([2ee7ef6](https://github.com/loadingalias/rscrypto/commit/2ee7ef67648ca04d30664f9459d2e9d1afa71699))
- rscrypto: blake3: major performance updates to the MacOS aarch64 and general NEON paths. Added 'rayon' dep to parallelize the Blake3 multi-core run for now - a single, well audited dep isn't going to kill us in the v1. In the future, we'll look to improve on it, but for now - it's got to be. ([b71e9ff](https://github.com/loadingalias/rscrypto/commit/b71e9ff5df6a2c719faa71a157b74d09dd51a0d8))
- rscrypto: fixing the aarch64 fast paths and adding the keyed/derive streaming tiny-size fast path for x86-64. ([d7d3abb](https://github.com/loadingalias/rscrypto/commit/d7d3abb675dccda71571c99b543a75b8071c980c))
- rscrypto: fixing the small inputs for aarch64 Blake3 ([39d3bc8](https://github.com/loadingalias/rscrypto/commit/39d3bc83abd281efc24e68cf91acb19c4cbdaa78))
- rscrypto: fixing the Blake3 streaming vs streaming benches ([f73682b](https://github.com/loadingalias/rscrypto/commit/f73682b29a8eff4e9857987f65692b8ad0143ce1))
- rscrypto: Blake3 XOF constructor for output-size-aware w/ kernel storage. ([5c02d5d](https://github.com/loadingalias/rscrypto/commit/5c02d5d788f893937846d85ac33e19b8bae53a09))
- rscrypto: cleaning up the feature flags and removing the tuning engine from prod builds (dev-only). Added the std::io UX/DX helpers for the hashes and checksums - extensible for the future work, as well. ([eed0a30](https://github.com/loadingalias/rscrypto/commit/eed0a3066bbb3da201c7824934cfd9a2e3c3c587))
- rscrypto: fixing the compressor block and avx512 XOF asm path. ([eb6bd0c](https://github.com/loadingalias/rscrypto/commit/eb6bd0cc4002fc23c2e14e1e96a501361ea3e8ac))
- rscrypto: asm improvements for the Blake3 on aarch64 ([258c7cc](https://github.com/loadingalias/rscrypto/commit/258c7ccbf82f5da40e372fd4107f7b10f57b1f50))
- rscrypto: added a dedicated global_asm! for aarch64 kernels (root + cv) to close the len == 1024 oneshot gaps on aarch64. ([795be60](https://github.com/loadingalias/rscrypto/commit/795be60dd55e2b97dc142ef986ab4897066d492c))
- rscrypto: blake3 updates and fixes + MacOS tuning apply ([7299b4d](https://github.com/loadingalias/rscrypto/commit/7299b4d65d3c968f48096e8035df51a716c76562))
- rscrypto: tuning updates ([4eb5288](https://github.com/loadingalias/rscrypto/commit/4eb52884eddf75dcdf5da1f5170e3a363e4a74cb))
- rcrypto: updating Blake3 ([57780e7](https://github.com/loadingalias/rscrypto/commit/57780e72a9f6d2fc36d11148c24ac77bb0524321))
- rscrypto: work on Blake3 ([42bb3e8](https://github.com/loadingalias/rscrypto/commit/42bb3e8c5efecb3662020712cbdd6813eeee384e))
- rscrypto: applying tuning results ([a9b42a7](https://github.com/loadingalias/rscrypto/commit/a9b42a7e6c4cce5b0c5038b5016c69c520d8a0f9))
- rscrypto: tuning failures in bench ([a6db6a7](https://github.com/loadingalias/rscrypto/commit/a6db6a7e945a874a85e3740362132695c7d1a13a))
- rscrypto: fixing tuning and working on the Blake3 x86-64 ([45a314f](https://github.com/loadingalias/rscrypto/commit/45a314f918c6493e55f4802302c3ed47b816f9fb))
- rscrypto: tuning work for Linux/Windows ([aa0e4ea](https://github.com/loadingalias/rscrypto/commit/aa0e4ea46617e3595427de68f73ad6939f602c40))
- rscrypto: extending the asm for Blake3; regen script in place. massive tuning update and efficiency update ([170babe](https://github.com/loadingalias/rscrypto/commit/170babe1b567a00c0a8b07057f37ee0ebc1c3c00))
- rscrypto: tune apply: per-size-class winners, cross-arch stream mapping, and self-check; some cleaning and unification; implementing the s390x && risc-v runtime detection ([280e22c](https://github.com/loadingalias/rscrypto/commit/280e22c25eb386be0987e36dc2e382a79fda1fac))
- rscrypto: fixing the blake3 tuning w/ the 2D approach and improved the tuning globally for the differences between checksum/hashes. ([d024b64](https://github.com/loadingalias/rscrypto/commit/d024b64c00d549e5c7a07bce49e87af25d9b2c66))
- rscrypto: fixing the tuning engine for Blake3 ([48c0560](https://github.com/loadingalias/rscrypto/commit/48c0560f364e65c5c943e54d58cb7f9c83422a54))
- rscrypto: tuning adjustments ([c63b248](https://github.com/loadingalias/rscrypto/commit/c63b248ce3af863a44a0739bd1def6c62995718f))
- rscrypto: fixing the gating for AVX512 ([afdce09](https://github.com/loadingalias/rscrypto/commit/afdce09b57ea88a35dd615ca6319e932914c3ce2))
- rscrypto: fixing the parent folding on AVX512 ([6d9f3f1](https://github.com/loadingalias/rscrypto/commit/6d9f3f1db4553965454ba866aaf9dd28e090e068))
- rscrypto: fixed the ASM gating where AVX512_READY was too strict. ([71d52dc](https://github.com/loadingalias/rscrypto/commit/71d52dc9194a406ce4eabb8b054c774c4756cc10))
- rscrypto: namespaced the rodata symbols to avoid inlining a single blob ([07295d2](https://github.com/loadingalias/rscrypto/commit/07295d2e9e07aec907dc5936436c9019c74dd7f0))
- rscrypto: adding the asm for Blake3 ([94c9d42](https://github.com/loadingalias/rscrypto/commit/94c9d42f4c773ec766796bf9c44955ad45915483))
- rscrypto: replaced the per-block compressor path for Blake3 ([a3e1194](https://github.com/loadingalias/rscrypto/commit/a3e1194e8b0a75d0765e0e435029fca05945daf5))
- rscrypto: blake3 fixes ([d0ef134](https://github.com/loadingalias/rscrypto/commit/d0ef134ac3f55d4c201cf6116e4f974672979051))
- rscrypto: eliminated the SIMD cliffs and fixed x86_64 dispatch defaults ([c41a1ce](https://github.com/loadingalias/rscrypto/commit/c41a1ce9a4c5da14fe2d60c7b5dbf20d69155469))
- rscrypto: updating the avx512 impl for Blake3 ([4512301](https://github.com/loadingalias/rscrypto/commit/4512301df1da8acd04deb2cf555c535242d8e763))
- rscrypto: x86-64 updates ([262a6c5](https://github.com/loadingalias/rscrypto/commit/262a6c55bc74a98fcedf9095723077aaf3c4bc0e))
- rscrypto: wiring the SSE4.1 SIMD to Blake3 dispatches ([ce31c7c](https://github.com/loadingalias/rscrypto/commit/ce31c7c484e5a478ef472e82b2c8872821b67b94))
- rscrypto: updating the sse4.1 blake3 ([029361a](https://github.com/loadingalias/rscrypto/commit/029361a4fff785a0a8883666550b039e6eda5e38))
- rscrypto: fixing clippy surrounding Blake3 updates ([aaab2e0](https://github.com/loadingalias/rscrypto/commit/aaab2e01e996c5d23f8e14e8e54d726d436a6077))
- rscrypto: working through the blake3 perf optimizations finally. ([32254e1](https://github.com/loadingalias/rscrypto/commit/32254e18a85e433ae9a43733f45da746c710c99d))
- rscrypto: cleaning, streamlining, and preparing the codebase (checksums, hashes/crypto, and hashes/fast) for the SIMD/HW instructions/accel work. Added official test vectors for all hashes and deterministic testing for all algys ([db29973](https://github.com/loadingalias/rscrypto/commit/db299736d852884a0c901fd7b25fe3a3228d0a0c))
- rscrypto: adding the baseline hashes/crypto algys and hashes/fast algys; fuzzing and deterministic testing ([bce02ec](https://github.com/loadingalias/rscrypto/commit/bce02ec6e6e0b255fce1ee9c1c350c8e894dd080))
- rscrypto: fixing clippy issues ([095cdd1](https://github.com/loadingalias/rscrypto/commit/095cdd12d2c01e9cdd3ebd53ad1a2f9905ebe69a))
- rscrypto: standing up the first version of the crypto-side hashes - pre-SIMD/HW instructions ([d1da75c](https://github.com/loadingalias/rscrypto/commit/d1da75c482c9be3946e451081e6c0328bb6193ea))
- rscrypto: adding the vectored CRC APIs and fuzz-target for it. Ran tuning and updated the codebase. ([314ff77](https://github.com/loadingalias/rscrypto/commit/314ff7776eb7e6e566b08b630f7619695b573781))
- rscrypto: adding the LICENSES; cleaning the codebase up after reverting to a monorepo. ([a428e14](https://github.com/loadingalias/rscrypto/commit/a428e14a5b2fc20883fc6e9416c9128d34eb4b27))
- rscrypto: update to bust the cache/bin again ([e9ed114](https://github.com/loadingalias/rscrypto/commit/e9ed11438b2c348de1c4fc7d56c268ce5b083c10))
- rscrypto: tuning ([b62a733](https://github.com/loadingalias/rscrypto/commit/b62a73395d5f65a133543206baa5efedcf7c1eae))
- rscrypto: cleaning ([3fd4b6e](https://github.com/loadingalias/rscrypto/commit/3fd4b6e8ea2a7129a2cdac62854048cdd849dc10))
- rscrypto: reducing overhead ([81dd7ec](https://github.com/loadingalias/rscrypto/commit/81dd7ec05a9ad79b7aaa6bbf4fe0d01966b6f4bb))
- rscrypto: fixing the off-by-one error in the double-unrolled loops ([7f73666](https://github.com/loadingalias/rscrypto/commit/7f736668b9758b9896f30a4e9f2c2e6eaf5bb839))
- rscrypto: improving the gen scripts and tuning caps safety. ([e3d7efa](https://github.com/loadingalias/rscrypto/commit/e3d7efa396cbc0449bcfde9f5da596f60d3778d7))
- rscrypto: adding the double-unroll and prefetching to the kernels it fits. ([0d08dec](https://github.com/loadingalias/rscrypto/commit/0d08dec8a346539edca9448cefb3dc7a103b9271))
- rscrypto: updating the tuned defaults via dispatch now that we've removed the tuned_defaults overhead and run all kernels/buffers ([5cafd14](https://github.com/loadingalias/rscrypto/commit/5cafd14d9657f5ba3f83d95149290bd876e25426))
- rscrypto: updating the codebase via removal of the old dispatch overhead and solving some tuning issues. ([702c440](https://github.com/loadingalias/rscrypto/commit/702c4407cb697c739478f86aaa6d50fd453a52af))
- rscrypto: fixing the unused issue for x86-64; gating the extern crate alloc. ([2fa87bb](https://github.com/loadingalias/rscrypto/commit/2fa87bbf64a481f9c1b8f5567f4453c6c57804bb))
- rscrypto: fixing the tests ([88ec68c](https://github.com/loadingalias/rscrypto/commit/88ec68c5a8aaa900d7ce9cfcd5ee919b23c39f63))
- rscrypto: tuning ([0938d5e](https://github.com/loadingalias/rscrypto/commit/0938d5e1b49873484193ef6fe62e310679a32fab))
- rscrypto: refactor: pre-release cleanup for v0.1.0 - De-macro CRC-64 types for better auditability Replace define_crc64_type! macro with explicit implementations matching the CRC-32 pattern - Fix repository URLs in CONTRIBUTING.md - Document tuning coverage in README.md - Add platform coverage matrix showing measured vs inferred presets and list hardware we need contributions for - Remove speculative flag from Tune struct. The field added complexity without practical benefit; tuning docs now indicate extrapolated values in comments instead ([f89284d](https://github.com/loadingalias/rscrypto/commit/f89284db0f44f71fe3eae5df4b1c50193bf7f28b))
- rscrypto: fixing the tuning engine to use the KernelSet and update the existing tables in dispatch.rs ([ce9b4a5](https://github.com/loadingalias/rscrypto/commit/ce9b4a51e844f40d2f8187d929e1576ed6674195))
- rscrypto: improved performance everywhere via an architectural update. dropped the policy/runtime code for the determinism of compile-time - based on benches. ([89a5dcf](https://github.com/loadingalias/rscrypto/commit/89a5dcfbf7a4969623987f115446a052f0b5e1c7))
- rscrypto: tuning ([179c144](https://github.com/loadingalias/rscrypto/commit/179c1443ceece7b81ce4dae8f006803a292f5935))
- rscrypto: improving the crc32 code and improving the bench runtime speed ([c077292](https://github.com/loadingalias/rscrypto/commit/c07729223fc61c0a83d6cc2e68d5b8b12f321c28))
- rscrypto: fixing the generated tuning defaults ([b591256](https://github.com/loadingalias/rscrypto/commit/b591256276c99b90e2d996757213dd441dfd2fe2))
- rscrypto: added the diagnostics for kernel selection to be certain we know what's being run and why. ([f7ab9c8](https://github.com/loadingalias/rscrypto/commit/f7ab9c8c2f80ad3e0cb3e72c72a53d1e040b41d2))
- rscrypto: pushing the tuned updates ([67ee55b](https://github.com/loadingalias/rscrypto/commit/67ee55be1e7db95ef2fdf2b4361d5efd13af30a9))
- rscrypto: added the improvements to the comp bench and DRYed out the codebase, prepping for the hashes/aead improvements. ([0749f44](https://github.com/loadingalias/rscrypto/commit/0749f4496ab1e6799c15cd4e6442259273d50720))
- rscrypto: fix(backend,checksum): unbreak Arm EOR3 selection; remove CRC64 dispatch overhead ([ffb5b47](https://github.com/loadingalias/rscrypto/commit/ffb5b47b6d9cfb9ba8ba0dce2e0da32d4107cdb7))
- rscrypto: tune: add tunable cutoff for CRC64 small kernel. Add `small_kernel_max_bytes` threshold to CRC64 config, allowing the tuning engine to find the optimal crossover point between the small single-lane SIMD kernel and the multi-stream folding kernels. ([9d19bd4](https://github.com/loadingalias/rscrypto/commit/9d19bd4f261228df83303ded3720335b4f2c5c2c))
- rscrypto: prepping for release to OSS; fixing the dispatch issues ([1f87a1f](https://github.com/loadingalias/rscrypto/commit/1f87a1fed67e4b5cb2c640742ba6cf0e5dc31270))
- rscrypto: adding the needed CONTRIBUTING.md for the community to turn in their tuning results or tuned_presets updates to cover all the arches. ensured the doctests actually ran. ([94f9c60](https://github.com/loadingalias/rscrypto/commit/94f9c60391f82af1a9ef383f818f5bde842fd7df))
- rscrypto: added Intel tuning best guesses ([d96958f](https://github.com/loadingalias/rscrypto/commit/d96958fbbf25a8dc235b8df5ecf389e2ced10bfd))
- rscrypto: fixing the crc32 smoke test ([88732c2](https://github.com/loadingalias/rscrypto/commit/88732c204268fb1dd61631c30d8670f26fa0f555))
- rscrypto: expanded crc16citt/ibm, crc24openpgp, and the tuning system. updated the former algos w/ the risc-v, power, and s390x accelerated versions. added tests; scalability. ([25d1242](https://github.com/loadingalias/rscrypto/commit/25d12428d15ab40fd09b147ff437ab63551f6911))
- rscrypto: improving the mid-range crc32 variants on ARM64 ([2b76bb5](https://github.com/loadingalias/rscrypto/commit/2b76bb555e29b96ec3ce8e4a221d18cf1edb2c4b))
- rscrypto: updating the tuned_defaults for the systems we know. ([d0908eb](https://github.com/loadingalias/rscrypto/commit/d0908eb725cc087328f60fc261eba99d7d4e8113))
- rscrypto: tuning updates ([17478ba](https://github.com/loadingalias/rscrypto/commit/17478ba8cf1f08e1996f7eb8e42f2659c35926f4))
- rscrypto: fixing the crc32 (ieee) implementations acceleration over multi-streams ([b919fad](https://github.com/loadingalias/rscrypto/commit/b919fad82da6281dbf26edc58f1e85b27987006d))
- rscrypto: fixing the tuning stats ([92f10d2](https://github.com/loadingalias/rscrypto/commit/92f10d24cb087f3d2ffd1cf43c99385bcb2474e8))
- rscrypto: building a proper fucking tuning engine for Rust crypto libraries and it's outstanding ([d1131d5](https://github.com/loadingalias/rscrypto/commit/d1131d524d5b7da99a655f61967b2899fa5d980c))
- rscrypto: checksum: add kernel equivalence fuzzing for CRC16/CRC24/CRC32 - Extends the CRC64 kernel_test pattern to all checksum variants, ensuring all SIMD backends produce identical results to the bitwise reference. ([3e18faf](https://github.com/loadingalias/rscrypto/commit/3e18fafbea1e1fddf19228900267c0ea91f31ca0))
- rscrypto: unifying the forced selection thought policy/kernels ([408e4a0](https://github.com/loadingalias/rscrypto/commit/408e4a0adcb8f5c9fd6c83742ba9f47c03dca84f))
- rscrypto: fixing the imports ([c608487](https://github.com/loadingalias/rscrypto/commit/c608487f76d35c21f1fd559cb0c094a65ed71900))
- rscrypto: backend: reduce unsafe surface in dispatch/cache subsystem - major refactor ([8513517](https://github.com/loadingalias/rscrypto/commit/8513517f92e301c3fe76ef706800d24bb1df31e4))
- rscrypto: critical safety fixes for x86 AVX/AVX-512 detection and hybrid Intel; restore aarch64 multi-stream tuning contract ([04217f1](https://github.com/loadingalias/rscrypto/commit/04217f16abc17937a0a1cc37e8192c4d985ab47f))
- rscrypto: refactored the backend/ to be much cleaner; more performant; more maintainable. updated the checksum crate to use the new architecture. rmeoved overhead. ([61b3278](https://github.com/loadingalias/rscrypto/commit/61b32782c2c817b0faecab75d8e4d93eae9b07d9))
- rscrypto: refactored the property tests into the proper, uniform, centralized structure they should have been from day one. refactored the kernels and dispatch to improve the readability and uniformity across the codebase. ([add55d1](https://github.com/loadingalias/rscrypto/commit/add55d14fb91e64864b3a4060d7969898e9b73c0))
- rscrypto: checksum: add cross-kernel equivalence fuzz target and testing infrastructure; executed the fuzzer and the miri tests, along w/ full test suite to validate the safety/soundness across the crate. all is well. gated a handful of property tests for Miri execution. ([133b61b](https://github.com/loadingalias/rscrypto/commit/133b61bcba9ecd5fe25fb893aa9e3345263b03cd))
- rscrypto: added common/proptests.rs with rigorous property-based tests for all 7 CRC variants. Tests prove two fundamental invariants against our bitwise reference: ([10ac73a](https://github.com/loadingalias/rscrypto/commit/10ac73ae31349fe29e6de24a35dce1bd0cde2ba7))
- rscrypto: improving the tuning/selection logic; it sets the tone for all other implementations in the codebase - including hashes, aead, etc. ([94fa770](https://github.com/loadingalias/rscrypto/commit/94fa770d4a8d7a654e9b68d5d12b00b2a7c358a4))
- rscrypto: fixing the combine overhead holding back the crc32c impl ([fab0489](https://github.com/loadingalias/rscrypto/commit/fab04899ca12ee31e116648303705243116703bd))
- rscrypto: tuning the checksum implementations ([773a767](https://github.com/loadingalias/rscrypto/commit/773a767387bf75babf670d3df7344a0ac0ac0d56))
- rscrypto: fix CRC32/CRC32C x86 dispatch + multistream combine; add comp-report toggle ([ea792d4](https://github.com/loadingalias/rscrypto/commit/ea792d484bff1f4f1e9fe68c6e0dcfc218a21158))
- rscrypto: scaffolded hash/ crate and blake3 module. Updated the crc bench to be sensible. ([a46f892](https://github.com/loadingalias/rscrypto/commit/a46f8928f7b3be394aea6cd90586a621a785c4fe))
- rscrypto: tuning the checksum crate for performance and efficiency ([1948c29](https://github.com/loadingalias/rscrypto/commit/1948c29e88eba28a691c36d8d18d471913321218))
- rscrypto: adding the CRC16CITT, CRC16IBM, and CRC24PGP initial impls. ([a0091b7](https://github.com/loadingalias/rscrypto/commit/a0091b7e2a22d21fdf91b799d96fb766d775cd32))
- rscrypto: alignment and parity between the CRC64 reference impls and the CRC32 impls. Checking API shapes; UX/DX; streaming. Ensuring the tests/benches are solid and preparing for the CRC16 (2) and CRC24 (pgp) impls. ([f7dabe0](https://github.com/loadingalias/rscrypto/commit/f7dabe08df47678c63def351ed3ad6d66e120fdc))
- rscrypto: checksum - add dedicated crc32 fuzz target; fuzz+miri weekly on x86_64+aarch64 ([bf6a046](https://github.com/loadingalias/rscrypto/commit/bf6a046c9efca6e0c67b5526424b62af0768fa9e))
- rscrypto: checksum/crc32 - add POWER VPMSUM, s390x VGFM, riscv64 Zbc/Zvbc backends ([8fd3d58](https://github.com/loadingalias/rscrypto/commit/8fd3d58f2650c74a51e0890d4646457a463a4c30))
- rscrypto: removing the unused return ([3a6ce64](https://github.com/loadingalias/rscrypto/commit/3a6ce64d3a786bc4abe331e4d51e876346660b45))
- rscrypto: crc32: add small-buffer + aarch64 fusion parity; add crc32-tune tooling ([a20c7b9](https://github.com/loadingalias/rscrypto/commit/a20c7b9709b5cee3dbaa69ae236e5670fffabd00))
- rscrypto: improving the aarch64 and x86-64 perf. cut tiny-update overhead; add SVE2-PMULL force tier. Cache CRC32/CRC32C dispatch params in std builds; remove per-update() config/caps checks. Fix aarch64 PMULL/PMULL+EOR3 stream slot mapping; add fusion min-size gate ([4827b87](https://github.com/loadingalias/rscrypto/commit/4827b8730ccaf117e360c54d6bbe27489f1b4717))
- rscrypto: adding fuzzing for the crc32/crc32c and cleaned crc64 bench that's too heavy. ([d478f2b](https://github.com/loadingalias/rscrypto/commit/d478f2b09ae2e05574d2e8e05194ddc70de87d2b))
- rscrypto: fixing the fold constants in the CRC32 (IEEE) and gated the AVX512 tests ([9868cc1](https://github.com/loadingalias/rscrypto/commit/9868cc16f8978ef28e6ef9ce148ff126a13bfc3b))
- rscrypto: added the per-stream kernels and wired into the dispatch. added sse4.2 stream wrappers and aarch64 crc extensions. updated the stream selection to engage for large buffers and added correctness tests for the folding constant gen + multi-stream variants ([e98cda3](https://github.com/loadingalias/rscrypto/commit/e98cda312059112cc6c0c897971e97bd3943a048))
- rscrypto: finished wiring x86-64 wiring and clamped only when the CRC32C actually runs. The audot select for PCLMUL is present. The comp bench was updated w/ crc-fast (crc-fast-rust) comparison. ([9fbe330](https://github.com/loadingalias/rscrypto/commit/9fbe3309318360f88acb9375104e8c4b1b173b05))
- rscrypto: added HWCRC impl for CRC32 and CRC32C on aarch64; updated the x86-64 impls w/ fusion tiers as well. auto-selection wired; portable slice-by-16 software integrated ([2322ea3](https://github.com/loadingalias/rscrypto/commit/2322ea347ae16d1f9bec012b5af1d362cfd50491))
- rscrypto: adding the CRC32 and CRC32C to the fold ([856c25f](https://github.com/loadingalias/rscrypto/commit/856c25f3cd3f5222cd89708a5dd764ff5c87ab77))
- rscrypto: fixing the bits/bytes mistake for folding distances in the new VPCLMUL 4x512-bit kernel ([5ef6f90](https://github.com/loadingalias/rscrypto/commit/5ef6f90df64006b01bbcf57adcea6eba94752fb2))
- rscrypto: fixing the AVX512 smoke and investigated the ARM64 Windows; no real solution, though ([f432d41](https://github.com/loadingalias/rscrypto/commit/f432d4167b06b3543977816089ca6d8d42924616))
- rscrypto: fixing the tuning engine/scripts; adding the 4x512-bit processing kernel. ([96e81fd](https://github.com/loadingalias/rscrypto/commit/96e81fd510b0a858f47b232c1355923c0333dd2d))
- rscrypto: adjusting thresholds for the Intel SPR triggers; adding the CPU print to the comp benches. ([44cf09a](https://github.com/loadingalias/rscrypto/commit/44cf09aa9c7972c321bcd78e5bd093a68bbc6001))
- rscrypto: adding the 8-way folding impl for the x86-64. ([9551be4](https://github.com/loadingalias/rscrypto/commit/9551be4dcf69f6b62adee0e9ce6c8059c8282368))
- rscrypto: made adjustments to the fuzzing infrastructure for more control/containment; improved the target-triples selection. ([2a5d6cb](https://github.com/loadingalias/rscrypto/commit/2a5d6cb57200e150bb8415016524dc82b4e372be))
- rscrypto: cleaning out the nightmare that was the CRC32 and CRC32C impls; adding crc-fast to the property testing suite; improving the testing/validation of the existing CRC64XZ/CRC64NVME before adding the 8-way fold we're missing. ([7f5b158](https://github.com/loadingalias/rscrypto/commit/7f5b158d03a930fdb7f14d58addc431c8955d91c))
- rscrypto: fixing the -1 offset (CRC32) still broken ([a5d1fac](https://github.com/loadingalias/rscrypto/commit/a5d1facea5415b6480e366f9df8158868d1d38e6))
- rscrypto: fix the CRC-32 CLMUL fold coefficient ordering (it was backwards and wasn't allowing the larger exponent to 'shift up'. ([a4635a7](https://github.com/loadingalias/rscrypto/commit/a4635a7fc5a487a19619b01529bdf498a8ba757e))
- rscrypto: fixing the CRC32 CLMUL fold coefficient exponent formula ([cfa1cd6](https://github.com/loadingalias/rscrypto/commit/cfa1cd621f200e244b292f73fdf6c74054706493))
- rscrypto:fix(crc32): correct CLMUL fold coefficient exponents ([bcf51a7](https://github.com/loadingalias/rscrypto/commit/bcf51a733515b0ea067a05db060bdbddeb40d2d1))
- rscrypto: feat(crc32): implement x86_64 VPCLMUL kernels for CRC32/CRC32C ([b236b61](https://github.com/loadingalias/rscrypto/commit/b236b615b7a1215401215857037d1baa6c38d546))
- rscrypto: fixing crc32 again ([c444098](https://github.com/loadingalias/rscrypto/commit/c44409838a12dcdcaeabb48eb6fc57ee94a2bc58))
- rscrypto: fixing the module inception ([336f3b9](https://github.com/loadingalias/rscrypto/commit/336f3b92bfd00c7cd51191276b5e1ffdaf00b724))
- rscrypto: cleaning up the architecture, crc32/crc32c, and the testing. ([77ce7a3](https://github.com/loadingalias/rscrypto/commit/77ce7a3beb06a3f79886d2596b61d6d9e588e535))
- rscrypto: fix(crc32): use correct CLMUL selectors (0x10/0x01) for CRC-32 fold_16 ([d6d189e](https://github.com/loadingalias/rscrypto/commit/d6d189e00e02a811c2fb77c1048ba78143024c70))
- rscrypto: fixing the crc32 issue ([6ebe02e](https://github.com/loadingalias/rscrypto/commit/6ebe02eca37bd00ef25bc52688bd110b8de0d6cc))
- rscrypto: fixing the fold_8 w/ fold_width and updating the Crc32ClmulConstants for CRC32/CRC32C. ([1baa646](https://github.com/loadingalias/rscrypto/commit/1baa646fc236326e24331dec2db3d1d87f1949e7))
- rscrypto: fixing the crc32/crc32c algorithms ([71195ab](https://github.com/loadingalias/rscrypto/commit/71195ab911eb3a57e06887170ad5329088eba132))
- rscrypto: fixing the CRC32/CRC32C mu tests on Linux/Windows x86-64. ([f2e5dc9](https://github.com/loadingalias/rscrypto/commit/f2e5dc9994bc5be7bbcd674d64726a4e106893f5))
- rscrypto: crc32: fix Barrett reduction CLMUL imm8 operands in x86_64 PCLMUL ([efb0c0b](https://github.com/loadingalias/rscrypto/commit/efb0c0b8f0d6479891dcf70a9c425b375ced0e1d))
- rscrypto: updated the GHA SHAs and pinning ([5aff4a4](https://github.com/loadingalias/rscrypto/commit/5aff4a41b43f321e4ba448acfbab48a480cd35c8))
- rscrypto: crc32: add 7-way PCLMUL kernel, completing x86_64 PCLMUL set ([d620d56](https://github.com/loadingalias/rscrypto/commit/d620d567185925d883e59e4d7d85bbc002f9d0d2))
- rscrypto: added powerpc VPMSUM; s390x VGFM 4-way; riscv ZVBC vector, ZBC scalar; removed the 'loongarch' and planned to update w/ Chobra. CRC64/xz-nvme is getting closer to the 'reference' impl we're aiming for ([1303e1f](https://github.com/loadingalias/rscrypto/commit/1303e1f16c4339d4ae71aa5b8845754ecb0acf4f))
- rscrypto: added powerpc64; updated target-triples and zig-cc scripts ([6e0ce61](https://github.com/loadingalias/rscrypto/commit/6e0ce6162119286fc58e24ca565e96033a4d5e2e))
- rscrypto: bench and tune refinements; working on the tuning scripts. ([ebfc373](https://github.com/loadingalias/rscrypto/commit/ebfc373ad4031b4008d4935b9661078fec99e9e9))
- rscrypto: added the EO3 (XOR) and multi-stream update to the aarch impl; added VPTERNLOGD impl for the x86-64. ([a7d54c1](https://github.com/loadingalias/rscrypto/commit/a7d54c139c1ee7b47e2cd1fd012e6d2dd8276df4))
- rscrypto: added the EOR3 kernel to automatically run on any ARMv8 CPU w/ SHA3 extensions for buffers larger than 128 bytes. ([fe2127b](https://github.com/loadingalias/rscrypto/commit/fe2127b646ab7fa1b9e50e2a0f98a84f308aa77c))
- rscrypto: added 3-way fold to the arm64 arches ([7f43652](https://github.com/loadingalias/rscrypto/commit/7f43652485a489bad1aa68902ae74c66aee8fd99))
- rscrypto: fmt; fuzz updates ([23584ea](https://github.com/loadingalias/rscrypto/commit/23584ea8958a9250774293f3c016e049f3c0fb33))
- rscrypto: more x86-64 fixes. ([5d7784d](https://github.com/loadingalias/rscrypto/commit/5d7784daa1216e7668cbfe105840ae6a8d98f9d4))
- rscrypto: fix: Miri failure & test-fuzz.sh script fix. ([a50b0ae](https://github.com/loadingalias/rscrypto/commit/a50b0aef057520872e5ce9d27fa4c31b76c6efa9))
- rscrypto: fix: replaced the manual 'caps = caps| x w/ idomatic caps |= x compound assignment operator ([19e1483](https://github.com/loadingalias/rscrypto/commit/19e1483addb5bd185e8af20e4500ceba0d4ce7df))
- rscrypto: refactor is required for us to build anything worth a shit; checksum and hashes removed; added the callback macro w/o pulling in procmacro crate ([4381375](https://github.com/loadingalias/rscrypto/commit/438137531ccf3e8a9bed371d2fe417c808ad7c70))
- rscrypto: backend/platform dispatch work; updated the 'indexing_slicing' lint. ([1cc2adc](https://github.com/loadingalias/rscrypto/commit/1cc2adcbda01eee4d9fb2d439494062a08831409))
- rscrypto: fix: no_std sentinel cfg issues w/ 64-bit atomics ([8922f46](https://github.com/loadingalias/rscrypto/commit/8922f46e2856e395a22dde83422f9aef9c8a8cf7))
- rscrypto: fix: lints/cfg issues ([ae97e0d](https://github.com/loadingalias/rscrypto/commit/ae97e0d816ad9b8183dda27d0a34187edd619805))
- rscrypto: fixed the Miri cfg issues; fixed the runtime detection && PCLMULQDQ enabled in benches ([f7ef78c](https://github.com/loadingalias/rscrypto/commit/f7ef78cd3726d16d2e6655231ff8bcf98734b243))
- rscrypto: fixing Miri stupidity and the cpu-native ([1532ecb](https://github.com/loadingalias/rscrypto/commit/1532ecb52bf7ba8b555ee9609834e82a415ac15c))
- rscrypto: fixing the Barrett reduction order; it was backwards. ([1f4b4ab](https://github.com/loadingalias/rscrypto/commit/1f4b4ab5fbc43a7bd46085567874a5defca127e9))
- rscrypto: added new no_std targets; removed the 'std' gate because it's just not needed and then added hand-rolled errors ([51283a0](https://github.com/loadingalias/rscrypto/commit/51283a05f6f19dfb0aaff944eea48e3dfec89fa5))
- rscrypto: initial commit ([3d06ff9](https://github.com/loadingalias/rscrypto/commit/3d06ff975c0baaed6b2067df041b11266bca696b))

### ⚡ Performance

- **ed25519**: eliminate IFMA overflow corrections in verify hot path ([6434ebf](https://github.com/loadingalias/rscrypto/commit/6434ebf72c5323c7f197b90b7b38425abd1a3f39))
- **aead**: fuse GCM-SIV + AEGIS paths, add wide POLYVAL for ARM/POWER/s390x ([4423c21](https://github.com/loadingalias/rscrypto/commit/4423c213546f1e92dcc91c123bea27d44b4e0caf))
- **aead**: fuse AEGIS-256 init/aad/encrypt/finalize into single target_feature scope ([7534fd1](https://github.com/loadingalias/rscrypto/commit/7534fd1cd0a2050f21a405162e1afb66bc9d0574))
- **auth**: asymmetric IFMA mul eliminates reduce in double ([7c741f4](https://github.com/loadingalias/rscrypto/commit/7c741f44bf5a7d9fc88b4490b0ea8f79df20989e))
- close 4 acceleration gaps (KECCAK-2/4, SHA-2, IFMA) ([aa31440](https://github.com/loadingalias/rscrypto/commit/aa3144098e9c8ebb27cf1e41304c8a145fa6b63b))
- **auth**: eliminate reduce in IFMA double + static basepoint table ([df53f0b](https://github.com/loadingalias/rscrypto/commit/df53f0bb6d1e0b3e6e8b563abeae6f9db74e1784))
- **auth**: route Ed25519 verify to AVX2 — IFMA is structurally slower ([380005b](https://github.com/loadingalias/rscrypto/commit/380005bebbfb8d6f695d27a6eb1749b143dae5b9))
- rapidhash native-endian reads, precomputed seed; SHA-2 volatile K, aarch64 compact loop ([0034627](https://github.com/loadingalias/rscrypto/commit/0034627c60dd55a1bd98a1e65be7e7b9b07a5184))
- CRC32 aarch64 dispatch bypass, SHA-3 sponge output extraction; XXH3 small-input codegen overhaul — cold dispatch + typed mix16_b ([09f0dc2](https://github.com/loadingalias/rscrypto/commit/09f0dc2f44b055c1fb88ca5a97713415cd996536))
- SHA-512 single-block rotation schedule + vector K addition ([a291d28](https://github.com/loadingalias/rscrypto/commit/a291d28a7fcdb6a8538d09ceb7c23cc5c61fbed0))
- SHA-512 Zen5 dispatch fix, Keccak θ rewrite, RapidHash codegen tune ([8a23f40](https://github.com/loadingalias/rscrypto/commit/8a23f40b5ad8313de53a80dc169ed0a2d575a3c8))
- RapidHashFast inner core, HKDF midstate cache, Ed25519 field/point optimizations RapidHash: - RapidHashFast64/128 now uses a dedicated inner-algorithm core instead of V3-no-avalanche. Size-tuned dispatch: 3-stream (49-400B), 7-stream (>400B), cold-path separation for codegen quality. Oracle: rapidhash::fast::RapidHasher. - RapidHash64/128 (standard V3) unchanged. Auth: - HKDF-SHA256: cache HmacSha256 keyed with PRK at extract time. expand() now resets (1 memcpy) instead of re-creating (2 SHA-256 compressions) per chunk. - Ed25519 field: dedicated squaring — 15 wide muls vs 25 (40% fewer). - Ed25519 point: dedicated dbl-2008-hwcd doubling — 4 sq + 4 mul, no D2 multiply. - Ed25519 point: precomputed 16-entry basepoint table with 4-bit windowed scalar mul — adds drop from ~128 to ~60. - Ed25519 verify: Straus/Shamir interleaved [s]B + [-h]A in one 256-bit scan, halving doublings from 512 to 256. ([89dbfc2](https://github.com/loadingalias/rscrypto/commit/89dbfc2c29dd27feb37736e155f2d57996560953))
- bypass dispatch overhead for small fast-hash inputs ([e12085c](https://github.com/loadingalias/rscrypto/commit/e12085c77afc42cceb70d63102a3c1a2ee7ea95a))
- cascade AVX-512 sub-degree tails to AVX2 for BLAKE3 hash_many and parent compression ([17f47d6](https://github.com/loadingalias/rscrypto/commit/17f47d6a52df857a03bce7a5473965f70b962d66))
- fix BLAKE3 XOF ~250ns Drop overhead, upgrade zeroize to word-sized writes feat: add SHA-NI/SHA2 CE hardware acceleration for SHA-256/SHA-224 ([9f76def](https://github.com/loadingalias/rscrypto/commit/9f76defed3d793386ae9d058df3bdd7e9a08945d))
- extend direct-assembly compress to update_general() for 128B-512B streaming ([c509ce3](https://github.com/loadingalias/rscrypto/commit/c509ce31b948e558b513a5191fdb15d5ac9770e3))
- flatten BLAKE3 streaming compress call chain, eliminate overflow branch ([f7a551a](https://github.com/loadingalias/rscrypto/commit/f7a551ab14a8f9e1bdfe6006b75b20be21bbb427))
- remove pending_chunk_cv gate from BLAKE3 streaming hot path ([b168ad0](https://github.com/loadingalias/rscrypto/commit/b168ad0f3ac24f60b4c1531e15c918dd5d7ca4ae))
- optimize BLAKE3 streaming control path for sub-chunk updates ([331bac3](https://github.com/loadingalias/rscrypto/commit/331bac3b35106b94c3682b1c5dee0a97f4f53d61))
- add XOF fast path and remove hot-path cold/inline barriers; ([76aa96b](https://github.com/loadingalias/rscrypto/commit/76aa96b791869dc774ec647b5dd565f875e78a65))
### 💄 Styling

- rustfmt ([1c28ea2](https://github.com/loadingalias/rscrypto/commit/1c28ea2c1142013360ea446ad3bc5a6c04c29543))

All notable changes to rscrypto will be documented in this file.
