# Secret lifecycle

`rscrypto` clears its named secret owners and its explicit secret temporaries on success, failure,
early return, reuse, and drop.
The shared cleanup functions overwrite the full range and use a compiler fence.
On x86-64, AArch64, Arm, RISC-V, POWER64 and IBM Z, they fill the range with zero bytes.
An empty assembly block takes the start pointer and permits reads of memory.
The compiler must keep the writes because the block can observe them.
Miri and other targets use volatile stores. The clear depends only on the public address and length.

## Scope

The claim covers:

- arrays that the crate owns;
- initialized heap storage;
- reusable scratch;
- parser and generator staging;
- finalized keyed-hash snapshots;
- expanded key state.

The claim does not cover:

- input that the caller owns;
- ordinary bytes after an explicit export;
- register or spill copies that the compiler makes;
- swapped pages and crash dumps;
- hardware-backed storage.

## Cleanup boundaries

Keyed BLAKE3 batches clear the decoded key on drop. Derive-key batches borrow the context key.
Both clear temporary digests. The AVX-512 path also clears the padded final blocks of each group of sixteen inputs.
The [batch inventory](secret-ownership.md#blake3-mixed-batches) describes these buffers.
In keyed and derive-key modes, `merge_level` clears the child and parent slots it uses.
These guards cover normal return and ordinary unwinding after population.

In keyed and derive-key modes, each BLAKE3 kernel clears the arrays that it fills, once, before it returns.
They hold decoded message words, padded blocks, and chaining values. The AVX2 assembly clears its stack frame.
The other BLAKE3 assembly stores no input, key, or chaining value on the stack.
Construction, `reset`, and tree merges write keys and chaining values in place.
[BLAKE3 kernel scratch](secret-ownership.md#blake3-kernel-scratch) lists the owners.

BLAKE3 does not overwrite its dead stack. This claim excludes:

- message words, keys, and chaining values that the compiler spills from scalar and vector registers;
- the stack copy that remains when a caller moves a hasher, a subtree, or a chaining value;
- kernel arrays after an unwind, which only a broken internal invariant can cause.

On AArch64, `with_data_independent_timing` passes the result of each scope through a compiler
barrier, so the result gets its own stack slot inside the call. The scope reads the result into its
return place, then clears the slot before it restores DIT. ML-KEM key
generation, preparation, encapsulation, and decapsulation, X-Wing encapsulation, and the HPKE
`*_in`, single-shot `seal`, and single-shot `open` forms write their results in place, so their
scopes return no secret and the slot costs no stack. A by-value result, such as the context of the
by-value HPKE `setup`, still passes through the slot, and its return place is the moved owner. The
residue boards have no DIT, so no residue run measures this path.

The Bao decoder clears its fixed input buffer on returned errors and on drop.
A caught reader panic permanently disables decoding; the buffer is cleared
when the decoder drops. No claim covers the underlying reader or bytes already
returned to the caller. Abort and double-panic exits do not guarantee cleanup.

The BLAKE3 buffered reader methods clear every initialized byte of their owned
stack and heap input storage before release on success, I/O error, and panic
unwinding. Storage is zeroed only as reads need it, so the clear covers the bytes
passed to readers and the heap alignment padding. The heap allocation is
reserved before it holds input and never reallocates; alignment uses a borrowed
slice within it. An abort does not run destructors. This buffer contract does not
extend cleanup claims to the caller's reader, operating-system caches, or
compiler-created copies.

The Linux AArch64 plain parallel reader clears its named 64-byte `ParentBlock`
on normal return and unwinding after construction. A review of the native code
found the clears and fences of this owner, and of the fixed input
allocation that preceded the current reader storage. The current storage clears
through the same `ct::zeroize` and has no separate machine-code review.
The return copy and the plain arrays of the recursion remain outside that scope.
Keyed and derive-key readers do not use this path.

The BLAKE3 SIMD128 backend clears its named vector, tail, and output scratch in keyed
and derive-key modes. It wipes a block's padding only when the block received input.

The BLAKE3 partial-chunk forest clears its populated leaf, parent and frontier
scratch on normal return and unwinding in keyed and derive-key modes. Its NEON lane
worker clears named vector working storage in every mode. Abort exits and the AVX-512
lane workers' register and spill copies remain outside this claim.

| Owner or operation | When cleanup happens |
| --- | --- |
| Typed keys, private keys, and shared secrets | On concrete or nested `Drop`. A consuming export clears the source, or moves responsibility to the caller explicitly. |
| AEAD, header protection, and the QUIC-LB cipher | Context drop clears the retained keys. Operation-local schedules, authentication state, and materialized cipher output are cleared after use. A failed open clears the unauthenticated plaintext; a failed segmented open zeroes every segment. The QUIC-LB Feistel halves clear after each operation. On AES-NI and AES-CE, each pass block stays in registers. Other backends run the passes in an out-of-line worker that clears its in-memory pass block, and then overwrite the worker's dead stack (2 KiB) to remove compiler spills. The server ID that decryption returns belongs to the caller. |
| `ChaCha20Poly1305SealingKey` | Construction moves the key into one AEAD context. Dropping the context clears the key. The nonce counter and process origin are public data. |
| Poly1305 | The shared arithmetic owner clears its clamped key, accumulator, and additive pad on drop. The standalone authenticator's arithmetic owner does the same, and the authenticator also clears its partial-block buffer. On 64-bit targets its one-shot path builds the final fragment in registers instead of a stack copy. Its bulk kernels derive key powers on each call and clear their named stack copies of the powers and of the multi-chain scalar accumulators before returning. Each AEAD kernel state clears every key-derived value that it stores when it drops: the shared state clears `r`, the accumulator, and the pad; the NEON and RVV states clear the four key powers; the AVX2 state clears its R¹ and R² multipliers and the four-lane accumulator with its spaced powers; and the AVX-512 IFMA state clears its eight powers, its scalar state, and the pad. The kernel state of one AEAD message is built in the frame that selects the kernel and finishes there in place, so no Rust move copies it to another frame. No vector backend clears key powers held only in vector registers or compiler spill slots. |
| HMAC, HKDF, KMAC, PBKDF2, and keyed BLAKE2/BLAKE3 | Finalization copies, keyed prefixes, work buffers, emitted blocks, and replaced state are cleared after their last use. HKDF state clears its PRK and HMAC prefixes on drop, whether `new`, `extract`, or `from_prk` built it. Extract writes the HMAC tag into a cleared PRK copy, and the compression function sees only cleared scratch; the state is built from plain values. |
| SipHash | `SipHashKey` clears its key bytes on drop, and `SipRandomState` its keyed starting words. `SipHash13` and `SipHash24` hashers hold key-derived state for one hash and do not clear it. |
| `ChaCha20Rng` | See [ChaCha20 generator](#chacha20-generator). |
| ECDSA, P-256 ECDH, P-384 ECDH, ML-KEM, and RSA private work | Secret scalars, digests, limbs, encoded messages, inverse state, and initialized scratch are cleared on every return path. See the notes below. |
| X-Wing and HPKE private work | See [X-Wing](#x-wing) and [HPKE](#hpke). |
| Ed25519 and X25519 private work | Secret owners and staging are cleared; arithmetic temporaries have a narrower boundary. See [Ed25519 and X25519](#ed25519-and-x25519). |
| ECDSA and Ed25519 key encodings | See [ECDSA and Ed25519 key encodings](#ecdsa-and-ed25519-key-encodings). |
| ML-DSA private work | See [ML-DSA](#ml-dsa). |
| Composite ML-DSA private work | See [Composite ML-DSA](#composite-ml-dsa). |
| SLH-DSA private work | See [SLH-DSA](#slh-dsa). |
| Argon2 and scrypt | See [Argon2 and scrypt](#argon2-and-scrypt). |
| Secret parsing and generation | RAII owners cover success, parse failure, entropy failure, and early return. |
| Caller-filled secret owners, P-256 and P-384 ECDH generation, RSA key generation, and ECDSA blinding | See [Caller-filled owners](#caller-filled-owners). |

### RSA private arithmetic

- The CRT exponentiation keeps its limbs, window tables, and engine workspaces in
  `RsaPrivateScratch`, which every private operation clears before it returns.
  This includes the radix-2^52 IFMA workspace and the paired radix-2^28 NEON workspace.
- Each blinding attempt keeps its candidate factor, the factor's inverse, and a fresh inverse
  mask in `RsaPrivateScratch`. The masked inverse clears the mask and the masked product on
  every return, and the inverse on failure. A rejected candidate clears the factor and the
  inverse before the next draw. The allocating path inverts through a temporary scratch and
  clears it before it returns.
- AArch64 Montgomery reduction clears its local ten-word parameter array with
  `ct::zeroize_words` before returning. The array can hold copied CRT
  inverse words and transient reduction multipliers. Caller scratch cleanup does not own
  this stack copy. This covers both the Linux and shared non-Linux schedules.
  The Linux 16-limb path uses a register window instead of this array; caller scratch still owns
  its input and result limbs. Normalization temporarily writes the unreduced residue to the result
  limbs, then replaces it with the selected reduced value. The register and compiler-spill limits
  below also apply to this path.
- The x86-64 Montgomery product, square, and reduction kernels keep a 176-byte frame below
  the stack pointer. Its first 96 bytes hold copied multiplier limbs, the reduction
  multipliers, `n0`, and the carry words, which can be secret during private arithmetic.
  Each kernel stores zero over those words before it releases the frame. Caller scratch
  cleanup does not own this frame.
- **Not claimed:** the general-purpose and vector registers that the AArch64 and x86-64
  Montgomery, IFMA, and paired NEON kernels and the NEON and AVX2 window selection use.

### RSA signing workspace

`RsaSigningWorkspace` keeps its blinding power and inverse between signatures by design.

- A refresh draws the factor and its inverse in the workspace's `RsaPrivateScratch`, as the
  uncached path does, and copies the power and the inverse into the pair. Reuse squares the pair
  into scratch and copies it back. Every signature clears scratch before it returns.
- Every signing error zeroizes both values of the pair and resets the use count, so the next
  signature refreshes. This includes a call with another key, which signs nothing. Drop zeroizes
  both values, and the scratch clears when it drops.
- Signing sets the use count to zero when it takes the pair and restores a count only after the
  signature succeeds. A panic that unwinds after that point therefore makes the next signature
  refresh. The previous pair stays in the owner until that refresh or drop.

### RSA implicit rejection

Legacy PKCS#1 v1.5 decryption hashes the stored private exponent at the public
modulus width. Import and generation pad its encoding once and retain the CRT
coefficient at the factor width; key destruction clears both owners. Decryption
clears the exponent hash after deriving the per-ciphertext key derivation key
(KDK). SHA-256 uses its secret finalization path, which clears
the copied state and final block; the live hash states clear on drop.

Each internal HMAC call clears its padded key block, ipad, opad, and inner
digest. The implicit-rejection PRF (IRPRF) clears every returned HMAC block after
copying its required bytes. The decoder clears the KDK, the 256 candidate-length
bytes, and the alternative message (AM) on every ordinary return, including
public-length errors. AM is either an operation-local heap buffer or
`RsaPrivateScratch::blinding_power`; scratch cleanup also clears
the latter after the operation. The allocating caller clears the encoded
message and AM before freeing them, including private-operation failure.

Output selection reads both encoded and alternative messages in full and moves
the chosen suffix through a fixed sequence of shifts. It clears the remainder
of `out[..k - 11]`; bytes beyond that window remain untouched on success.
The caller owns the returned message. Public-input or private-operation errors
clear the entire output. These source-level cleanup boundaries do not establish
erasure of every compiler-created copy, register, or spill.

### ML-KEM

- A prepared decapsulation key keeps a decryption mask derived from the implicit-rejection secret.
  Both of its polynomials are cleared when the prepared key drops.
- The secret SHA-3 and SHAKE calls (G, J, and the PRF) run in an out-of-line worker.
  After the worker returns, a fixed volatile scrub clears its dead stack: 2 KiB,
  or 4 KiB after the four-lane PRF.
  `just stack-frames` checks that each linked worker fits inside its scrub on the reviewed targets.
- By-value key generation, import, and preparation leave moved-from copies in the caller's frame.
  The `*_in` constructors, including PKCS #8 import, allocate a box with the allocator that the
  caller passes and fill it in place.
  In the measured RV32 and Cortex-M runs, `generate_keypair_in`, `try_from_slice_in`, and
  `from_pkcs8_der_in` leave no copies. Residue of `try_generate_keypair_in`, `prepare_in`,
  `generate_prepared_keypair_in`, and `Seed::keypair_in` is not measured.
- The pairwise check of PKCS #8 expanded-key import encapsulates with public coins and
  decapsulates under data-independent timing. It clears both shared secrets before it returns.
  A rejected import clears every owner it built.

### X-Wing

- Key expansion writes SHAKE256 of the 32-byte key into a zeroizing 96-byte buffer through the
  scrubbed secret Keccak worker. It writes the ML-KEM-768 key and its prepared arithmetic, and the
  X25519 secret key, in place in the prepared key, and it clears the buffer on return.
- The SHA3-256 combiner hashes both component shared secrets through the same worker, directly into
  the shared-secret owner.
- Encapsulation draws its 64 random bytes into a zeroizing buffer. It copies the X25519 ephemeral
  secret key into place in its owner. The ephemeral key and both component shared secrets clear on drop.
- `prepare_in` expands the key directly into the caller's allocation. Key generation,
  `encapsulation_key`, and `Kem::decapsulate` expand it in their own frame and clear it on drop, so
  no moved-from copy exists. `prepare` returns the prepared key by value, which can leave a moved-from
  copy in the caller's frame.
- Encapsulation and decapsulation write the X25519 output, the ML-KEM shared secret and ciphertext,
  and the combiner output in place, so no moved owner holds them inside the call. They return the shared secret by value, which leaves
  moved-from copies of it in the caller's frame. HPKE calls the in-place forms directly.
  See [the residue results](#optimized-evidence).
- A rejected small-order X25519 part returns before ML-KEM encapsulation or decapsulation. Each owner
  that the call built clears on drop.

### HPKE

- Each `LabeledExtract` runs HMAC-SHA256 into an `HkdfSha256` state, which clears its PRK and HMAC
  prefix states on drop. The key schedule's `secret` state and the DHKEM `eae_prk` and `dkp_prk`
  states drop before the call returns. `psk_id_hash` and `info_hash` are public.
- The KEM writes its shared secret into a zeroizing buffer in the setup frame, which clears on return.
- The AEAD key is expanded directly into the key owner's zeroizing buffer and then into the AEAD
  context. The key owner clears on drop. The base nonce and the exporter secret are expanded into
  zeroizing buffers, and the context keeps the exporter's HKDF state: the PRK and its HMAC inner and
  outer midstates, which `HkdfSha256` clears on drop. The by-value key schedule builds the context in
  its return place. `setup_in` writes the base nonce and that state in place in the boxed context,
  with `set_prk` for the HKDF state.
- The KEM writes the encapsulation in place. The single-shot `seal` and `open` build the context
  inside their DIT scope and use it where it was built, so no by-value move of it occurs.
- DHKEM(X25519) draws its 32 random bytes into a zeroizing buffer. `DeriveKeyPair` writes the
  secret key in place in its owner, and the ephemeral key and the X25519 shared secret clear on drop.
  X-Wing `DeriveKeyPair` writes the SHAKE256 output in place in the seed owner and expands it in
  place in the prepared key.
- `setup_in` and `derive_keypair_in` build the context or the key directly in a box that the caller
  allocated. A failed `setup_in` returns before the allocation. `setup` and `derive_keypair` return
  the context or the key by value, which leaves moved-from copies in the caller's frame, as the
  by-value ML-KEM and X-Wing constructors do. See [the residue results](#optimized-evidence).
- The 12-byte base nonce is not a residue needle: the scanner matches 16-byte windows.
- A rejected small-order X25519 part returns before the key schedule. Each owner that the call
  built clears on drop. A failed `open` leaves the context unchanged.

### P-256 ECDH

- Portable P-256 ECDH uses a separate projective owner type.
  Its coordinates are cleared each time an intermediate is replaced, and when the operation returns.
- The selected AArch64 and x86-64 assembly clears secret-derived frames, saved-register spill slots,
  and volatile integer registers before it returns.
- The Windows public-point batch wrapper handles only public coordinates.
- IBM Z PCC uses one 4,096-byte stack buffer for P-256 and P-384 operations.
  Its owner clears the scalar, both output coordinates and the continuation state on return.

### P-384 ECDH

- P-384 ECDH has no register-clearing assembly.
- Each intermediate overwrites the Jacobian accumulator owner in place.
  The owner is cleared on return.
- The scalar limbs, the recoded window digits,
  and the affine shared x-coordinate are cleared before return.
- **Not claimed:** field-arithmetic and table-selection temporaries outside those owners.
  This includes the general-purpose and vector registers that the AArch64 inline assembly uses,
  and the stack frames and registers of the x86-64 fused point doubling and addition.

### Ed25519 and X25519

- Ed25519 clears its expanded secret and signing scalar/digest staging.
  X25519 clears its secret-key and clamped-scalar owners.
- **Not claimed:** recoded digits, cached selections,
  and field/point arithmetic temporaries in the Rust Edwards fixed-base workers.
  This includes the AVX2 and IFMA selectors' stack frames and register-save slots.
- The separate AVX2 selector boundary supports binary constant-time analysis.
  It does not establish whole-operation stack or register cleanup.

### ECDSA signing

- The deterministic nonce is expanded into a clearing `ZeroizingBytes` buffer and reduced into
  a clearing `SecretScalar`. The private scalar and the two signing blinds are `SecretScalar`s,
  and the caller-filled blind buffer is a clearing `ZeroizingBytes`.
- Message digests are public and are not cleared.

### ECDSA and Ed25519 key encodings

- PKCS #8 and SEC1 import borrow the caller's input and never clear it.
  The import copies the scalar or key out of the input into its secret owner.
- A scalar outside the group order, or a key whose carried public key is not its own,
  is cleared before the error returns.
- PKCS #8 export writes into a fixed-size buffer that the caller owns and clears.
  ECDSA export and ECDSA import of a carried public key derive the public key
  through the existing public-key path.
- **Not measured:** moved-copy residue of the by-value copy out of the input.

### ML-DSA

- Expanded keys, transformed polynomials, seeds, randomness, message representatives, SHAKE state,
  rejected candidates, and Serde staging use zeroizing owners.
- Ordinary decode and message hashing fill existing owners in place.
- Private SHAKE256 finalization and squeezing use a local zeroizing reader.
  The reader is initialized before the absorbed state is copied into it.
  It is dropped before control returns to the sampler or the hashing caller.
- The paired mask and noise samplers share one worker. It copies its two locally built SHAKE256
  states into zeroizing readers and clears the local states.
  Both helpers run in the scrubbed out-of-line worker described under [ML-KEM](#ml-kem),
  and `just stack-frames` checks that worker.
- Secret-noise acceptance masks and counts share the wiped bit-plane owners.
- By-value key constructors leave moved-from copies in the caller's frame.
  The `*_in` constructors, including PKCS #8 import, allocate a box with the allocator that the
  caller passes and fill it in place.
  See [the residue results](#optimized-evidence). Residue of `generate_keypair_in`, `try_generate_keypair_in`,
  `try_from_slice_in`, `prepare_in`, and `Seed::keypair_in` is not measured.
- PKCS #8 import borrows the caller's DER and never clears it.
  PKCS #8 export writes into a fixed-size buffer that the caller owns and clears.
  A rejected import clears every owner it built before it returns.
- Preparation decodes directly into its storage, without moving the prepared owner:
  storage that the caller owns for `prepare`, or a box allocated first for `prepare_in`.
  It copies rho, `K`, and tr from the key into the storage.
  Native macOS/Linux AArch64 and x86-64 copy these 128 bytes in a separate helper that clears
  its two SIMD scratch registers. The helper does not expose the copied seed values to LLVM.
  This is a named copy boundary, not whole-operation register clearance; portable dispatch
  and other targets keep the Rust copy and its compiler-copy qualification limits.
  The prepared key clears the transformed polynomials and `K` on drop and when preparation fails.
  The storage clears them again on drop.
  The storage of `prepare_in` is never built on the stack.
  Allocator tests check that the transformed secrets and all 128 seed bytes are zero before deallocation,
  on success and on recoverable failure. The public matrix is not secret and is not cleared.
- Signing leaves no mask, rejected candidate, or hint map in the [measured macOS stacks](#native-results).

### Composite ML-DSA

- The composite layer owns no secret arithmetic. It reaches ML-DSA-65, Ed25519, and ECDSA P-256
  only through their public operations, so each component's cleanup boundary above applies unchanged.
- Hedged signing fills one zeroizing randomness owner (32 bytes with Ed25519, 96 with P-256)
  before any secret computation, and drops it on every return path. A random-source failure
  returns before signing and leaves the key usable.
- Raw and PKCS #8 export assemble the encoding in a zeroizing owner. A rejected import drops the
  component owners already built.
- Every constructor fills a zero-filled key in place: the ML-DSA-65 seed owner, the expanded key
  through `expand_seed_into`, and the Ed25519 keypair or the P-256 scalar and its point. The `*_in`
  constructors do this inside the box. The by-value constructors do it on the stack and then
  return the key by value, which leaves moved-from copies in the caller's frame, as the by-value
  ML-DSA constructors do. A failed `*_in` call clears and frees the box before it returns.
- In the measured RV32 and Cortex-M runs, the `*_in` constructors and signing through a key held in
  place leave no copies; the by-value constructors leave one to three. See
  [the residue results](#optimized-evidence).

### SLH-DSA

- Secret keys keep SK.seed and SK.prf in zeroizing owners, apart from the public key.
  Key generation and import fill the owners in place; a failed callback or a rejected key
  clears every owner already built.
- Hedged signing keeps `addrnd` in a zeroizing owner.
  Every PRF and F call, which may hold SK.seed, a WOTS+ chain value, or a FORS leaf secret,
  clears its hash block and state copies before it returns. With SHAKE, the sponge's fixed-output
  finalize pads, permutes, and clears one local copy of the state in place.
  The HMAC and SHAKE state of PRF_msg clears on drop.
  Signing and verification clear the message digest after use.
- WOTS+ chain values advance in place in the caller's signature buffer to their revealed positions.
  Signing fails only before it starts, and then zero-fills the buffer.
- Raw and PKCS #8 import borrow the caller's input and never clear it.
- Signing and verification leave no SK.seed, SK.prf, or `addrnd` bytes in the measured RV32 and
  Cortex-M runs, in byte or word order; key generation and both imports return the key by value and
  leave moved-from copies.
- With `alloc`, `generate_keypair_in`, `try_from_slice_in`, and `from_pkcs8_der_in` allocate a box
  with the allocator that the caller passes, fill it in place, and return only the pointer.
  In the measured native runs of SLH-DSA-SHA2-128s on macOS AArch64 and Linux x86-64 and AArch64,
  they leave no SK.seed, SK.prf, or WOTS+ chain value on the stack. A rejected PKCS #8 import gives
  the same result. After the box drops or the import fails, the caller's allocation holds no
  SK.seed or SK.prf.
- In the measured native runs of SLH-DSA-SHA2-128s on macOS AArch64 and Linux x86-64 and AArch64,
  signing also leaves no unrevealed WOTS+ chain value or FORS leaf secret, and key generation and
  import leave no WOTS+ chain value.
  The failure paths leave no secret byte, and no call allocates.
  See [the residue results](#optimized-evidence).
- The per-call clearing above is the whole cleanup boundary. No dead-stack scrub follows the
  operation: the measured runs found no residue to clear, and a scrub would add stack on every target.
- **Not claimed:** registers, a native Windows run, and the other parameter sets on native targets.

### Argon2 and scrypt

- Every block that an operation uses is cleared before the operation returns, also on error paths.
  This applies when `rscrypto` allocates the work memory,
  and when the caller supplies it to an Argon2 or scrypt `*_with_memory` method.
- An input error returns before the operation touches caller memory.
- Blocks past the required length are never written.
- PHC `verify_password_with_memory` and Argon2's
  `verify_password_with_context_and_memory` approve the record and its resource
  limits before borrowing the required workspace prefix for derivation.
  Malformed records and short workspaces leave caller memory unchanged;
  password or context mismatches clear the used prefix. The computed PHC digest
  remains in `ZeroizingBytes<32>` and is cleared when that owner drops.

### Caller-filled owners

- The zero-initialized owner exists before the callback runs.
- These cases all reach its `Drop`: success, immediate failure, partial-fill failure,
  and P-256 or P-384 scalar rejection or exhaustion.
- If the ECDSA callback fails, the operation returns before message hashing
  and before private scalar arithmetic.
- If the ECDH callback fails, the operation returns before public derivation and before agreement.
- If the RSA key-generation callback fails, the operation returns before it seeds the generator.
  The generator and each prime candidate and test base also clear on drop.

### rustls symmetric adapters

AES-GCM's scalar, batched and fused native tail paths keep their named 16-byte or
64-byte CTR keystream scratch in `ZeroizingBytes`. Its drop clears the complete
scratch and emits a compiler fence on normal return or unwind.
This source boundary does not establish clearing of every register or compiler-made copy.
The generic CTR functions also isolate block dispatch in borrowed-only workers
and scrub a 2 KiB dead-stack region on return or ordinary unwind. The linked
depth check covers their transitive crypto calls; buffer placement and saved
slots need artifact review as well. This boundary covers stack copies within
the reviewed region, without promising that every live register is erased.

AArch64 GCM composition borrows its GHASH tables and updates one clearing accumulator owner
through AAD and batch helpers. Padded AAD is assembled directly as a field element, avoiding
memory-helper calls while H and the accumulator are live. The
[2026-10-27 review](https://github.com/loadingalias/rscrypto/blob/50c708b29905bb3221e7b22b9c7cce8fcc700818/benchmark_results/OVERVIEW.md#2026-10-27-provider-residue-review-checkpoint)
traced the success and bad-tag exits of the Apple build and closed its accumulator copies.
It does not cover other targets or later code.

`rscrypto-rustls` holds HMAC keys, HKDF state, and AEAD/header-protection contexts
in the clearing owners named in the [ownership inventory](secret-ownership.md#rustls-symmetric-adapters).
No provider expansion loop duplicates HKDF. The adapter's fixed expansion
scratch clears on return or unwind after rustls copies the output.
The TLS 1.2 PRF implements RFC 5246's P_hash with one local HMAC state,
resetting to its keyed prefix between terms. Its two intermediate blocks clear
on return or unwind; its retained master-secret bytes clear on drop. The
caller owns the derived output. Non-consuming finalization preserves the buffered
A(i) prefix while the PRF computes A(i+1), then appends the label and seed for the current
output term. This avoids a second state reset without adding another secret owner.
Caller-output HMAC finalization writes the outer digest directly into the destination.
HMAC-SHA256 and HMAC-SHA384 initialize a clearing outer-padding workspace before
filling its digest prefix directly from inner finalization. The keyed outer
state is copied only after that fill returns. The SHA-256 workspace owns 32 bytes
of state and a 64-byte block; SHA-384 uses SHA-512's 64-byte state and 128-byte
block owner type.
Compression and serialization borrow the workspace, and Drop clears it on return
or ordinary unwind. This removes the separate inner-digest array and outer
hasher. Existing secret SHA-384/SHA-512 finalizers fill that owner type from their
complete buffered block and retain the same clearing boundary.
The HMAC adapter clears its fixed output block after rustls copies the tag.
Compiler-created copies and saved registers require artifact-specific review;
source-level clearing owners alone do not establish all-copy cleanup.
TLS record and QUIC packet/header-key construction borrow the incoming `AeadKey`.
GNU/Linux AArch64 record construction resolves AES capabilities and allocates the final
heap owner with a vacant cipher before the worker reads operation-key bytes.
Separate concrete AES workers initialize that storage and return no key value.
Their guard runs before heap release on ordinary unwind. ChaCha retains a separate
worker. Without debug assertions, record guards clear 4 KiB plus 64 bytes of dead
stack for all three algorithms. Debug builds retain 32 KiB plus 64 bytes.
The reviewed optimized call chains fit within their windows, including their
alignment classes, selected cold paths and highest saved slots. This is evidence
for the named artifact, not every compiler or feature combination.
QUIC construction retains the 32 KiB window, with an extra 64 bytes on GNU/Linux
AArch64. Other platforms retain 32 KiB. All guards run before the incoming key drops.
Coverage depends on the compiler's actual worker frames, callees and scrub placement.
Abort exits do not run these guards. No whole-register or all-copy erasure is claimed.

Direct AEGIS-256 and XChaCha20-Poly1305 opening borrows the destination exclusively through tag verification.
Public length checks precede any write. A verification error clears the complete destination, including spare capacity.
Only success returns an initialized plaintext slice from spare capacity. The source remains available to its owner.

An entropy fill error clears the entire destination, including partial writes.
Record encryption reserves the whole record in rustls's output vector before it
writes ciphertext. Gather encryption includes the content-type byte in the same authenticated
message. It can copy plaintext chunks into the reserved ciphertext region and encrypt them there
in place. The region can thus hold plaintext until the call returns. The core output guard clears
the complete region on a slice-length mismatch, a sealing error, or an unwind. A sealing failure
also clears the provider's appended bytes and restores the output vector's original length.
On AArch64, one out-of-line pass seals and opens the AES-GCM bytes that no batch kernel takes.
The reviewed Linux, macOS, and Windows builds keep its round keys, H powers, keystream, and
encrypted J0 in registers and spill none of them.
The native little-endian AArch64 ChaCha20 path retains bounded public span metadata and
uses the existing integrated cipher/authenticator. It reads short seams into registers,
without a plaintext staging allocation. Its `SealData` key copy follows the existing tag
overwrite and remaining-half clear. Iterators exceeding the metadata capacity copy their
chunks into the output first.
Record-shaped gathers (one leading slice, then at most 16 bytes, such as a TLS record's payload and
content type) and every in-place seal and open on x86-64 VAES with AVX-512 take one message path:
the widest batch kernels for the leading slice's whole batches, then one finishing pass over the
final blocks, the length block, and the tag. The gather copies the bytes after the leading slice into
one 16-byte owner, which clears on return or unwind. The pass reads
input and writes output with byte-masked loads and stores and keeps keystream, plaintext, and the
encrypted J0 in registers. The finishing open compares the tag before it writes plaintext and
zeroes its range on a mismatch; the caller clears the batches before it. The generated code
still spills some round keys and H powers, so the finishing pass runs in an out-of-line worker,
and a 320-byte volatile scrub of its dead stack follows from the same frame.
These paths do not reach the generic CTR workers or their 2 KiB scrub.
x86-64 ChaCha20-Poly1305 with AVX-512 follows the same shape: one pass XORs the keystream from
block 1 with masked loads and stores and writes the Poly1305 key from block 0 directly into a
32-byte array that is cleared after the tag. Opens of at most 448 bytes keep the keystream in
registers through an inlined scalar tag check and write plaintext only on a match. Their worker
is followed by a 320-byte dead-stack scrub, because Poly1305 state and spilled registers remain in
its frame. Batches of sixteen blocks spill keystream; their out-of-line worker is followed by a
1,280-byte scrub. These scrubs store whole 64-byte registers into an eight-byte-aligned buffer.
`just stack-frames` checks on the reviewed x86-64 Linux artifact that each linked worker fits
within its scrub; it bounds stack depth, not register contents.
Without AVX-512, Linux x86-64 ChaCha20 gathers give the block-aligned prefix of their first span to
the existing integrated seal kernel, which reads it directly. At most one block of remaining
plaintext is first copied into its output range and encrypted there, and the kernel authenticates it
as trailing ciphertext. Its `SealData` key copy follows the same tag overwrite and remaining-half
clear.
Each x86-64 AES-GCM context's private power table is one array with no internal
padding: 2048 bytes on Linux and Windows and 256 bytes on other x86-64 targets. The AArch64
macOS/Linux table is 256 bytes with a 384-byte pair-packed table. Construction and
the first message of each wider batch window initialize the powers in place, from the end.
Context drop clears each initialized power once; the other bytes never hold a power.
The x86-64 table's 64-byte alignment changes placement, not cleanup ownership. The provider
construction scrub addresses copies within its reviewed stack region; construction
through other callers, live registers, and unrelated object padding retain their
separate qualification limits.

The native AES-GCM ABI state clears its named GHASH accumulator on drop. The x86-64 assembly
clears its explicit 512-, 1024-, or 2048-byte GHASH power workspace before releasing it, and
the native kernels clear saved-register slots after restoring the caller's registers. These clears do
not cover every live register or compiler-created spill; generated-code qualification remains source
and target bound.
TLS 1.2 records follow the same construction scrub, reservation, and failure
clearing; decryption rejects a plaintext above 2^14 bytes before decrypting.
An AEAD authentication failure clears the body before returning an opaque rustls
error. Public length and key-shape rejections occur before decryption; those
paths leave ciphertext unchanged. Successful plaintext belongs to rustls or its
caller. The provider does not clear external record storage after successful use.
These source contracts add no linked-code, residue, or timing qualification.

### rustls Encrypted Client Hello

Sender setup draws fresh encapsulation entropy. Recipient key generation uses the shared-owner entropy path.
The core derives the traffic keys directly in the boxed sender or receiver.
Each context retains its sequence across calls and clears its key state on drop.
An authentication failure releases no plaintext and preserves the receiver sequence.
See [HPKE](#hpke) for the primitive's cleanup limits.

### rustls key exchange

Key generation uses fallible entropy callbacks into the primitives' clearing
scratch owners. Partial-fill failure propagates without a share. Malformed
peer shares consume and drop the active exchange. Successful agreement copies
the primitive result into rustls's clearing `SharedSecret`; hybrid fallback
also drops the unused prepared ML-KEM decapsulation key. The opt-in hybrids and
pure ML-KEM groups follow the same paths; a failed server completion validates
the peer encapsulation key before generating any secret. Ownership is listed in the
[key-exchange inventory](secret-ownership.md#rustls-key-exchange).
The adapter adds no raw private-key export or explicit secret duplication.
Compiler-made moves and stack residue have not been separately qualified here.

### rustls authentication

The provider's key loader uses rscrypto's bounded credential codecs and shares
successful clearing key owners with signers. Rejected parsed keys drop before
another format is attempted. An RSA signature takes an idle `RsaSigningWorkspace`
or builds one, and returns it on success while the key keeps fewer idle workspaces
than its limit; a compact key keeps none. Scratch is cleared after every
signature; an idle workspace keeps its blinding pair until its next use,
an error, or the key's release, as [RSA signing workspace](#rsa-signing-workspace)
describes. Entropy failure returns no signature and drops the workspace.
ECDSA and hedged ML-DSA entropy failure also return no signature. ML-DSA keys are
prepared once by default and the compact key is dropped; a compact-mode key prepares
temporary storage per signature. ML-DSA tests cover partial entropy failure and
successful reuse in both forms for all three parameter sets. `rustls::crypto::Credentials::new`
compares exported public SPKI with the certificate before use.

The adapter tests cover partial entropy failure, subsequent RSA signing, workspace
reuse across blinding refreshes with pooled and compact keys,
malformed and oversized credential rejection, and independent signature
verification. They do not qualify compiler-made copies or native timing.

Input DER enters a `zeroize::Zeroizing` guard before validation. The pinned
pki-types/zeroize implementation wipes owned vector storage before deallocation
on every return path and during unwinding. Borrowed static bytes remain unchanged.
On `aarch64-apple-darwin` with `nightly-2026-09-30` and zeroize 1.9.0, pre-deallocation observations
cover all 13 accepted key forms, rejection, partial entropy failures, and unwind.
A guard-removal control leaves the input uncleared. A separate, uninstrumented
O3/fat-LTO/panic-abort artifact retains volatile writes through the vector's
full capacity before deallocation. This evidence covers the owned input
allocation, not earlier caller copies, parsed keys, registers, or abort cleanup.
Key loading and signers retain the selected entropy source; partial failures
produce no signature and never select an OS fallback. Regression tests exercise
ECDSA import, every signing family, and recovery through the same signer.

### ChaCha20 generator

Seeding through `try_generate_with`, or through `rand_core`'s `try_from_rng`,
clears a partial seed on failure; `from_rng` writes its seed straight into the
key. Returned output bytes are cleared from the generator as they are read, and
each refill replaces the key with fresh keystream before clearing that copy, so
a later state capture does not reveal returned output. The branch key is set
once from the seed and never changes, so a state capture reveals the seed of
every child, earlier or later, but not the seed or returned output. Drop clears
the key, the branch key, and the chunk. The generator never reseeds; replacing
it is the only recovery from a compromised state. Unit tests check the
cleared-state invariant after every read; they do not qualify compiler-made
copies or linked-code erasure.

### rustls session tickets

Ticket generation fails on partial entropy acquisition without exposing a key.
A nonce reservation is never returned to the counter, including after allocation
or sealing failure. The bounded counter cannot wrap. Temporary plaintext uses
`SecretVec::try_fill_with`, which clears initialized bytes on failure or unwind.
The adapter transfers successful decryption output to rustls through the required
`Vec<u8>` interface; this transfer does not promise cleanup of rustls's copies.

The six-hour rotator keeps current and previous clearing key owners, timed by
the monotonic clock or a caller clock. Before each seal or open it drops a key
twelve or more hours old; its view of time never moves backward, so a lagging
clock cannot revive a key. A failed rotation keeps the previous key and issues
no tickets. A key seals only in the process that created it. In a fork child,
the first use rotates: the copied current key becomes the previous key, which
only opens tickets, and a new key comes from the ticketer's source. A generator
ticketer's source refuses in the child, so that child issues no tickets. On-use expiration can defer destruction while idle, and rustls
configuration sharing can extend the rotator's lifetime. Tests cover independent
AES-GCM, hostile tickets, concurrent exhaustion, entropy and clock failure,
rotation on a simulated clock, and resumption. They do not qualify compiler-made copies or linked-code erasure.

Optimized, non-portable little-endian GNU AArch64 ticket construction outlines
the context worker below a post-call construction guard. The returned ticket
key stays in caller-owned output above the scrub. The guard runs before the
typed input key drops on return or ordinary unwind. Its existing 32 KiB plus
64-byte window needs exact linked worker, copy, upper-slot and unwind coverage;
this source boundary does not establish a whole-ticket lifecycle claim.

### rustls replay streams

A `replay::Stream` clears its generator when the stream and every scope that
holds it have ended. `ScopedRandom` writes only to the rustls output buffer. It
fails before it writes when no scope is active, the stream's lock is poisoned,
a shared owner draws, or a process fork copied the stream's root generator. A
shared owner's stream, in a scoped RSA key or a generator ticketer, clears when
that owner drops.
Unit tests check that nested scopes and an unwinding scope restore the previous
stream. They do not qualify compiler-made copies.

### rustls QUIC integration

The transport-neutral `quic` reset, connection-ID, and address-token keys draw
from the caller's fallible entropy source into clearing owners. Token derivation clears its intermediate key.
`AddressTokenKey::seal` rejects a buffer shorter than the tag and nonce, or plaintext longer than 4 KiB, before it draws a nonce or changes the buffer.
Sealing consumes the derived cipher. Its derived key clears on drop.
Opening clears the decrypted body on authentication failure. A length error leaves the token unchanged.
The caller owns token buffers and authenticated metadata.

The same GNU configuration runs each token operation, from key derivation to
the AEAD call, in one outlined worker. A construction guard clears the retired
worker frames after the worker returns. The derived key and its context live
only in those frames. HKDF scratch, caller storage, registers and complete
token lifecycles retain their separate qualification limits.

Failed TLS handshake processing is sticky. The adapter suppresses subsequent
handshake writes, traffic-key updates, exporters, identity, and handshake data.
Rustls types own destruction of handshake, next-generation traffic, and exporter
secrets, including owners retained by the adapter's event queue and session.
Packet-key wrappers preserve the primitive's authenticated-decryption failure
contract. Source-level clearing and functional failure tests do not measure
compiler-created copies or establish native timing evidence.

## Export and capacity

- `SecretBytes::expose()` clears its source, then returns an ordinary array.
- `SecretVec::into_unprotected_vec()` moves the existing allocation without clearing it.
- `SecretString::into_unprotected_string()` does the same for a UTF-8 allocation.

This difference is intentional.

`SecretVec` and `SecretString` clear every byte in their initialized length.
They do not claim to clear spare capacity,
because these owners do not expose it as initialized memory.
`SecretBytes<N>` always clears all `N` bytes.

When panic unwinding is enabled,
an owner that already wraps callback storage is dropped during the unwind.
Process abort, termination, and power loss do not run destructors.
They have no cleanup claim.

## Optimized evidence

`just check` and the CI host check do not verify optimized zeroization.
Source cleanup and passing tests do not prove that secret stores survive optimization.
Machine-code evidence applies only to the compiler, target, features, and operation inspected.

`just ct-full` also checks a destructor sentinel in the linked release harness: an 8-byte-aligned `SecretBytes<32>`.
The release-LTO IR must show a 32-byte zero fill and a read barrier on the same owner.
A compiler fence must follow the barrier before the owner expires.
It keeps the linked symbol, the disassembly, and the artifact hashes.
Missing or partial cleanup fails the gate.
The sentinel does not qualify other alignments, owners, heap storage, error paths,
or compiler-made copies.
The retained machine code still needs review for each target.

A 2026-10-24 review read the linked code of 20 BLAKE3 reader and standalone Poly1305 owners on Apple Silicon,
with `nightly-2026-10-24`, also on reader errors and ordinary unwinding. It found no missing wipe.
It covers named storage only: not registers, compiler spills, moved-from copies, or aborts.
The x86 IFMA powers have compile-only evidence.

### Residue on emulated boards

`just stack-residue` runs each call on a painted stack, then searches the dead stack and the freed allocations
for the secrets of the call. It boots an RV32 and a Cortex-M3 board in QEMU, with the native and the portable backend.
[`scripts/README.md`](../scripts/README.md#residue-measurement) describes the method and its controls.

The run of 2026-12-24, with `nightly-2026-10-24` and QEMU 11.2.0, found no 16 consecutive bytes of a secret
after these calls, on both boards and with both backends. The harness fails if it finds them.

| Family | Calls that leave no 16 consecutive secret bytes |
| --- | --- |
| ML-KEM, all sets | `generate_keypair_in`, `try_from_slice_in`, `from_pkcs8_der_in` |
| ML-DSA, all sets | `keypair_from_seed_in`, `from_pkcs8_der_in` |
| SLH-DSA, SHA2-128s and the six fast sets | Deterministic, hedged, and pre-hash signing, and verification |
| Composite ML-DSA, both pairs | `generate_keypair_in`, `try_from_slice_in`, `from_pkcs8_der_in`, and signing with a key held in place |
| X-Wing | Key generation, `prepare_in`, encapsulation, and decapsulation, apart from the returned shared secret |
| HPKE, both suites | `derive_keypair_in`, and `setup_in` for both roles |
| Symmetric | HKDF extract, HMAC and PBKDF2 key setup, HMAC with a long key, BLAKE3 keyed hashing, and BLAKE3 key derivation, one-shot and streaming |

A call that returns its secret by value leaves up to three copies of it, whole or in part, on the dead stack.
This applies to ML-KEM, ML-DSA, SLH-DSA, and composite keys, HPKE contexts and keys, and the X-Wing shared secret.
Use an `*_in` form to avoid the copies.

### Native results

`--native-slhdsa` and `--native-mldsa` run native code on a private painted stack.

- **SLH-DSA-SHA2-128s**, on macOS AArch64 (2026-12-23) and on Linux x86-64 and AArch64 (2026-11-28):
  signing, the `*_in` constructors, and each failure path leave no SK.seed, SK.prf, or `addrnd`,
  and no unrevealed WOTS+ chain value or FORS leaf secret. No call allocates from the global allocator.
  By-value key generation leaves two copies of SK.seed and SK.prf, and by-value import up to three.
- **ML-DSA signing**, on macOS AArch64 (2026-12-23): 192 calls left no mask, NTT mask, rejected response,
  rejected commitment, or hint map. They cover all sets, compact and prepared keys, deterministic and hedged
  signing, and both dispatch configurations.

### Limits of the residue results

- A clean scan is an observation of one build. It does not prove that every slot is always overwritten.
- The scans read the dead stack and the freed allocations, not registers.
- The board harness does not find words that the compiler spills in another order. A search of the same snapshots
  for single 32-bit words found such spills after BLAKE3 calls, after HMAC, HKDF, and PBKDF2 key setup,
  after X-Wing HPKE setup, and after key generation and import of ML-DSA-65 with P-256.
- No native run covers Windows.
- Prepared ML-KEM state is not measured. An earlier harness found 4.2 to 6.4 KiB of it on the stack
  after by-value import, preparation, and decapsulation.
- ML-KEM encapsulation and decapsulation, and the X25519, Ed25519, and ECDSA owners outside
  X-Wing, HPKE, and composite keys, are not measured.

## Redaction

`tests/secret_redaction.rs` pins the public `Debug` and error behavior.
Errors expose only public sizes or opaque verification failures,
unless a documented variant explicitly returns caller data.
`expert::DisplaySecret` and the diagnostic APIs are deliberate declassification boundaries.

See [`secret-ownership.md`](secret-ownership.md) for the inventory of types.
