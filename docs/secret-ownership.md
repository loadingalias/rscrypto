# Secret ownership

This inventory tells users which public values keep secrets,
and which generic operations can copy or expose them.
It is a type-level contract.
It does not prove that the compiler erases every copy it makes.

## Types that own secrets

| Owner | Copying | Exposure |
| --- | --- | --- |
| `SecretBytes<N>`, `SecretVec`, `SecretString` | Not `Clone` or `Copy`. | A consuming export moves the bytes or UTF-8 text to the caller, and the caller becomes responsible for cleanup. |
| AEAD keys and contexts | Keys copy only through explicit `duplicate_secret`. Contexts do not copy. | Key export is explicit. `Debug` is redacted. |
| `ChaCha20Poly1305SealingKey` | Construction consumes the key. Each instance owns one nonce sequence. | No key export or serialization. `Debug` hides the key. |
| Header-protection keys and contexts | No generic copy. | No public export. `Debug` is redacted. |
| `QuicLbKey`, `QuicLbCipher` (`aead::expert::quic_lb`) | Not `Clone` or `Copy`. | No export of the key or the schedules. The caller owns the buffer that holds the plaintext. Key `Debug` is redacted. Cipher `Debug` shows only the public lengths. |
| `ChaCha20Rng` | Not `Clone` or `Copy`; a clone would repeat the stream. | The key, the branch key, and unread output have no export; returned output and child generators belong to the caller. `Debug` is redacted. See [ChaCha20 generator](#chacha20-generator). |
| ECDSA and Ed25519 secret keys and keypairs | Explicit `duplicate_secret`. | Secret-key export is explicit. PKCS #8 export writes into a fixed-size buffer that the caller owns and clears. PKCS #8 and SEC1 import borrow the caller's input and do not clear it. Keypair `Debug` shows only public data. |
| ML-DSA seeds, expanded secret keys, and prepared secret keys | Not `Clone` or `Copy`. See [ML-DSA storage](#ml-dsa-storage). | Raw export returns `SecretBytes`. PKCS #8 export writes into a fixed-size buffer that the caller owns and clears. Seed, key, handle, and storage `Debug` are redacted. Secret-key serialization needs `serde-secrets`; seeds have no Serde support. |
| Composite ML-DSA secret keys and prepared secret keys (`MlDsa65Ed25519*`, `MlDsa65EcdsaP256*`) | Not `Clone` or `Copy`. See [composite ML-DSA](#composite-ml-dsa). | Raw export returns `SecretBytes`. PKCS #8 export writes into a fixed-size buffer that the caller owns and clears. Raw and PKCS #8 import borrow the caller's input and do not clear it. `Debug` is redacted. No Serde support. |
| SLH-DSA secret keys, pure and HashSLH-DSA | Not `Clone` or `Copy`. | Raw export returns `SecretBytes`. PKCS #8 export writes into a fixed-size buffer that the caller owns and clears. Raw and PKCS #8 import borrow the caller's input and do not clear it. `Debug` is redacted. No Serde support. |
| X25519 secrets; ML-KEM decapsulation keys and shared secrets | Explicit `duplicate_secret`. See [ML-KEM allocation](#ml-kem-allocation). | Secret export is explicit. ML-KEM decapsulation-key PKCS #8 export writes into a fixed-size buffer that the caller owns and clears. `Debug` is redacted. |
| ML-KEM seeds | Not `Clone` or `Copy`. | Raw export returns `SecretBytes<64>`. PKCS #8 export writes into a fixed-size buffer that the caller owns and clears. `Debug` is redacted. No Serde support. |
| X-Wing decapsulation keys and shared secrets (`XWingDecapsulationKey`, `XWingSharedSecret`) | Not `Clone` or `Copy`. Explicit `duplicate_secret`. | Raw export returns `SecretBytes<32>`. Raw import borrows the caller's input and does not clear it. `Debug` is redacted. Serialization needs `serde-secrets`. |
| `XWingPreparedDecapsulationKey` | Not `Clone` or `Copy`. Explicit `duplicate_secret`. | No export of the expanded ML-KEM-768 and X25519 keys: the draft forbids their transfer. `decapsulation_key` borrows the 32-byte key. `Debug` is redacted. See [X-Wing allocation](#x-wing-allocation). |
| `HpkeX25519PrivateKey` | Not `Clone` or `Copy`. Explicit `duplicate_secret`. | `new` takes an owned `X25519SecretKey`. `secret_key` borrows it; its bytes are the unclamped serialized private key. `derive_keypair_in` derives it in a box that the caller allocated. `Debug` is redacted. No Serde support. |
| `HpkeSender`, `HpkeReceiver` | Not `Clone` or `Copy`: a copy would reuse sequence numbers. A sender seals only in the process that set it up, so a copy that a process fork made seals nothing. | They hold the AEAD context, the base nonce, and the exporter HKDF state: its PRK and its HMAC inner and outer midstates, each enough to compute every export. All clear on drop. No export of the AEAD key, the base nonce, or the exporter state. `export` writes a derived secret into a buffer that the caller owns and clears. `setup_in` builds the context in a box that the caller allocated. `Debug` is redacted. |
| `P256EphemeralSecret`, `P256SharedSecret` | Not `Clone` or `Copy`. | The ephemeral scalar has no export or import API. `P256SharedSecret::expose_secret` makes an explicit `SecretBytes<32>` copy. `as_bytes` gives borrowed access. Both types redact `Debug`. |
| `P384EphemeralSecret`, `P384SharedSecret` | Not `Clone` or `Copy`. | The ephemeral scalar has no export or import API. `P384SharedSecret::expose_secret` makes an explicit `SecretBytes<48>` copy. `as_bytes` gives borrowed access. Both types redact `Debug`. |
| IBM Z PCC parameter block | Private stack owner. | Holds the scalar, result and instruction continuation state. Drop clears all 4,096 bytes after either ECDH curve. |
| `RsaPrivateKey`, `RsaPrivateScratch` | Not `Clone` or `Copy`. | Private DER export returns `SecretVec`. `Debug` shows only public metadata. |
| `RsaSigningWorkspace` | Not `Clone` or `Copy`. See [RSA signing workspace](#rsa-signing-workspace). | No export or import API. `Debug` shows only the width and the remaining use count. |
| HMAC, HKDF, KMAC, PBKDF2, and Poly1305 state | No generic copy. | `Debug` is redacted. Keyed state is not serialized. HKDF `prk()` gives borrowed access to the PRK. `from_prk` borrows the caller's PRK and does not clear it. |
| Keyed BLAKE2 state | `Clone` where the shared `Digest` contract needs it. | `Debug` is redacted. A clone copies the keyed state. |
| `SipHashKey`, `SipRandomState` | `Clone`, so a `HashMap` can be cloned. Each copy clears its key material on drop: `SipHashKey` its key bytes, `SipRandomState` the keyed starting words, which are equivalent to the key. | `Debug` is redacted. No export or Serde support. `SipHash13` and `SipHash24` hashers hold key-derived state for one hash, redact `Debug`, and do not clear on drop. |
| `Blake3`, `Blake3XofReader` | `Clone`. | In keyed or derive-key mode, a clone copies secret-derived state. |
| `Blake3Tree`, `Blake3Subtree`, `Blake3ChainingValue` (`hashes::expert::blake3_tree`) | `Clone`. | See [BLAKE3 trees](#blake3-trees). |
| Password-hashing state and work memory | Borrowed contexts can be `Copy`. Owned state is not. See [password-hashing memory](#password-hashing-memory). | Block `Debug` is redacted. |

Typed private keys, shared secrets, keyed states, expanded schedules,
and private-operation scratch follow the same rules, also when the table does not name them.

The internal AArch64 RSA reduction owns a local ten-word parameter array. It copies inverse
words and reduction multipliers, which can be secret during private arithmetic, and clears
the array before returning. This local owner is separate from `RsaPrivateScratch` and key fields.
The Linux 16-limb reduction instead keeps its running window and multipliers in integer registers
and normalizes through caller-owned result limbs; it creates no parameter-array owner.
The x86-64 Montgomery kernels likewise copy multiplier limbs, reduction multipliers, and `n0` into
a frame below the stack pointer and clear those words before releasing it.

### RSA implicit rejection

`RsaPrivateKey` retains the imported private exponent's value, padded to the
public modulus width. It retains the CRT coefficient at the public factor width,
so steady-state copies do not use its significant-byte count. Legacy
`auth::rsa::expert::RsaPkcs1v15Decrypt` borrows the stored exponent to derive a rejection key
for each ciphertext; neither the exponent hash nor that key is cached, exported,
or formatted.
The local owners are the exponent's 32-byte SHA-256 hash, the 32-byte key
derivation key (KDK), 256 candidate-length bytes, and the modulus-width
alternative message (AM). The allocating path owns AM in a `Vec`;
scratch paths reuse `RsaPrivateScratch::blinding_power` after private arithmetic.

The internal HMAC helper borrows a 32-byte key and owns its 64-byte key block,
ipad and opad, SHA-256 states, inner digest, and returned 32-byte block.
The caller clears each returned derivation block after use. The selected
plaintext or synthetic message is copied into caller-owned `out`; its cleanup
is the caller's responsibility. See [cleanup boundaries](secret-lifecycle.md#rsa-implicit-rejection).

### RSA key generation

`RsaPrivateKey::try_generate_with` lends a zeroed 48-byte buffer to the caller's `fill`. That seed
starts a private HMAC_DRBG with a 32-byte key and a 32-byte value. The seed, the generator, and each
prime candidate and test base belong to the operation, which exports and formats none of them. The key
owns copies of the two accepted primes and the same other components as an imported key.
See [cleanup boundaries](secret-lifecycle.md#caller-filled-owners).

### RSA signing workspace

`RsaSigningWorkspace` owns a clearing `RsaPrivateScratch` and the blinding
power `rᵉ mod n` and the inverse `r⁻¹ mod n` of its current epoch between
signatures, in two modulus-width clearing buffers. It also holds public data:
the owning key's modulus and public exponent, the remaining use count, and the
`ProcessOrigin` of the last refresh. Signing borrows the workspace mutably,
copies the pair into the scratch, and writes the next pair back. The workspace
never exposes the pair. See [cleanup boundaries](secret-lifecycle.md#rsa-signing-workspace).

### AES-GCM power table

Each x86-64 and AArch64 macOS/Linux AES-128-GCM and AES-256-GCM context retains one private table
of reversed GHASH powers. The x86-64 table is 64-byte-aligned, with room for 128 powers on Linux
and Windows and for 16 on other x86-64 targets. The AArch64 table has room for 16 powers and for
the 24-word pair-packed table of its assembly kernels.

Construction writes the powers of short messages into the context: on x86-64, 16 powers with
AVX-512 and VPCLMULQDQ and four otherwise; on AArch64, eight. The first message that reaches a
wider batch kernel writes the powers of its window into the same table: 32, 64, or 128 powers on
x86-64 Linux and Windows, and 16 powers with the pair-packed table on AArch64. One thread at a
time extends the table, and a message that arrives during an extension uses the powers that are
complete. A count in the context records the initialized powers.

Every GHASH window borrows a suffix of this table. The context retains cleanup ownership. Drop
clears every initialized power and the initialized pair-packed table; if an extension did not
complete, drop clears the whole table. The context does not implement `Clone`. The table adds no
copy, formatting, or export API. Construction writes the table and the AES schedule into the
caller's storage; other compiler-created construction copies remain outside this inventory's
proof.

### rustls symmetric adapters

AES-GCM's big-endian CTR paths retain each materialized single-block or four-block
keystream in the existing private `ZeroizingBytes` owner. They borrow its storage for
AES output and XOR, then clear it on scope exit or unwind. Counters remain public;
compiler-created copies and registers require separate artifact evidence.
The generic CTR dispatch runs inside an outlined worker that borrows its key and
data. A post-call guard overwrites a fixed 2 KiB dead-stack region to clear cached
schedules and block-core spills. It owns no key, output, or allocation.
`just stack-frames` checks that the linked worker depth fits in that region on each
reviewed Linux target; actual overwrite placement on other targets requires separate review.

On RISC-V hosts without carryless-multiply extensions, the generic AES-GCM tag path and
AES-GCM-SIV messages of at least 16 POLYVAL blocks absorb four blocks per reduction. The
operation-local `PortablePowers` owner holds bit-split copies of H to H^4 and clears them on
drop. The transcript owner clears its accumulator, the blocks that wait for a four-block
window, and the padded final block; AES-GCM-SIV hashes plaintext, so these copies are secret.
AES-GCM-SIV also clears its per-message power array and digest copy.

On little-endian AArch64 macOS/Linux, each AES-GCM context retains the
[power table](#aes-gcm-power-table) with its packed pair table. The four/eight-power windows and
the 64-bit middle halves borrow that owner. The context keeps no
raw H; construction clears its copy after it derives the power table.
Private AES-CE schedules retain exactly 176/240 initialized bytes at 16-byte alignment.

Internal AArch64 GCM table descriptors borrow the context's H-power arrays. The enclosing
`GhashAccumulator` owns the live authentication state; the message pass and the batch kernels
update it through a mutable borrow. These borrows add no secret owner or allocation.

`AeadDirect` borrows its input and output for one synchronous call. AEGIS-256 uses its existing keyed state and block transform.
XChaCha20-Poly1305 clears its derived subkey and one-time Poly1305 key on return or unwind.
The AArch64 NEON bulk path clears its replicated key words when the batch loop finishes or unwinds.
Its authentication buffer holds only ciphertext.
The x86-64 AVX-512 path reads the source and writes only the transformed bytes to the destination.
The other stream paths copy the source into the destination and transform it there.
On those paths, a seal destination holds the plaintext until the in-place transform returns.
No direct stream path holds a keystream buffer.
The open guard clears provisional plaintext on authentication failure or unwind.

`AeadGather` borrows ordered plaintext slices and caller-owned output. It retains no key. It can
copy plaintext into the output and encrypt it there in place, so the output is the only other
plaintext owner, except as stated below. The output guard clears the complete output on each exit
that returns no ciphertext. The initialized-output and spare-capacity APIs return the same ciphertext and
detached tag. The allocating append helper preserves existing output and extends its length only
after checking that the returned initialized slice covers its complete reserved tail.

Segmented decryption borrows the caller's segments exclusively and retains no key. Its
operation-local `ZeroizingBytes` owner holds the one block that crosses a segment boundary, first
as ciphertext and then as plaintext. A ChaCha20-Poly1305 message of at most 448 bytes that takes a
whole-message kernel opens on a 448-byte `ZeroizingBytes` stage. Both owners clear on return or
unwind. The native AArch64 and x86-64 Linux ChaCha20-Poly1305 opens retain at most 128 nonempty
segments as public pointer/length pairs. The AArch64 open passes seam bytes between registers and the
segments only. The x86-64 open runs a 512-byte region that crosses a seam on a frame stage, then
copies it back to the segments and clears the stage before it returns. More segments continue
through the segment driver.

Native little-endian AArch64 ChaCha20 gathers retain at most 128 nonempty input spans as public
pointer/length pairs. Longer iterators copy their slices into the output first.
The x86-64 VAES and x86-64 AVX-512 ChaCha20 gathers of one leading slice and at most 16 more bytes
read that slice directly. One 16-byte `ZeroizingBytes` owner holds a copy of the other bytes and
clears on return or unwind. Without AVX-512, Linux x86-64 ChaCha20 gathers pass the
block-aligned prefix of the first span to the integrated kernel. A remainder of at most one block
is copied into its output range, encrypted there, and reaches the kernel only as ciphertext.
The integrated kernel reads seams into registers and writes ciphertext directly. Its aligned
`SealData` copies the key, as in the existing in-place path: the tag replaces the first 16 key
bytes and `ct::zeroize` clears the remaining 16 bytes before return. The Rust GCM ABI state
owns its copied GHASH accumulator and clears both halves on drop.
Linux x86-64 kernels clear their explicit GHASH power workspaces before restoring the stack;
native GCM kernels and AArch64 ChaCha20 seal restore saved registers before clearing their saved slots.
Other live register values and compiler-created copies retain their separate qualification limits.

The `rscrypto-rustls` companion owns its HMAC keys in `SecretVec` and its HKDF
expansion state in `HkdfSha256` or `HkdfSha384`. Neither adapter is cloneable.
HKDF imports borrow rustls's `OkmBlock`; block expansion uses a `SecretBytes`
scratch owner before copying into rustls's clearing `OkmBlock`.
HMAC finalization writes into a private fixed-size `SecretBlock` before copying
into rustls's clearing `hmac::Tag`. The block clears on return or unwind.

Record, packet, and header-protection keys own rscrypto AEAD or header-protection
contexts. Construction borrows rustls's clearing `AeadKey`, then creates typed
rscrypto key owners and expanded contexts in private outlined workers. GNU/Linux
AArch64 record construction allocates the final heap owner with a vacant cipher
first. Separate concrete AES workers initialize that storage without replacing
an existing key. ChaCha retains its own outlined initializer. A guard clears the
retired worker frames before the allocation is released on ordinary unwind.
Other construction paths return only a `Box` and retain their post-call guard.
All guards run before
the outer `AeadKey` drops. The adapters expose no key formatting or serialization.
TLS 1.2 record keys use the same construction; an AES-GCM
decrypter keeps only the 4-byte salt and takes each record's explicit nonce
from the wire. `Tls13AeadAlgorithm::extract_keys` and
`Tls12AeadAlgorithm::extract_keys` explicitly transfer rustls-owned traffic
secrets to the caller, as rustls requires. The TLS 1.2 PRF borrows the clearing
key-exchange result and retains the master secret in a private `SecretVec`.
Each PRF call owns one local HMAC state and two non-copyable, clearing
intermediate blocks. `HmacSha256::finalize_into` and
`HmacSha384::finalize_into` write into those blocks without creating a public
tag owner. The caller owns the PRF output and its cleanup. Retained secrets
share no mutable state between calls.
HMAC-SHA256 and HMAC-SHA384 write the inner digest directly into a private outer
padding workspace. The SHA-256 workspace owns 32 bytes of state and a 64-byte
block; SHA-384 uses SHA-512's 64-byte state and 128-byte block owner type. The
keyed outer state is copied after inner finalization returns. Both inputs remain
borrowed, and Drop clears the workspace on return or ordinary unwind. No separate inner-digest array
or full outer hasher is constructed.
Secret SHA-384/SHA-512 finalization also borrows the input hasher and initializes
that 192-byte owner type from the complete buffered block. Output belongs to
the caller; working words do not return by value. Compiler copies and registers
retain their separate artifact-specific qualification limits.
Transcript contexts can be cloned; they contain public handshake data.

### rustls Encrypted Client Hello

The HPKE suite borrows its entropy source. Each sealer or opener owns one boxed core HPKE context.
Its debug output hides the secret state. Recipient key generation copies the X25519 private bytes into rustls's clearing `HpkePrivateKey`.
Opener setup borrows those bytes and uses a temporary clearing `HpkeX25519PrivateKey`. The caller owns plaintext returned by a successful open.

### rustls key exchange

Each classical active exchange owns an rscrypto `X25519SecretKey`, `P256EphemeralSecret`,
or `P384EphemeralSecret`. Each hybrid owns one of those and a boxed
`MlKem768PreparedDecapsulationKey` (X25519MLKEM768, SecP256r1MLKEM768) or
`MlKem1024PreparedDecapsulationKey` (SecP384r1MLKEM1024); a pure ML-KEM exchange owns only
the boxed prepared decapsulation key. Each prepared key is generated directly into its
allocation. Exchanges are neither cloneable nor formattable. Completing or abandoning an
exchange drops those clearing owners.

Primitive shared secrets remain in rscrypto's clearing owners until copied into
rustls's clearing `SharedSecret`. Hybrid concatenation creates one 64-byte vector
(80 bytes for SecP384r1MLKEM1024) and moves it into that rustls owner; pure ML-KEM copies
its 32-byte secret. The borrowed component secrets clear on return.
Public shares and ciphertexts carry no secret ownership obligation.

### rustls authentication

The provider shares `EcdsaP256SecretKey`, `EcdsaP384SecretKey`,
`Ed25519Keypair` (expanded once at load), `RsaPrivateKey`, and ML-DSA keys
(prepared by default, compact with `sign::Provider::compact`) through `Arc`; their
primitive owners clear when the last signing key or signer releases them. An RSA
key shares, with its key, a mutex-guarded list of idle signing workspaces: at most
one per available CPU, never more than 64, and none with `sign::Provider::compact`.
Each workspace is an `RsaSigningWorkspace`. A signature takes an idle workspace
or builds one, signs through it, and puts it back on success while the list is
below its limit; otherwise the workspace drops. Scratch is cleared after every
signature. Idle workspaces keep their blinding pair between signatures (see
[RSA signing workspace](#rsa-signing-workspace));
an error, a full list, or releasing the key drops the workspace, which clears both.
A compact key builds one workspace for each signature and drops it before returning.
The signer returns only the resulting public signature.
ECDSA signatures and cached SPKI are public. Key Debug formatting delegates to
redacted primitive owners and the caller's selected entropy source; that source
must not expose secret state through Debug. RSA signer formatting exposes only
its signature scheme. Groups and signing keys borrow a static entropy source;
the provider neither owns nor clones its state. The one exception is an RSA key
that `sign::Provider::scoped` loads: it owns a `replay::Stream` for its blinding
refreshes, seeded at load with `ChaCha20Rng::try_generate_with`, which writes
the 32 bytes from the loading scope directly into the generator key. The stream
clears when the key and its last signer release it, and the key's `Debug` does
not show it.

The ML-DSA loader constructs compact keys directly in allocator-backed storage.
By default it then prepares each key once with `prepare_in`, keeps the prepared
key, which owns its `MlDsa44/65/87PreparedSecretKeyStorage` box, and drops the
compact key, which clears it. Signers share the prepared key through `Arc` and
return public signatures. With `sign::Provider::compact`, the loader keeps the
compact key instead, and each signature prepares a temporary prepared key with
`prepare_in`. A prepared key clears its transformed secret polynomials and `K`
when it drops, and its storage clears them again before deallocation; a failed
signature leaves a retained prepared key unchanged.
The composite ML-DSA loader imports a composite key directly into allocator-backed
storage with `from_pkcs8_der_in`. By default it then prepares the key once with
`prepare_in` and drops the imported key, which clears its owners. The prepared composite
key owns its `MlDsa65Ed25519PreparedSecretKeyStorage` or `MlDsa65EcdsaP256PreparedSecretKeyStorage`
box, which holds the prepared ML-DSA-65 key and the copy of the Ed25519 or P-256 key. Signers
share the prepared key through `Arc` and return public signatures. With `sign::Provider::compact`, the loader keeps the
imported box instead, and each signature prepares a temporary prepared key with
`prepare_in`. Hedged signing draws its randomness
into a zeroizing owner before any secret computation.
`PreparedServerVerifier` and `PreparedClientVerifier` prepare public P-256, P-384 and ML-DSA anchor keys for the default certificate catalog.
A verifier whose builder takes `with_algorithms` sends the supplied catalog directly to rustls and retains no prepared keys.
PKCS#8 input uses rustls-pki-types' borrowed or owned
DER containers. `Provider::load_private_key` immediately wraps the input in
`zeroize::Zeroizing`, before the size check or any parser call. The provider pins
rustls-pki-types 1.16.0. Its three private-key formats delegate owned DER cleanup
to the vector. The locked zeroize 1.9.1 implementation clears its initialized bytes
and spare capacity before deallocation. Success, rejection, and unwinding all drop the guard.
The [pre-deallocation observations](secret-lifecycle.md#rustls-authentication) cover an earlier Apple AArch64 build.
The caller owns immutable borrowed static DER. The guard cannot clear that storage.
Aborting the process skips destructors.
`ClientProvider` and the prepared verifiers' internal verification provider use a
key provider that loads no key: it wraps the owned input in the same
`zeroize::Zeroizing` guard and drops it before returning its error.

### ChaCha20 generator

`ChaCha20Rng` owns its current ChaCha20 key, its branch key, and one 512-byte
keystream chunk. It also holds its public `ProcessOrigin`. In a copy that a
process fork made, that origin is not current, so an owner can refuse the copy. The branch key is derived from the seed at construction and
keys only child seeds. `from_seed` clears its parameter copy, and
`try_generate_with` fills the key in place, clearing a partial seed on failure.
The 64-byte block that derives a branch key or a child seed is cleared after its
first 32 bytes are copied out. The working state of the block function stays on
the stack, as it does in a portable refill. `child` passes the child seed to
`from_seed`. With `rand_core`, `SeedableRng::from_rng` and `try_from_rng` (and
so `fork` and `try_fork`) also write the seed directly into the key, so no seed
copy is left in their frames; `seed_from_u64` panics before building any state.
The trait read methods call the inherent ones. Each read clears the output bytes
it returns, and each refill erases the previous key; drop clears the key, the
branch key, and the chunk. `Debug` shows no field. Rust moves copy the state,
and only the final location clears.

### rustls session tickets

Each private ticket key owns a clearing `Aes256Gcm` context and an atomic public
nonce counter. The rotator records the public `ProcessOrigin` of each key. A ticketer from
`ticket::ticketer_with_rng` also owns a `replay::Stream` for its key draws, which
clears when the ticketer drops; the ticketer's `Debug` does not show it. The
provider's rotator owns the current and previous keys with
their creation times on a monotonic or caller clock, and drops a key on its
first use at or after twelve hours; a dropped key cannot return. A
`SecretBytes<32>` protects entropy acquisition; the typed key and temporary owner
clear after context construction. The adapter
neither clones keys nor serializes them. Plaintext copies during seal/open stay
in `SecretVec` until successful transfer to ciphertext or rustls-owned plaintext.
The incoming borrowed plaintext and the returned plaintext belong to rustls.

Optimized, non-portable little-endian GNU AArch64 construction uses an outlined
worker and the existing construction scrub guard. The caller owns the returned
ticket key above that worker's retired stack and drops the typed input key after
the guard. Compiler-copy coverage remains specific to the reviewed artifact.

### rustls replay streams

`replay::Stream` owns one `ChaCha20Rng` in an `Arc<Mutex<_>>` allocation for its
whole life. It is not `Clone`, and its derived `Debug` shows only the generator's
redacted `Debug`. `Stream::new` moves the generator into the allocation, and that
move copies the state once. `replay::scope` puts only an `Arc` clone in a
thread-local slot, and it restores the previous slot when it returns or unwinds.
So a scope copies no generator state. The generator clears when the last `Arc`
drops. `ScopedRandom` holds no state. A per-thread flag marks a shared owner's
draw; it holds no secret.

### rustls QUIC integration

The transport-neutral `quic` keys own the endpoint secrets. `StatelessResetKey`
owns a clearing `SecretBytes<32>`. `LoadBalancerKey` owns a clearing
`QuicLbKey`. `generate` draws it into a clearing `SecretBytes<16>`, and
`from_bytes` takes the caller's array, whose copy the caller clears.
`LoadBalancerConfig` owns a `QuicLbCipher`, whose AES-128 schedules clear on drop.
`AddressTokenKey` owns a clearing `HkdfSha256` address-token root, drawn into a
clearing `SecretBytes<32>`. None of them is `Clone`. The key `Debug` output names
only the type, and the configuration `Debug` adds only its public rotation and
lengths. Each token seal or open derives an `Aes256Gcm` context through a clearing
`SecretBytes<32>` scratch, and that context seals once. Token nonces are public
values. QUIC-LB server IDs and nonces are confidential from observers but are not
key material: the caller supplies them, and `ServerId` and `ConnectionId` are
plain `Copy` values. Reset tokens are returned to the caller as plain arrays.
Token buffers belong to the caller.

On that same GNU configuration, each token seal or open runs its key derivation,
context construction, and AEAD call in one outlined worker. Its caller runs the
construction guard after the worker returns. The derived key and its context
live only in that worker. The operation adds no secret owner and makes no heap
allocation.

### ML-DSA storage

- The `*_in` constructors, including `SecretKey::from_pkcs8_der_in` and `Seed::keypair_in`,
  write the key directly into an allocation from a caller-selected `Allocator` and return `Box<SecretKey, A>`.
- PKCS #8 import borrows the caller's DER and does not clear it.
  A seed owner copies its 32 bytes out of the DER; secret-key import copies or expands the key into its owner.
- Preparation writes transformed secrets, the public matrix, and the key's rho, `K`, and tr into storage.
  On native macOS/Linux AArch64 and x86-64, the fixed seed-field copy uses an out-of-line helper
  that clears its two SIMD scratch registers before returning. Portable dispatch and other targets
  retain Rust copying; this helper does not clear polynomial workers' or callers' register copies.
  `prepare` uses storage that the caller owns and returns a prepared key that borrows it.
  `prepare_in` allocates the storage from a caller-selected `Allocator`, prepares it in place,
  and returns a prepared key that owns the box.
  Neither prepared key borrows the source key.
- The prepared key clears the transformed secrets and `K` on drop and when preparation fails.
  The storage clears them again on drop, before an allocated box is freed.

### Composite ML-DSA

- A composite secret key holds its components in their own owners: a 32-byte zeroizing owner for
  the ML-DSA-65 seed, the expanded `MlDsa65SecretKey`, and an `Ed25519Keypair` or an
  `EcdsaP256SecretKey` with its public point. Each owner clears itself on drop.
- Every constructor starts from a zero-filled key and fills each owner in place: import validates
  the traditional key, then copies and expands the seed; generation fills and expands the seed,
  then generates the traditional key. A rejected import or a failed generation drops the
  partly filled key, which clears every owner. Raw and PKCS #8 import borrow the caller's input
  and do not clear it.
- `expose_secret` and `to_pkcs8_der_into` assemble the raw encoding in a zeroizing owner, then
  copy it into the returned `SecretBytes` or the caller's buffer.
- Hedged signing draws all randomness into one zeroizing owner before any secret computation.
- The message representative holds only public data. `expert::MlDsa65EcdsaP256PendingSignature`
  holds only that representative and owns no secret. The external signers keep both component secrets.
- `prepare` and `prepare_in` fill one composite storage owner in place: its ML-DSA-65 field as
  [ML-DSA storage](#ml-dsa-storage) describes, then an explicit `duplicate_secret` copy of the
  traditional key. The prepared key holds only the storage borrow or box, so moving it moves no
  secret. Dropping it clears the traditional copy, then the ML-DSA-65 field; a failed preparation
  clears what it wrote.
- With `alloc`, `generate_keypair_in`, `try_generate_keypair_in`, `SecretKey::try_from_slice_in`,
  and `SecretKey::from_pkcs8_der_in` fill the key in an allocation from a caller-selected
  `Allocator` and return `Box<SecretKey, A>`. Signing through the box reads the key in place.
  A wrong length and malformed PKCS #8 are rejected before allocating; a later rejection clears
  and frees the box before returning.
- The by-value constructors fill the key on the stack the same way, then return it by value, as
  ML-DSA's by-value constructors do, and leave moved-from copies in the caller's frame.

### ML-KEM allocation

With `alloc`, these functions write the key
or prepared key directly into an allocation from a caller-selected `Allocator`, and return `Box<_, A>`: `generate_keypair_in`, `generate_prepared_keypair_in`, `try_generate_keypair_in`, `DecapsulationKey::try_from_slice_in`, `DecapsulationKey::from_pkcs8_der_in`, `DecapsulationKey::prepare_in`, and `Seed::keypair_in`.
PKCS #8 import borrows the caller's DER and does not clear it.

### X-Wing allocation

With `alloc`, `XWingDecapsulationKey::prepare_in` expands the key directly into an allocation from a
caller-selected `Allocator` and returns `Box<XWingPreparedDecapsulationKey, A>`. `prepare` and the
`Kem` functions keep the expanded keys on the stack and clear them on drop.

### BLAKE3 trees

- A keyed tree holds its key.
- `Blake3::derive_key_with` borrows the prepared context key and clears its temporary digest words.
- The one-shot tree borrows the key. Streaming initialization copies it directly into the hasher and its chunk state.
- An aligned streaming subtree uses one scratch buffer for up to 128 leaves and 64 parents.
  In keyed and derive-key modes, its destructor clears the reserved slots, including on unwind during a kernel call.
- Streaming finalization borrows the left siblings from the stack. Each merge replaces the right chaining
  value in place, and its owner clears it on drop in keyed and derive-key modes.
- Each parent output copies the child chaining values from borrowed storage into its own block.
- In keyed or derive-key mode, subtrees and chaining values hold secret-derived state.
  A clone copies that state.
- Drop clears the tree key and the chaining-value bytes.
- `Debug` shows only the mode and the input range.
- `Blake3ChainingValue::as_bytes` borrows the bytes.

`Blake3Tree::merge_level` owns bounded scratch for 32 child and 16 parent CVs
(1,536 bytes). In keyed and derive-key modes, its destructor clears each slot
that a batch populated, then fences. Plain trees hold chaining values of public
input and skip the clear. All shape and pair validation precedes scratch
population and output mutation. The kernels borrow the key of the tree.

### BLAKE3 mixed batches

Keyed batching borrows the caller's key and outputs typed `Blake3KeyedHash`
values. Derive-key batching borrows its reusable context and writes ordinary
caller-owned arrays. Neither API clones or serializes its internal scratch.
Keyed batching decodes the key once and clears it on drop.
Each hash borrows the decoded key or the context key.
The single-input path clears the temporary digest words on drop, including during unwinding.
For sixteen independent inputs of at most one chunk each, AVX-512 can process all inputs together.
It borrows the complete prefix blocks and pads each final block in 1,024 bytes of scratch.
The sixteen temporary outputs occupy another 512 bytes.
Both scratch buffers use `ZeroizingBytes`, which clears their full storage on return or unwind.
Input indexes, lengths and flags are public.
Caller outputs and copies inside the SIMD kernels have separate cleanup boundaries.

### Bao decoder input

The unkeyed Bao decoder owns a fixed 1,024-byte input buffer and a stack of up to 54 right siblings.
Each push initializes one slot. Each pop transfers its chaining value to the decoder.
On error or drop, the decoder drops all remaining siblings and clears the input buffer.
A caught reader panic makes the decoder terminal
but retains its internal buffer until drop. It exposes no content or unverified
length through `Debug`, and has no clone or serialization path. Previously
returned verified bytes and the underlying reader remain caller-owned.

### BLAKE3 reader input

`Blake3::update_reader` and `Blake3Subtree::update_reader` own temporary input
storage under `std`: a 64 KiB + 64 B stack buffer and, for longer inputs, one
heap buffer of up to 1 MiB + 63 B. A byte is zeroed only when a read first needs
it, so the initialized bytes are the bytes passed to readers plus heap alignment
padding. The heap buffer is reserved in full before it receives input and never
reallocates. Moving to it copies the pending stack input; the stack buffer stays
owned until the call returns. Neither buffer has a clone, formatting,
serialization, or export path. Drop clears every initialized byte of both
buffers, including bytes written by a reader that returns an error. This applies
in every hash mode. The source reader and any copies it owns remain the caller's
responsibility.

The plain parallel reader on Linux AArch64 also owns a 64-byte `ParentBlock`.
Its destructor clears all 64 bytes after the two child chaining values enter the
hasher, including unwinding after construction. The return temporary and the plain
arrays of the recursive helper remain outside this claim. Keyed and derive-key
readers do not enter this path.

### BLAKE3 WASM scratch

- The SIMD128 backend borrows keys and input. Its round state also carries the vector
  chaining values; it owns no separate vector CV array. It also owns transposed message
  words, and the padded last blocks of equal-length batches.
- Keyed and derive-key operations clear the round state and the message words after their last use.
- Only unkeyed batches end in a partial block, so the padded blocks are public.
- Returned chaining values remain owned by their callers. Arithmetic locals and compiler-created
  copies retain the documented machine-code evidence boundary.

### WASM register-barrier copies

- WASM has no stable `asm!`, so `ct::opaque` uses `black_box` there (owner decision, 2026-12-02).
- Each call stores one barriered word in a shadow-stack slot of linear memory: a selection mask, a
  selection bit, a window digit, or an accumulated comparison difference.
- Nothing clears these slots. Native targets hold the word in a register and create no copy.
- This adds no public secret owner or serialization path.

### BLAKE3 kernel scratch

- A kernel call owns the block words that it decodes, its padded last block, and the chaining values and
  compression output that it does not return.
- Keyed and derive-key calls clear these arrays once, after the last use. Plain calls skip the clear.
- `SecretWords` owns a decoded key or a chaining value outside the hasher, and `SecretBlock` owns a padded block.
  `Blake3XofReader` is also the last node of each hash: it owns the input chaining value and the last block of a
  chunk or a parent, and compresses in place. Each clears on drop in keyed and derive-key modes.
- The AVX2 assembly clears the message words and the state row in its frame in these modes. The AVX-512 and SVE2
  assembly keep only counters, flags, lengths, pointers, and saved registers in their frames.
- Vector kernels hold messages and states in registers. The compiler spills what does not fit, and only the
  SIMD128 backend and the NEON partial-chunk worker clear these vectors.
- Returned chaining values and XOF output remain owned by their existing callers.
  This adds no public secret owner or serialization path.

### BLAKE3 partial-chunk forest

- With NEON or AVX-512 dispatch, a streaming update can start at an empty chunk and
  hold 1 to 15 complete chunks followed by a partial chunk. Unless the complete chunks
  are one aligned subtree and the partial chunk is short, the update owns scratch for
  16 leaf and 8 parent chaining values (768 bytes).
- Keyed and derive-key updates clear every slot that shape populates on return or
  unwind, then fence. Plain updates hold chaining values of public input and skip
  the clear.
- The NEON lane worker clears its named vector working storage in keyed and derive-key
  modes. The AVX-512 lane workers have no named working owner; their register copies and
  spills retain the documented machine-code evidence boundary.
- The stack merge replaces the chaining value of each subtree in place. The partial
  chunk's chaining value is copied into the hasher's existing chunk state. This adds no
  public secret owner or serialization path.

### Password-hashing memory

- Caller-provided `Argon2Block` and `ScryptBlock` memory is `Clone`, not `Copy`.
  It holds operation state only while an operation borrows it.
- A copy of a borrowed context copies references, not password or pepper bytes.
- The operation clears every block it used before it returns.
- PHC caller-memory verification borrows the same block storage and keeps its
  computed 32-byte digest in the existing `ZeroizingBytes` stack owner. It adds
  no owned workspace or password/pepper copy. Storage from `Vec<Block, A>` stays
  owned by the caller's allocator.

### ML-DSA internal helpers

- Signing reuses the first transformed mask polynomial for the high bits after the matrix product.
  After the response consumes the mask, its first polynomial holds products and low bits.
  Both vectors clear their coefficients on drop, including on sampler failure.
- The private SHAKE256 helper borrows its output buffer.
  It copies the absorbed state into a zeroizing reader that already exists,
  then finalizes and squeezes inside that owner.
  It drops the absorbing core and the reader locally.
  It returns no state or reader that holds secret values.
- The paired mask helper builds both SHAKE256 states locally, copies them into zeroizing readers,
  and clears the local states before it squeezes. It also drops both readers locally.
- The secret-noise sampler keeps its acceptance mask with the input bit planes,
  and its accepted count with the output bit planes.
  Each fixed block overwrites every word of the input owner, which is cleared after the last block.
  A zeroizing owner holds the zero-padded last block.
  It clears the output owner on success and on exhaustion.
- On macOS and Linux AArch64, the NEON signing challenge sampler builds the unpublished challenge as bytes
  `0`, `1` and `0xff` in a zeroizing owner, then widens it into the challenge polynomial.
  The byte owner clears when the sampler returns.
- The [native residue results](secret-lifecycle.md#native-results) cover masks, NTT masks, rejected candidates,
  commitments, and hint maps in the measured macOS AArch64 stack. They do not cover every compiler-created copy.
- Copies that the compiler makes still need review for each target.

## Public authentication values

AEAD tags, HMAC tags, `Poly1305Tag`, and `Blake3KeyedHash` are visible in protocols.
They can implement `Clone`, `Copy`, raw `Debug`, or public serialization.
Where the concrete type supplies it, their verification still compares every byte.

Public keys, signatures, nonces, ciphertexts, PHC records, unkeyed hash state, `Blake3DeriveContext`,
and checksums do not own secrets.
Callers can still put sensitive data in these buffers.
`rscrypto` cannot manage memory that the caller owns.

## Explicit escape hatches

- `duplicate_secret()` creates a second secret lifetime.
- `SecretBytes::expose()` clears its source, then returns ordinary bytes.
- `SecretVec::into_unprotected_vec()` moves the allocation without clearing it.
  The caller becomes responsible for that memory.
- `SecretString::into_unprotected_string()` moves its UTF-8 allocation without clearing it.
  The caller becomes responsible for that memory.
- `serde-secrets` allows secret serialization.
- `expert::DisplaySecret` prints borrowed secret bytes on purpose.
- `as_bytes` and similar borrows expose bytes for the life of the borrow.
- `P256SharedSecret::expose_secret()` and `P384SharedSecret::expose_secret()` create a second zeroizing owner.
  The original shared secret stays live until it is dropped.

Do not log, format, or serialize a secret unless the integration needs that exact transfer.

`SecretBytes::try_fill_with` and `SecretVec::try_fill_with` give a filler direct access to the zero-initialized storage of the owner.
`SecretVec::from_vec` and `SecretString::from_string` move an existing allocation without copying or reallocating it.
These constructors create no second plaintext buffer that `rscrypto` owns.

## Changing a secret owner

A change to a secret owner needs review of `Clone`, `Copy`, `Debug`, Serde, export, allocation, comparison,
and cleanup behavior.
See [`secret-lifecycle.md`](secret-lifecycle.md) for cleanup evidence and [`constant-time.md`](constant-time.md) for timing claims.
