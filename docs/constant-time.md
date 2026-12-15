# Constant-time claims

In this project, constant time means that secret values do not change control flow,
memory addresses, or the operands of variable-latency instructions within a defined operation.
Public input lengths, algorithm parameters, target features, allocation, scheduling,
and external entropy sources can still change the time.

[`ct.toml`](../ct.toml) is the inventory of operations.
An operation has a claim only for the targets, features, compiler, linked binary,
and evidence that `ct.toml` names.
Code that `ct.toml` does not list has no constant-time claim.

## Evidence model

Release evidence combines:

- source review for secret-dependent branches, indexing, comparisons,
  and variable-latency instructions;
- differential tests that bind accelerated paths to portable Rust behavior;
- inspection of optimized linked binaries for the retained entry points;
- BINSEC proofs for declared fixed-shape kernels;
- DudeCT timing tests for declared end-to-end cases;
- Valgrind Memcheck runs of each claimed root with its secret inputs marked undefined
  ([Memcheck](#memcheck)).

The [cleanup check](secret-lifecycle.md#optimized-evidence) examines one aligned `SecretBytes<32>` destructor in the linked release IR.
It requires a zero fill, an assembly barrier that can read that owner, and a compiler fence.
The check covers retention of the stores. Timing evidence remains specific to each operation and target.

Standalone Poly1305 has a retained `authenticate_once` entry point and required native timing cases
for 64-byte and 16 KiB messages. They compare zero with random one-time keys through the production
dispatch, including the short scalar and selected bulk kernels. The entry point is checked against
the RFC 8439 vector and its pointer/output bounds. The BINSEC kernel
`mac.poly1305_authenticate.block_portable.all` proves the portable one-block update and final reduction.
`mac.poly1305_authenticate` is `ct-intended` for the one-time key and the accumulator. The message, its
length, and the tag are public. Standalone tag verification has no timing case.

SipHash (`keyed_hash.siphash`) is also in the best-effort inventory. Its harness entry `ct_entry_siphash_hash`
reaches the table hasher that `SipRandomState` builds, which hashes a length-prefixed byte key, and the
SipHash-2-4 one-shot, including the Apple AArch64 `ror` rotation. Required DudeCT cases hash a 20-byte table key
and a 16 KiB message and compare a zero key with random keys. The BINSEC kernel `keyed_hash.siphash.portable.all`
proves both hashers over a secret key and a public 15-byte input. `keyed_hash.siphash` is `ct-intended` for the key
and the keyed state.

Source code that looks branchless is not proof.
Compiler lowering, inlining, target features, and linking can change machine behavior.
For example, a checked `strict_*` operation on a secret-derived value tests that value.
RV64GC has no conditional move, so the test can compile to a secret-dependent branch.
Bounded secret arithmetic therefore uses `wrapping_*`, with the bound written at the definition,
as the Curve25519 field and scalar code does.
Evidence for the release harness does not cover a downstream binary that is compiled differently.

LLVM can also turn a masked selection back into a branch on the mask.
The binary inspection reports a conditional branch whose two paths rejoin after straight-line code
as `select_branch`, the shape of that lowering.
For the primitives under `[asm_select_branch]` in `ct.toml`, an unclassified `select_branch` fails the gate.
The scanner reads only the linked evidence binary, which retains every manifest root.
Each closure follows direct calls and tail transfers there, and a call that it cannot resolve stops the scanner.
The inspection classifies each control transfer by the forms that its ISA manual defines.
Every conditional transfer is a conditional branch: also a POWER conditional return (`bclr`, `beqlr`),
a jump through CTR (`bcctr`), a conditional trap (POWER `tweq`, IBM Z `cgrte`), and x86 `xbegin`.
A call or a jump through a register or memory is an indirect call or jump: POWER `bctrl` and `bctr`,
IBM Z `basr`, RISC-V `jalr a1` and `jr a5`, AArch64 `blraa`, and x86 far transfers.
An x86 call through a register, or through a slot in writable data such as a dispatch cache, is an indirect call.
An x86 call through a GOT slot must name its import, or the scanner stops.
A register form of IBM Z BRANCH ON CONDITION or ON COUNT with R2 zero is no transfer:
`br 0` (BCR 15,0) and `bnor 0` (BCR 14,0) serialize, and `bctr %r1, 0` only decrements r1.
A jump table is a multi-way branch, so its indirect jump is a `conditional_branch` whose slice holds the index.
This applies only when the target is an entry of read-only data at a read-only base plus the index,
with only the base and constants added: `movslq (%rcx,%rax,4), %rax`, `addq %rcx, %rax`, `jmpq *%rax`.
Any other indirect jump is an `indirect_jump` and fails the gate.
A table jump has no successors in the control-flow graph, so every slice in its function is open.

The scanner works in a closed world. It stops with status 2 on a row that it cannot model:

- Each function that a call-graph walk visits must be control-complete.
  An encoding rule finds each transfer of control from the instruction bytes, by the opcode groups of the ISA manual,
  without the mnemonic tables. Each such row needs a control rule, and a transfer that encodes its destination
  needs a mnemonic whose destination the call graph follows. A missed transfer could drop a function from a closure.
  An IBM Z `exrl` transfers when the instruction that it executes does. The linked binary holds that instruction at
  the operand. An x86 `rep retq` (F3 C3) is a return.
- Bytes that do not decode, such as `.word` data or `<unknown>` padding, pass only when no edge from the entry reaches
  them. An indirect jump can reach any row, so such bytes in its function stop the scanner.
  A table in `.text` would decode as code, so assembly keeps its constants in read-only data sections.
- In the closure of each primitive under `[asm_select_branch]`, each row must also match an explicit effect rule:
  the registers, flags, and memory that it reads and writes.
  The IBM Z `exrl` rule reads the instruction that it executes from the linked binary.
The call graph also follows a conditional transfer into another function, such as an x86 `je` tail transfer.
On RISC-V, llvm-objdump decodes each extension that the emitted LLVM IR enables, so V and Zknh code is visible.
An `asm_waiver` binds a reviewed condition to its target, primitive, function, finding kind,
and condition identity (`slice_sha256`): a digest of the backward slice of the condition in the linked binary.
A review can list `primitives` when every other field matches. The scanner checks each primitive independently.
Renewing one member splits its record if the new digest differs from another member's digest.
The slice holds every instruction whose result reaches the condition through registers, flags,
or memory inside the function, each with the placement-independent identity described below.
A load reaches the stores that can write the loaded bytes.
An access covers the bytes that its ISA manual gives, not the width of its register.
An x86 broadcast or a `{1toN}` operand reads one element, and an insert or a scalar operation reads its element.
An x86 multi-byte NOP accesses no memory, despite its operand, so assembler padding never joins a slice.
Stack slots are tracked by their offset from the entry stack pointer,
and fields read through an unmodified argument pointer by their offset from it.
Any other store that can overlap a load joins its slice.
Atomic and exclusive accesses, such as `ldaddal`, `lock xaddq`, `amoadd.w`, `csg`, and `lax`, load and store
like other accesses. A conditional store, such as `stdcx.`, `sc.w`, `stxr`, or a failed `cas` or `cs`,
may write nothing, so it never replaces the bytes of an earlier store.
If a frame address is stored, passed to a call, or used in arithmetic, every call can write the frame.
AArch64 also passes a frame address in x8, the address of a returned aggregate.

- A slice is *closed* when it ends only at function inputs, entry memory, immediates,
  and read-only data bound by contents.
  Code outside a closed slice cannot change the condition,
  so its waiver keeps matching when other code in the function or the file changes.
- A slice is *open* when a call, an instruction of unknown effect, or an indirect jump can change a value it reads.
  Enforced closures hold no instruction of unknown effect.
  Implicit register operands count as effects: `cpuid` writes eax through edx, `cmpxchg` and one-operand
  `imul` write rax or rdx, and `syscall` (x86-64) and `ecall` (RISC-V) return in rax or a0 and can write
  the memory their arguments address, as a call does. IBM Z `stfle` stores the facility list at its operand.
  A call through a register is a call on every target, also IBM Z `basr %r14, %r1` and RISC-V `jalr a1`.
  An instruction whose implicit operands the model does not know reads and writes every register.
  An open identity also binds the complete function hash, so any change in the function requires renewed review.

The *leaves* of a slice are the values that its condition starts from, other than immediates,
read-only data, and frame addresses:

- `entry <register>` and `entry memory`: a function input, or memory that no store in the function writes;
- a processor-state instruction, such as `cpuid`, `xgetbv`, `rdtsc`, `mrs`, or `stfle`;
- `call <symbol>`: the results of a direct call and the memory that it can write;
- `syscall <number>`: the same for a Linux system call whose number register holds that immediate;
- `unknown ...` and `incomplete ...`: an effect, load, or store that the model cannot follow,
  or an incomplete control-flow graph or slice.

The walk to the leaves stops at a call, because the calling convention, not the callee,
gives its argument registers.
An `[[asm_public_input]]` rule in `ct.toml` names a function on one target whose branches test only public inputs,
and the leaves that it allows. It accepts a `select_branch` finding in that function, for every primitive,
only when the rule allows every leaf of its slice. Immediates, read-only data, and frame addresses are always allowed.
A rule cannot allow an entry value, an unknown or incomplete leaf, or a call without a resolved destination,
so a function input, other memory, or another call blocks the branch.
A blocked branch needs an exact waiver.
A waiver of a branch that a rule accepts fails the verdict, because it waives nothing.

The scanner also accepts a `select_branch` finding in any function when it decides from constants alone,
such as a fixed loop counter or a fixed bit-index bound:

- Its slice is closed and has no leaves.
  The condition starts only from immediates, read-only data, and frame addresses.
- A slice instruction can supply another value when a branch decides whether it runs.
  Each such branch must also decide from constants alone, by the same rule.
  Control dependence comes from post-dominators of the function's control-flow graph,
  so an incomplete graph proves nothing.
- The exception is a branch that also decides whether the tested branch runs,
  such as the latch of a loop that holds both.
  It changes how often the tested branch runs, which is its own condition, not the value that the branch tests.

A counter that advances under an input test, or that a loop with an input bound leaves behind, stays blocked.
A waiver of a branch that this rule accepts also fails the verdict.

A count-only `asm_public_operand` rule cannot exempt a branch:
another instruction in the same function could depend on a secret while staying within that count.
Instruction identities use function-relative positions. Resolved direct transfers retain their
instruction length, mnemonic, registers, condition, and exact destination symbol and offset instead
of the placement-dependent displacement bytes.
Destinations include PLT entries and versioned symbols, such as `memcpy@plt` and
`free@@GLIBC_2.17`. A POWER call stub is named by its import, without the stub-group number that
GNU ld prefixes to it; artifact collection checks each stub's instructions, TOC slot, and relocation.
The same rule applies to resolved address references in the linked binary:
x86-64 RIP-relative operands, AArch64 `adrp`, `adr`, and literal loads, RISC-V `auipc` pairs,
POWER TOC-relative pairs and the global-entry TOC setup, and IBM Z relative-long instructions such as `larl`.
Each keeps its length, mnemonic, and registers, and replaces the displacement with a description of the target:

- code: the containing function and offset, plus the 16 target bytes for an interior of another function;
- the template of an IBM Z `exrl`: only the bytes of the instruction that it executes;
- writable data: the containing symbol and offset, only when that symbol has a stable name;
- a `core::panic::Location`: `loc`, without its file, line, or column;
- other read-only data: the stable name, if any, the offset, the size, and a digest of the allocation unit;
- a slot that the loader fills, such as a GOT, TOC, or import-table entry: the imported symbol or the described target.

A name that numbers compiler-made objects in creation order is not stable. ELF gives LLVM's private
constants a `.L` name. The MSVC map lists them bare, as `switch.table.<function>.10099` and `vtable.3`.

A location is a pointer to a `.rs` path, that path's length, a line, and a column.
Only the panic it is passed to reads it, so moving source lines or building in another checkout
changes no behavior of the reviewed code. The panic call and its condition stay bound.
Inside read-only data, each pointer that the loader relocates is replaced by the description of its target,
up to three levels deep, and each location by `loc`, so moved targets with unchanged contents keep the digest.
ELF allocation units are linker-map input sections, and Mach-O units are ld64 map atoms.
Merged string and literal sections bind only the referenced literal.
On PE, and in Mach-O artifacts without an ld64 map such as the `543fa738` baseline,
a unit runs from the nearest known object start to the next one.
Such a unit and an ld64 atom can end in alignment padding, whose length depends on where the next object is.
A reference with a known read extent binds the unit up to that extent, without the zero bytes that follow it.
A known extent is the width of an access, or an immediate length that a call receives with the address:
the address in one argument register of the target's ABI, and the length in the next one (`&str`, `&[u8]`).
The callee's LLVM IR in the artifacts' `.ll` files must give that pair the form that rustc emits for a byte slice:
a `noalias nonnull` pointer without `align` or `dereferenceable`, then an `i64`.
Another slice has `align N`, and its length counts elements, not bytes.
The length must also fit inside the object at the address. A larger value is not a byte length,
such as the `len << 1 | 1` that a `fmt::Arguments` literal passes, so the reference binds its object.
Each reference uses only its own extent, so other functions cannot change its identity.
A reference without a known extent, such as an address passed with a length in a register, binds the whole unit.
The bound never cuts a pointer slot or a location.
For writable LLVM global-merge units, the ELF symbol and its size identify each named object.
On AArch64, an identical load after a branch retains this identity only if every path preserves the page register.

A read-only LLVM global-merge unit (`_MergedGlobals`, on POWER) holds many objects.
The assembly that the same compilation emits gives each object as an alias with a size:
`.Lanon.1 = .L_MergedGlobals.2+411` and `.size .Lanon.1, 7`.
Each linked unit must match exactly one assembly unit by its bytes, except the bytes that relocations give.
Only the linked object of the assembly's codegen unit (`.file "rscrypto.<hash>-cgu.0"`) has member tables.
A unit of another object, such as the libunwind that zig links on POWER, is one allocation.
A reference then binds the object that it designates, so other functions and other objects do not change it.
A unit without exactly one match, or an assembly unit that matches two units, stops the scanner with status 2.
An address in alignment padding, or an access past the end of its object, binds the whole unit.
On POWER, a forward dataflow follows the unit's start, the raw base, through copies, constant offsets,
constant indices, and spills to the function's own stack slots. Each load or address formed from it binds
its object. A constant used only as such an index loses its immediate, which is merged-unit layout.
A value leaves the function only through the registers that its destination reads.
A direct call or a tail transfer passes the argument registers that its destination can read before it writes them.
A fixed point over the linked functions gives these summaries. An import passes the arguments of its C prototype
in the scanner's table. Any other import, and an indirect call, reads every argument register.
On POWER, a return passes r3 and r4, and an indirect jump passes every register.
On AArch64 and RISC-V, a base that a high part and its low part form binds the whole unit, unless its only
reads are accesses and its register is dead after them. A call or a tail transfer reads it only as its
destination's summary says.
A raw base that reaches any other use, an access with an unknown index, or an instruction of unknown effect
can reach any member, so it binds the whole unit. A writable merge unit binds its symbol like other writable data.
A high part (`adrp`, `auipc`, or `addis`) is described by the targets of its resolved low parts
in the straight-line code that it dominates. Its own value is a placement-dependent public address,
so a later read of its register, such as an argument register at a call, cannot depend on anything else.
Other bytes and operands remain exact, including unresolved targets, anonymous writable data,
immediates that add an offset to an address that is already formed (except member offsets into a
global-merge unit, as above), and indirect transfers.
The one exception is the symbol name that `llvm-objdump` appends to an absolute immediate:
x86-64 `# imm = 0xfffff <…>`, AArch64 `#0xffff <…>` and `// =0x10000 <…>`, and the operand of a RISC-V `lui`.
It names whichever symbol's address range contains the value, even when the value is a mask,
so the name changes when unrelated code moves. The identity drops the name and keeps the encoded value.
Names on PC-relative operands remain, because they identify real targets.
Because the identity binds read-only contents, a changed constant also requires renewed review,
even at an unchanged address. Different compiler or linker output can therefore require renewed review.
The artifact hashes retain the exact binary identity.
A waiver that matches no finding fails the verdict, but evidence collection and timing continue.
`just ct-renew` prepares the review of stale waivers and changes nothing;
see [the renewal workflow](../scripts/README.md#waiver-renewal).
The retained Linux and Windows reviews use the workflow checkout path, pinned
compiler, target flags, and native or GNU cross linker recorded with each artifact.
A Mac/Zig build can change code and function hashes, and with them the identities of open slices.
Panic locations and data placement no longer bind, so a different checkout path alone does not.
Reclassify those exact artifacts before rebinding a waiver; the review does not grant a portable hash exemption.
Artifact builds require the configured `rust-src` component and record its
source root and `std/src/lib.rs` digest. Rustc can translate standard-library
source locations to installed sources, so component presence and path affect
embedded diagnostic strings, linked addresses, and exact function identities.
Waivers distinguish public operands from existing claim exclusions and allowed disclosures. The latter
two require a reference to the existing `ct.toml` contract and do not classify the operand as public.
An exclusion cites `primitive:<id>:notes`; an allowed disclosure cites
`primitive:<id>:may_leak:<value>`, where the value must already belong to that primitive.
Other primitives report the shape for review.
If an enforced primitive shares a finding with other primitives, every affected
primitive needs a classification before the shared finding is accepted.

The enforced roots follow the claims as written.
The RSA sign and decrypt roots borrow a key that a setup entry imported,
and they create their private scratch for each call.
Separate fixture entries import and release the RSA key. The retained `ct_entry_rsa_private_key_pkcs8_roundtrip` exercises key import, full validation, and DER export.
The `rsa.private_key_material` root is the bounded same-width component-validation leaf
that its claim names, which BINSEC and DudeCT also cover.
The round-trip entry sits outside the release equality roots. Its import length comparisons have source review.
`public_len_comparison` in `ct.toml` counts them.
`unreachable_symbols` under `[asm_select_branch]` lists the import, validation, and release symbols.
The scanner fails when the linked direct-call and tail-transfer closure of an enforced root reaches
one of them, and when one of them is missing from the linked binary.
Indirect transfers inside the closure remain separate findings.

Linked disassembly must include every mapped function start. If stripped inline
tables make x86 decoding cross a function boundary, the artifact collector restarts
the matching decoder at that mapped address on the original binary. It retains the
raw dump, bounded recovery command and output, and binary hash. A missing start
after recovery fails evidence collection.
Fixed x86 GOT calls require matching instruction bytes and dynamic relocations.
POWER import-thunk resolution checks the complete supported instruction sequence,
TOC slot and named relocation. The s390x resolver checks the complete 14-byte
`LARL %r1` / `LG %r1` / `BR %r1` sequence inside `.plt`, computes its signed
halfword displacement, and requires a named `R_390_JMP_SLOT` at the resulting
slot. Missing or mismatched relocation evidence rejects artifact collection.
Exact decoder-provided PLT names take precedence over broad inferred symbol
ranges. Recognized local labels inside a mapped function remain part of that
function's body, so they cannot hide later instructions from review. Unresolved
internal destinations fail the enforced call-closure check.

Build and validate the local evidence artifacts:

```bash
just ct-artifacts
just ct-validate
```

`ct-validate` rejects generated artifacts that are missing or stale.
`just ct-full` builds the artifacts, runs the available timing checks, and writes the reports.
A claim for a target needs the evidence that `ct.toml` requires for that target.
A local host cannot stand in for another target.

For strict manifest and artifact coverage, build the artifacts, then run `just ct-validate --strict-coverage`.
This checks compiler output and coverage only.
Timing and formal evidence need their own target runs.

The portable-only BINSEC harness calls `HmacSha256::verify` after updating the MAC with six public bytes.
Its truncated case calls `HmacSha256::verify_truncated_tag_64` with the same message.
The PBKDF2 cases call `verify_password_primitive` with one iteration and the four-byte salt `salt`.
These inputs exercise key derivation and comparison. The password-policy verifier rejects these parameters before comparison.

### Memcheck

Memcheck follows the secret through the linked evidence binary, so it finds a branch that the scanner
cannot attribute to a secret. Each Linux CT lane runs Valgrind 3.28.1, which the installer builds from
its pinned source. The `[[memcheck_root]]` rows of `ct.toml` cover each root of a `ct-intended` primitive.

- A case in `src/ct_tests/memcheck.rs` marks the secret inputs undefined, calls the linked root through
  an opaque pointer, and marks the declared public outputs defined. Setup runs before the marks, or with
  error reporting off.
- Memcheck reports each conditional branch, memory address, and system-call argument that a marked bit
  reaches. A report fails the lane, unless the root declares its site: the linked function, the report
  kind, the origin, and the largest count of distinct instructions. A new secret branch in that function
  exceeds the count.
  A site with `caller` requires one call instruction in that function and one binary object.
  A site with `operand` accepts only the specified IBM Z instruction and operand.
  The `max_count_by_object` table gives the limit for a named library. Other libraries use `max_count`.
- A root names its sites through groups in `[memcheck.declassified]`. Each group gives one reason for
  its sites, for example the accept or reject decision of an AEAD open, or SampleNTT on the public `rho`.
- On IBM Z, Valgrind checks the memory operands of KM, KMA, KIMD, and PCC as it checks system-call
  arguments. The `s390x_cpacf` group declares each place where a secret enters one of them.
- Origin tracking names the source of each report. A client request is a secret mark. A stack or heap
  allocation is memory that no code wrote; such a site declares `origin = "uninitialized"`. Memcheck
  keeps one origin for each value, so an unknown origin counts as a secret.
- The runner fails when a case marks other names than `ct.toml`, or when a claimed root has no row.
- A root that Valgrind cannot execute on a target names the target and the reason in `unexecuted`.
  The report lists it. On RISC-V, Valgrind 3.28.1 does not decode MULHSU, so P-384 ECDH agreement
  has no Memcheck run there.
- Three canaries plant a secret branch, a secret table index, and a secret `write` argument.
  A lane that misses one has no evidence, so it fails.

A checked `strict_*` operation on a secret-derived value is a secret branch here, because its overflow
test reads the value. Memcheck found such operations in the P-384 inversion, the ML-DSA field
arithmetic, the portable ML-KEM base-case multiplication, and the Poly1305 block functions, so those use
`wrapping_*` with the bounds stated.
Its first runs also found variable-time compares and final subtractions on secret representatives in
the RSA public-exponent steps of private operations and on candidate scalars in P-256 and P-384 key
generation, and checked digit arithmetic in the Ed25519, X25519, and portable P-256 scalar recoding.
The portable X25519 public-key map also branched on the secret-derived `Z - Y`. Those are now branch-free.

Memcheck reads control flow and addresses only. It does not see the operands of variable-latency
instructions, so the instruction scans and DudeCT stay. Valgrind's virtual CPU hides some features,
so dispatch selects other kernels. Each report lists those features as `unexecuted_caps`: on x86-64
they include AVX-512, VAES, VPCLMULQDQ, SHA, GFNI, and ADX, and on AArch64 SHA-3 and SVE. The scans
and DudeCT remain the evidence for those kernels. `ct.toml` states why each other target has no
Memcheck lane.

### Linked-artifact review, 2026-10-18

The POWER and IBM Z preparation failures in [run 39091286840](https://github.com/loadingalias/rscrypto/actions/runs/39091286840)
invalidated 84 and 63 exact waivers, respectively. Comparison with
[passing run 38842297553](https://github.com/loadingalias/rscrypto/actions/runs/38842297553)
bound the earlier reviews at `ed86bcb3` to the linked artifacts at `c19b49bb`.
The builds used `nightly-2026-10-14`, GNU cross-linkers, and the checkout path
`/home/runner/work/rscrypto/rscrypto`.

All 84 POWER branch locators and their conditions were unchanged. The 13 enclosing
functions differed at 36 address-loading instructions. The relocated data contained
the same two 16-byte vector constants and the same panic source paths, lines, and
columns. The comparison decoded those values from both linked ELF files; it did
not infer equivalence from matching instruction counts. The existing public-input,
claim-exclusion, and disclosure rationales therefore remain applicable.

IBM Z was rebuilt in an Ubuntu 24.04 x86-64 container with the same compiler,
installed Rust sources, checkout path, GNU cross-linker, and target flags.
It reproduced the same 63 unmatched waivers as CI. All 63 locators were unchanged.
The 12 enclosing functions differed only at 61 `larl` instructions referring to
30 relocated data objects. Their complete referenced contents were identical,
including all four 4,096-byte P-256 tables, field and SHA-256 constants, RSA policy,
prime tables, DER bytes, domain strings, and panic text. No condition or index
calculation changed.

The original failure skipped the native lanes. Rebuilding Linux x86-64 at the
same checkout path exposed 64 additional unmatched waivers. All their locators
were unchanged. Seven enclosing functions differed only at 17 RIP-relative loads
or address calculations. The ten referenced data ranges were byte-identical:
RSA policy, domain strings, DER bytes, the complete small-prime table,
Miller–Rabin bases, and the one-byte value used by key consistency checks.
A fresh Linux AArch64 artifact build passed with its existing waivers.

The Windows-only [run 39094250382](https://github.com/loadingalias/rscrypto/actions/runs/39094250382)
exposed nine unmatched waivers at the same source revision. All nine locators were
unchanged. Three enclosing functions differed only at eight `lea` instructions.
The six referenced objects moved by 64 bytes: four panic locations retained their
exact source paths, lines, and columns; an eight-byte zero constant and a one-byte
value were identical. The checkout path was
`C:\actions-runner\_work\rscrypto\rscrypto`.

The reviewed linked binary SHA-256 values were:

| Target | Source | SHA-256 |
| --- | --- | --- |
| POWER | `ed86bcb3` | `45d508d40f34612142749c14599bf2821fabf8e24479b167d49104b29d2a09d1` |
| POWER | `c19b49bb` | `124bc2e4e19a03e4c0db7524ffda8acbf5a8d34a7032e8045ed96b750dce8a2d` |
| IBM Z | `ed86bcb3` | `606c5dd9071c299f6031fc9cd8dbf5c9c55ae19d04b28f318c2338321fa54d60` |
| IBM Z | `c19b49bb` | `9c4dd9424a3d479f16efedacc5ac1a513f4dfc07ff2176a259d0999b2f7d8335` |
| Linux x86-64 | `ed86bcb3` | `0674d42597af5e2a7a966fc2accb8cf80cb492e0a4f136934429454dad57321d` |
| Linux x86-64 | `c19b49bb` | `e4b65d2a609fc1d35e42696dd5dd8893872676a972989f450639736ac70d383f` |
| Windows x86-64 | `ed86bcb3` | `1f1bfc89e4e185f484db6b2eea8faef6bb9c19fcd83d9045fe3a7b37d5ad46c9` |
| Windows x86-64 | `c19b49bb` | `25e7076dd72f42a55773a8c4c9066ff29c53113a5140bdef179fba62c1a5ac40` |

The refresh changes only the reviewed function hashes and review dates in `ct.toml`.
Instruction locators, classifications, claim boundaries, and exact matching remain
unchanged. The refreshed artifacts pass the assembly scanner with no
unresolved failures. This review establishes artifact classification, not a new
native timing result.

### Identity v2 re-encoding, 2026-10-21

The address-reference identity changes every function hash, so the 457 waivers that remain
after the RSA scope change were re-encoded on the artifacts they were reviewed against:
[Constant-Time 39100887496](https://github.com/loadingalias/rscrypto/actions/runs/39100887496) at `0c959150`
for Linux, Windows, POWER, and IBM Z, its RISC-V run
[39101292966](https://github.com/loadingalias/rscrypto/actions/runs/39101292966),
and the local Apple Silicon artifact from `543fa738`.
A waiver moved to the v2 locator and hash only when its exact v1 locator and hash named the same
instruction in that artifact. Classifications, rationales, and review dates are unchanged.
With the re-encoded waivers, the v2 scanner accepts all seven artifact sets with no unmatched waiver,
the same result as v1. The re-encoding binds the existing reviews to the same binaries; it is not a
review of later source.

### Linked-artifact review, 2026-10-21

The `select_branch` waivers of all seven targets were reviewed again on the linked binaries of `0b66b4ad`,
and the x86-64 waivers again at `4266f7b5`. The RSA performance commits through `929955e7` and the
later harness changes had made 304 of the 457 waivers stale.

The new artifacts came from one Constant-Time run per architecture at `0b66b4ad`:
Linux x86-64 [39545147429](https://github.com/loadingalias/rscrypto/actions/runs/39545147429),
Linux AArch64 [39545154612](https://github.com/loadingalias/rscrypto/actions/runs/39545154612),
Windows x86-64 [39545162420](https://github.com/loadingalias/rscrypto/actions/runs/39545162420),
IBM Z [39545170015](https://github.com/loadingalias/rscrypto/actions/runs/39545170015),
POWER [39545177824](https://github.com/loadingalias/rscrypto/actions/runs/39545177824),
and RISC-V [39545184709](https://github.com/loadingalias/rscrypto/actions/runs/39545184709).
Each run failed at the stale waivers and retained its artifacts.
The Apple Silicon artifact was built locally from the clean `0b66b4ad` tree, with an ld64 map.
`just ct-renew` compared each target with the artifacts of the
[identity v2 re-encoding](#identity-v2-re-encoding-2026-10-21):

- 75 waivers still matched exactly.
- 78 waivers had an unchanged branch and condition slice and were renewed with their existing rationales.
- The other 304 stale waivers were deleted.
- All 347 enforced findings without a waiver were reviewed in their new binaries and received new exact waivers.
  Each rationale names the registers and offsets that define the condition, follows frame-slot reloads
  to their stores, and cites the source line at the reviewed revision.

Of the 347 conditions, 346 are public:

- zeroization tests that compare a buffer address with its public length;
- loop, copy, and odd-limb bounds over public limb counts;
- the PKCS#1 implicit-rejection shift bound, where the secret shift bit forms only a mask;
- the PSS unused-top-bits test and the saved DIT state;
- harness null checks;
- digit-conversion and table-length checks in the AVX-512 IFMA CRT kernel.

The remaining IBM Z condition maps the returned status to a length,
which the `opaque_success_or_failure` disclosure allows.
No reviewed condition depends on a key, limb, plaintext, or padding value. The waiver set now has 500 entries.

The IFMA kernel from `929955e7` had no reviewed linked binary before this review.
In both the Linux and the Windows x86-64 binaries, every conditional branch in its functions,
select-shaped or not, tests a public length, loop counter, iterator index, or overflow check on a public index.
The window selection had a different defect: LLVM folded each table load into the merge-masked `vporq` operand.
The architecture lets a masked memory operand skip its masked-off lanes,
so the secret window could choose which table lines were read.
`4266f7b5` passes each loaded vector through an empty register barrier, so every entry is read
with an unmasked load and the window reaches only the lane mask.
The portable selector already reads every limb with volatile loads for the same reason.
The x86-64 waivers were then renewed against Constant-Time runs
[39549084956](https://github.com/loadingalias/rscrypto/actions/runs/39549084956) (Linux) and
[39549094432](https://github.com/loadingalias/rscrypto/actions/runs/39549094432) (Windows) at `4266f7b5`:
17 renewed with unchanged slices, and one branch with renamed registers received a new waiver.

On an AWS c8i.xlarge host (Intel Xeon 6975P-C, AVX-512F and AVX-512 IFMA) at `4266f7b5`,
each `rsa_crt_pair_*` DudeCT case confirmed that dispatch selected the IFMA kernel.
The largest |t| values were 2.74 (exponent high byte), 1.44 (random exponents), and 1.52 (random inputs),
against the threshold of 10. The internal regression suite passed with native and portable dispatch,
including the comparison of the CRT pair with independent modular exponentiation.
These single-host `ct-dudect` runs are diagnostic; release evidence is the Constant-Time campaign.

At `0b66b4ad` and `4266f7b5`, the portable Montgomery code added 128-bit limb products with `strict_add`.
On x86-64 and RV64, each overflow check compiled to a branch on a carry derived from secret limbs.
No input took it, because the sum is at most 2^128 − 1, so the branch direction never changed.
These branches were not select-shaped and had no waiver. `40087b27` replaced them with `wrapping_add`
in `mont_mac`, with the bound written at the definition as [the evidence model](#evidence-model) requires.

The reviewed linked binary SHA-256 values are:

| Target | Source | SHA-256 |
| --- | --- | --- |
| Apple Silicon | `0b66b4ad` | `bd883d317f1a596c2c7241d9be21c0dd4884babdaa9a53ad0271da80957ec11a` |
| Linux AArch64 | `0b66b4ad` | `1e9ae799368916ba0d8947af4fd2fd5c542e93d239e9b97ed9ab9ea24f15b5ba` |
| POWER | `0b66b4ad` | `4e9d356652410ac1523aa261d4f242d96d503fa6f59126c06b9872e6c4bfca69` |
| IBM Z | `0b66b4ad` | `8afed39def07024d77d9384537e34dc47fc7b95c8309260e1412a8a89912fb83` |
| RISC-V | `0b66b4ad` | `863b207ed46b6ca643ac65b8df3e4395a9ff990aaf56d63589addec468812918` |
| Linux x86-64 | `4266f7b5` | `828925eba6a66dce9a31f77b145a21d7ad87e66fa065fb203c2cd5cc93fb081f` |
| Windows x86-64 | `4266f7b5` | `a68ab698ab62731e942c061bc5416f798a01dad18a113886fec646142daa3b55` |

### Condition-slice waiver identity, 2026-10-22

Waivers moved from function identity (artifact, instruction locator, and function hash) to condition identity.
Function identity made a waiver stale whenever anything in its function changed,
including the source line numbers in panic locations, which any edit above the function moves.
At `4a52f75c`, 33 of the 42 RISC-V waivers were stale; 31 of their conditions were unchanged.

The 498 waivers were re-encoded on the artifacts they were reviewed against:
[Constant-Time 39554592321](https://github.com/loadingalias/rscrypto/actions/runs/39554592321) at `6b5ea2f1`,
its RISC-V run [39555382384](https://github.com/loadingalias/rscrypto/actions/runs/39555382384),
and the local Apple Silicon build of `6b5ea2f1`.
Each identity is the slice digest of the waiver's own reviewed finding.
302 slices are closed and 196 are open.
50 waivers that covered the same condition in the same function were merged;
each merged pair had the same classification and contract, so 448 waivers remain.
With them, the scanner accepts all seven artifact sets with no stale waiver and unchanged counts.
The one exception is the vendored AArch64 Montgomery kernel, which is still in those binaries,
although `68d942e2` removed it and its two waivers.
At `4a52f75c`, 12 RISC-V waivers were stale under condition identity:
4 conditions changed, and 8 open slices bound a function that changed.

The gate also separates evidence from the verdict.
A check whose evidence is complete but whose findings fail the verdict exits with status 3.
Preparation, sealing, and timing continue,
and after all timing ends, the Constant-Time workflow's `verdict` job decides the run from every
platform's report and lists each platform's result.
A finding on one platform no longer cancels timing on the others,
and diagnostic replays run while waivers await review.

### Linked-artifact review, 2026-10-22

The RSA changes after `6b5ea2f1` made 225 of the 448 waivers stale on the seven targets:
the paired NEON CRT engine (`87022028`), the portable Montgomery rewrite (`40087b27`),
the masked blinding inverse and its new `inverse_mask` scratch field (`c33bd426`),
and the IBM Z and RISC-V hardware-multiply changes.
The new artifacts came from [Constant-Time 39835996527](https://github.com/loadingalias/rscrypto/actions/runs/39835996527)
at `21908411`, one job or prepared bundle per architecture, and from a local Apple Silicon build of the same source.
`just ct-renew` compared each target with the `6b5ea2f1` artifacts that the
[condition-slice re-encoding](#condition-slice-waiver-identity-2026-10-22) used:

- 197 stale waivers were renewed on their new conditions with rationales checked against the new binaries.
- 28 stale waivers were deleted: their branches are gone, mostly from the rewritten portable Montgomery kernels.
- 46 enforced findings without a waiver received new exact waivers.
- 46 current waivers were corrected. `inverse_mask` took field 4 of `RsaPrivateScratch`,
  so the later buffers each moved by one, and their texts named the old field for an offset.

Every renewed or new rationale names the instructions and function offsets that define the condition,
follows frame-slot reloads to their stores, and cites the current source line.
A checker confirmed each cited instruction against the new disassembly,
and the gate's scanner then accepted all seven artifact sets with no stale or unwaived finding.
466 waivers remain.

The review found one secret-dependent branch, which was fixed instead of waived.
On RISC-V, `square_wide_portable` added the low limb's carry to the high limb as a `bool`,
and LLVM compiled the add to a `beqz` on two carries of the secret limb square,
taken for about half of the limbs. `e98dd68b` keeps the diagonal step in 128-bit arithmetic, as `mont_mac` does;
the other targets compiled the old code branch-free.
The 24-digit BINSEC root of the paired NEON engine also needed an explicit exploration depth:
it is one straight path of 8,639 instructions, which the default depth cut at 1,000 (`21908411`).
All other reviewed conditions are public:
zeroization tests of public lengths and addresses, loop and copy bounds over public limb counts,
the inlined `public_len_eq` tails, the saved DIT state, the PKCS#1 implicit-rejection shift bound,
and the digit-conversion bounds of the paired NEON engine.

The same run passed every required DudeCT case on all six CI platforms:
131 on Linux x86-64, Linux AArch64, Windows x86-64, IBM Z, and RISC-V, and 126 on POWER.
`square_wide_portable` changed with `e98dd68b`, so the artifacts of
[Constant-Time 39853397151](https://github.com/loadingalias/rscrypto/actions/runs/39853397151) at `c9bd06a7`
and a local Apple Silicon build of that source were compared with this review's.
On every target, `square_wide_portable` is the only function whose pre-link object code changed.
61 waivers on POWER, RISC-V, and Linux AArch64 went stale although their functions' object code is identical;
only addresses moved, and they were renewed with their reviewed rationales.
On IBM Z, the rewrite reallocated the function's registers. Five of its six waivers received new rationales,
each instruction claim checked against the new disassembly. The sixth, the odd-chunk test of the old diagonal
loop, was deleted because that branch is gone. The new diagonal loop has no branch on a carry on any target.
x86-64 Linux, Windows, and Apple Silicon needed no change.
465 waivers remain, and the scanner accepts all seven artifact sets.

### Release review, 2026-10-23

The v0.12.0 [Release 39993945116](https://github.com/loadingalias/rscrypto/actions/runs/39993945116) reran
Constant-Time at `8818cbca`. Every required DudeCT case passed on all six CI platforms, and five artifact sets passed.
On x86-64 Linux, one waiver went stale and its branch was reported without a waiver: the outer-loop `cmpq`/`je` at
+0x4ba in `rscrypto_rsa_bn_sqrx8x_internal_x86_64_elf`.
`65b4d883` added x86-64 code ahead of the RSA assembly in the link, so the function moved 0x40 bytes lower.
Its bytes and instruction offsets are unchanged.
`just ct-renew` against the [Constant-Time 39853397151](https://github.com/loadingalias/rscrypto/actions/runs/39853397151)
artifacts found the same branch with an unchanged slice and the same open leaves.
The waiver's open slice binds the function hash, and one identity changed it: the `jrcxz` at +0x5f0 kept its
absolute destination.

The x86 scanner did not classify `jrcxz`, `jecxz`, or `jcxz` as conditional branches,
so it reported none of them and kept their encoded destinations in the function identity.
The condition slices also read only the flags for `loop`, `loope`, and `loopne`.
The scanner now treats the three count-register branches as conditional branches,
and the slices read rcx for all six forms; the `loop` forms also define it.
In the CT closures of both x86-64 artifact sets, the only such instruction is the `jrcxz` at
`src/auth/asm/rscrypto_rsa_x86_64_elf.S:2300`, now a `conditional_branch` finding that needs BINSEC review.
It ends the shift-and-add loop when the negative byte count, which comes from the public modulus size, reaches zero.
The 364 decoded `jrcxz` instructions in the four Curve25519 and Edwards25519 base-point functions lie in their
precomputed `.quad` tables, outside the scanned closures.
With the fix, the function has the same identity in the `c9bd06a7` and `8818cbca` binaries.
The waiver was renewed with its reviewed rationale on that identity, and 465 waivers remain.
The scanner accepts the release run's Linux and Windows x86-64 artifacts with no stale waiver.
Other targets have no count-register branch and are unchanged.

### v0.12.0 release qualification, 2026-10-24

[Release 40053762138](https://github.com/loadingalias/rscrypto/actions/runs/40053762138) completed at source
`9e8b827b`. Its full Constant-Time gate passed on Linux x86-64, AArch64, POWER, IBM Z, RISC-V, and Windows x86-64.
The [RISC-V CT child](https://github.com/loadingalias/rscrypto/actions/runs/40054514887) also passed.
The workflow published v0.12.0 from release commit `1c364ca5`; its source qualification predates the following
RSA public-key import and standalone Poly1305 changes.

### RSA public-key import review, 2026-10-24

RSA public-key operations now enter the Montgomery domain by a variable-time long division by the public modulus
(`src/auth/rsa_public_division.rs`). The private-key blinding and fault-check public operations call
`prepared_public_operation_with_scratch`, which keeps the precomputed `R² mod n` path, and private scratch
construction no longer copies `R² mod n`. The division is absent from every CT harness binary, so no enforced
closure reaches it. `public_montgomery_r2_into` stays in the private closure through the prepared path's scratch
binding, so its `asm_public_operand` entry still applies. The `rsa.rs` edits keep every line count, and the new
module is declared after the production items, so no later panic location moved.

The reviewed baseline is the Constant-Time run of
[Release 40053762138](https://github.com/loadingalias/rscrypto/actions/runs/40053762138) at `9e8b827b`.
The candidate artifacts were built at the CI checkout, home, and rustup paths: in an `ubuntu:24.04` container with
the GNU 13 linkers for Linux x86-64, AArch64, POWER, IBM Z, and RISC-V, and on a Windows host at
`C:\actions-runner\_work\rscrypto\rscrypto` with `C:\Rust` as the Cargo and rustup home.
The pre-link object diff changes only `private_operation_from_scratch_encoded`, `RsaPrivateScratch::new`, and
`diag_rsa_caller_random_signing_success`; `public_operation_with_scratch`, `public_operation_with_arithmetic_scratch`,
and `split_limb_scratch` now inline into `prepared_public_operation_with_scratch`.

- In `private_operation_from_scratch_encoded`, the `set_one` and `public_len_eq` conditions are renewed with
  offset-free rationales. The inlined clears after the public operation are gone, because both public operations
  are now calls; their waivers are retired.
- The `public_operation_with_scratch` output-clear waiver of each target moves to
  `prepared_public_operation_with_scratch`, with the same condition on the output pointer and length.
- Other stale waivers have unchanged conditions in functions whose identity moved: AArch64 MachineOutliner
  renumbering, POWER merged-constant digests and PLT call encodings, decrypt roots that inline the changed code,
  and two RISC-V slices in which a `lui` immediate keeps the disassembler's nearest-symbol annotation.

Nine waivers are retired and 456 remain. The scanner accepts the candidate artifacts of all six CI targets with no
stale waiver and no unwaived enforced finding. On Apple Silicon, 16 waivers were already stale in a local build of
`9e8b827b` at another checkout path; their open slices bind path-dependent data, so they are unchanged here.
The three Apple waivers that this change affects bind closed slices. The CI Constant-Time run remains the gate.

### October 24 compiler review

The dependency refresh selects `nightly-2026-10-24`, rustc `48f4b05538b8` with LLVM 23.1.4.
A fresh Apple Silicon release harness exposed 18 stale conditions: two P-256 ECDH conditions changed with
register and stack allocation, and 16 RSA conditions were already unmatched in the retained L3 Apple artifacts.
All 18 were reviewed against the current linked instructions and source ownership before renewal.
The RSA review follows output-pointer and scratch-buffer ownership through conservative alias leaves, public
modulus and output widths, fixed-pattern digit positions, and saved PSTATE.DIT. The ECDH conditions test the
harness output pointer and the alignment tail of its fixed-size shared-result clear.

The manifest retains 456 waivers. The new Apple scan reports no stale waiver, blocking finding, or unwaived
failure. This is compiled-code review, not native timing evidence. Full Constant-Time qualification of the
updated source was pending at that point. The local review decisions and linked disassembly identities are retained in
`benchmark_results/qualification-v013-20261024/apple-ct-renewal/`.

### Final-source condition review, 2026-10-24

The updated source required another review of 109 exact condition identities: 24 on Linux AArch64,
28 on POWER, 19 on IBM Z, 11 on RISC-V, and 27 on Linux x86-64. Each renewal follows the current
linked operands, saved metadata, frame ranges, and intervening call contracts. Cleanup conditions
retain their public pointer and length classification; PSS bit masks, RSA fixed-window tails, IFMA
table bounds, and harness output guards retain their existing scope. The review also classifies one
new POWER branch on the second half of a public P-256 curve-equation comparison. Secret scalar
construction follows public-point validation and does not feed that condition.

The manifest now has 457 waivers. This changes exact artifact identities and adds that one public
point-validation condition; primitive claims, exclusions, allowed disclosures, and gate thresholds
stay unchanged. The review inputs, individual decisions, linked binaries, and fresh scanner reports
are retained in `benchmark_results/qualification-v013-20261024/ct-*-renewal/` and its `zeroization/`
subdirectory. The Linux x86-64 probe retains its dirty transfer provenance; its production Rust source
matches the final source, while omitted benchmark records and fuzz corpora were not build inputs.
These static reviews do not substitute for the complete native Constant-Time workflow.

### Final CI artifact binding, 2026-10-24

The complete CI artifacts exposed 25 remaining open Linux x86 identities and 18 Windows identities.
Both targets completed every required native timing case. Their assembly findings still blocked the
full-report verdict: per-platform workflow steps intentionally retain evidence after findings, and
the final workflow gate decides qualification. A successful collection step is not a passing CT report.

The Linux instructions and public operands match the reviewed probe. The differing 21 panic
`Location` constants retain their source suffix, line and column; only the checkout/toolchain path
prefix changes. Every constant was resolved through the ELF loader relocation before comparison.
Windows also moves the P-256 output and result-clear frame slots. The review traces the caller output
pointer separately from the 32-byte result/secret and 136-byte public-key objects, and preserves the
four duplicate cleanup identities. All 43 conditions were reviewed against the actual CI artifacts.
Fresh scans of both targets have no stale waiver or unresolved enforced finding. There are still
457 waivers; primitive claims, required cases, thresholds and disclosures are unchanged.

The final-source record is
`benchmark_results/qualification-v013-20261024/ct-final-baseline/manifest.json`.
It owns the pass/fail verdict, exact source and execution commits, manifest hash, compiler, native
workflow/child runs, report completeness and archive hashes for the six required targets. Qualification
requires a complete all-target workflow with RISC-V required and passing full reports, not collection
job status alone. Individual condition reviews and their scope remain in the same campaign's
`ct-ci-*-renewal/` and `zeroization/ct-ci-cleanup-renewal/` records.

### Completed final-source qualification, 2026-10-24

[Constant-Time 40135118601](https://github.com/loadingalias/rscrypto/actions/runs/40135118601) passes the full report gate at `2622c4a9`, with RISC-V required.
The [RISC-V child](https://github.com/loadingalias/rscrypto/actions/runs/40135843390) also passes.
All six full native reports are complete, have zero failures,
and retain verified compiled artifacts, raw timing CSVs and stdout.
Their 793 required target/case results pass: 133 per target except POWER, which requires 128.
The canonical baseline manifest above retains each archive, report,
linked-binary and provenance hash with the exact compiler and source identity.

Two supplemental physical Apple Silicon Poly1305 cases also pass at that source:
64-byte and 16 KiB authentication with zero versus random one-time keys,
20,000 samples each at threshold 10.
The owner accepted the recorded host load and noise.
The retained binary, disassembly, raw samples and host observations are in `benchmark_results/qualification-v013-20261024/apple-poly1305-ct/`.
These cases do not constitute full Apple CT qualification,
cover arbitrary secret messages or standalone verification,
or promote Poly1305 beyond its existing best-effort inventory.

### Retained-provider Apple condition review, 2026-10-26

One fresh Apple Silicon artifact build of the retained working tree reproduced the 16 stale RSA
waivers and 16 unwaived enforced findings from the October 25 checkpoint. Each condition was reviewed
against its linked instructions and source ownership. Twelve slices match the primary reviewed
baseline. The remaining checks cover output-clear metadata, the PSS public bit count, and the saved
DIT state, whose stack slot moved from `sp+0xa0` to `sp+0xc0`. Conservative alias leaves resolve to
separate scratch or output allocations; no reviewed branch depends on secret contents.

The 16 exact bindings and their source references are renewed. The generated-code scan and artifact
validation pass on the same binary, with zero stale waivers and zero unwaived blocking findings.
All 457 waivers remain; claim scopes, required cases, thresholds, and other targets are unchanged.
This is static evidence for `aarch64-apple-darwin`, the pinned compiler, and this effective source.
Final native timing, Linux execution, whole-call stack bounds, and composed secret-lifecycle
qualification remain open. The source patch, input hashes, individual decisions, original failure,
unchanged compiled artifacts, and passing reports are retained in
`benchmark_results/provider-ct-review-20261026/`.

The subsequent native Apple capture passes the three required paired RSA CRT cases:
fixed versus random exponents, fixed versus random inputs, and exponent high-byte classes.
Each retained stderr identifies `neon-pair`. The exact executable
(`526dc6265606a0c5522cc61915e4d36bbcc03af56323dd67216e594f5e0e5510`), disassembly,
raw samples, complete reports and compiler provenance are retained in
`benchmark_results/provider-gap2-g1d-20261026/mac-core-ct/`.
This supplies the scoped paired-kernel timing evidence. Later AES-GCM changes still require
fresh combined qualification; this capture does not qualify the current working tree.

### Borrowed-state Apple checkpoint, 2026-10-27

The isolated AES-GCM correction checkpoint passes the complete 133-case Apple CT gate with
zero blocking findings. Its 16 RSA condition bindings were renewed after comparing all seven
affected instruction streams byte for byte. The 20 differing resolved `Location` constants
change only the checkout filename prefix; source suffixes, lines and columns match. Claim
scopes, required cases and thresholds are unchanged. The individual decisions, decoded constants,
artifacts and complete reports are retained in
`benchmark_results/provider-gap2-g1d-20261026/cleanup/borrowed-state/mac-ct-renewal/` and
`benchmark_results/provider-gap2-g1d-20261026/cleanup/borrowed-state/mac-ct-qualified/`.

This checkpoint precedes the final safety-comment placement and x86 test-fixture correction.
The final provider resource executable, LLVM IR and assembly are byte-identical to the reviewed
version, which preserves that artifact's copy evidence. It does not rebind the CT report to the
final source. Final-source Apple CT binding and complete Linux native CT qualification remain open;
the interrupted Linux captures are not passing reports.

### RSA blinding-cache renewal, 2026-10-27

[Constant-Time 40607022402](https://github.com/loadingalias/rscrypto/actions/runs/40607022402) at `41d76d58`
passed every required DudeCT case on all six CI platforms: 134 each on Linux x86-64, AArch64, Windows x86-64,
IBM Z and RISC-V, and 129 on POWER. That includes the diagnostic cached-blinding case. The verdict failed only on
stale generated-code waivers. The last passing verdict was at `2622c4a9`. `d4187d14` and `41d76d58` changed or moved
RSA code on every target. `d4187d14` renewed only the Apple waivers, so the CI targets had been stale since then,
not only RISC-V.

`just ct-renew` compared each CI target with its `2622c4a9` artifacts, and a local Apple build at `41d76d58` with the
Apple artifacts of the borrowed-state checkpoint.

- 116 waivers kept an identical condition slice and identical open leaves (call addresses ignored):
  Apple 16, AArch64 Linux 20, POWER 13, x86-64 Linux 21, Windows 12, RISC-V 8 and IBM Z 18.
  The Apple functions' pre-link object code differs only in relocation names.
- 19 slices changed only in placement:
  - Windows 1: a 24-byte rodata atom now holds the same SHA-256 DigestInfo prefix bytes.
  - RISC-V 3: `auipc` page offsets and disassembler annotations on unchanged `lui` immediates.
  - POWER 15: PLT stub displacements and rodata-block offsets. The SHA-256 initial state and the P-256 `FIELD_R2`
    constant are byte-identical, and the functions are instruction-identical apart from TOC offsets.
- AArch64 Linux reflects `d4187d14`'s five-bit window rewrite.
  - Three waivers have new rationales:
    - the zeroize tail in `prepared_public_operation_with_scratch`;
    - the two FEAT_DIT restore branches, now reached through one spilled flag at `sp+0xa4`.
  - Three waivers are new:
    - the public `exponent.get` bound in the five-bit loop;
    - the public-length tail of `private_select_window_power_portable`;
    - the out-of-line `public_len_eq` length test.
  - Three waivers were deleted: two restore branches that no longer exist, and `public_len_eq`'s former inlined copy.
  - A reaching-definitions pass confirmed that only the DIT flag reaches the spill slot.

The scanner accepts all seven artifact sets, with no stale waiver and no unwaived finding.
The decisions, review records and renewal tools are in `benchmark_results/rsa-cache-ct-20261027/`.
Two scanner limits surfaced:
- the POWER slice model does not treat `vcmpequb.` as writing CR6;
- slices keep raw PLT-stub displacements, so code placed earlier in the link stales a waiver.

### Owned x86-64 RSA Montgomery kernels, 2026-10-28

Owned inline-assembly kernels in `src/auth/rsa_x86_64_mont.rs` replace the adapted AWS-LC x86-64 RSA
Montgomery assembly on Linux and Windows. The two x86-64 Linux `select_branch` waivers on
`rscrypto_rsa_bn_sqr8x_mont_x86_64_elf` and `rscrypto_rsa_bn_sqrx8x_internal_x86_64_elf` were deleted with
those functions. The scanner's `select_branch` test finds no select-shaped branch in the new kernels. Each of
their conditional branches closes a loop over a count derived from the public limb count; the diagonal pass
ends its loop with `jrcxz` on that count. Secret limbs reach only MULX, the ADCX, ADOX, ADC and SBB carry
chains, and the masked final subtraction. In the x86-64 Linux and Windows artifacts, the scanner reports
11 `conditional_branch` findings in the kernels, one per loop, and 2 `register_indexed_memory` findings: an
address formed from the limb count.

[Constant-Time 40638256446](https://github.com/loadingalias/rscrypto/actions/runs/40638256446) at `07bf7c9c`
passed every required DudeCT case: 134 each on Linux x86-64, AArch64, Windows x86-64, IBM Z and RISC-V, and
129 on POWER. The verdict failed only on stale generated-code waivers: RSA on every target, plus two POWER
P-256 ECDH conditions.
`just ct-renew` compared each CI target with its `41d76d58` artifacts from the
[blinding-cache renewal](#rsa-blinding-cache-renewal-2026-10-27). It compared a local Apple build at
`07bf7c9c` with the Apple artifacts at `41d76d58`.

- 94 waivers kept an identical condition slice and identical open leaves (call addresses ignored), and were
  renewed with their rationales: Apple 16, AArch64 Linux 13, POWER 4, x86-64 Linux 20, Windows 12, RISC-V 11
  and IBM Z 18. Their open slices bind functions that moved, or that pass shifted `rsa.rs` panic locations.
- 14 POWER slices changed only in one merged-data digest: 13 in `ct_entry_rsa_pkcs1v15_decrypt_fixed_blinding`
  and 1 in `ct_entry_p256_ecdh_agree`. Both functions' pre-link object code is identical. The 32729-byte
  `.data.rel.ro` unit at `0x100260` differs in 141 bytes (`+5192..+19880`). Each is in the line field of a
  panic `Location` record, which moved with the `rsa.rs` lines. The slices read none of those bytes, and the
  SHA-256 initial state at `+20016` and `+20032` is byte-identical.
- 2 waivers have new rationales, because the owned-kernel dispatch reallocated registers:
  - x86-64 Linux `mont_mul_cios`: the limb count moved from r15 to r13 and the branch from `+0x1a6` to `+0x194`.
  - Windows `private_exponentiate_window`: the frame grew from `0xd8` to `0xe8`.
- On Windows the kernels now build, so `mont_mul_cios` inlines the portable CIOS loop. Its odd-limb branch has a
  new waiver, which replaces the deleted `mont_mul_cios_portable` waiver.

455 waivers remain, and the scanner accepts all seven artifact sets with no stale waiver and no unwaived
finding. The renewal records and decisions are in `benchmark_results/rsa-x86-ct-20261028/`.

### ChaCha20Rng tier B, 2026-10-28

`rng.chacha20` now requires the tier-B profile. The linked-image entry `ct_entry_chacha20_rng_fill` runs
construction, one fill, and drop through the dispatched ChaCha20 kernel. The BINSEC leaf
`rng.chacha20.fill.portable.all` runs the same generator state machine over the portable kernel, because
symbolic execution does not model runtime dispatch: seeding, the first refill (eight blocks), key
replacement, a 32-byte output copy and clear, and drop. BINSEC reports `secure` on x86-64 Linux and AArch64
Linux, with one path explored to completion (depth 10769 and 8915). The accelerated kernels keep the AEAD
evidence.

In the local Apple build, the scanner reports no finding in the new entry. One RSA waiver went stale:
`encode_pss_with_mask::<Sha256>` at `+0x240`. Its condition slice and seven open leaves are identical, and the
function's 187 instructions differ only in relocated data-page and call-target immediates: code added to the
harness since the review (this entry and the ECDSA cross-hash signing paths) moved the link layout. Its
`slice_sha256` was renewed.

Code added to the harness since `5af28f8e` (this entry and the ECDSA cross-hash signing paths) moved the
link layout on every Linux target except x86-64. [Constant-Time 40759652685](https://github.com/loadingalias/rscrypto/actions/runs/40759652685)
at `3b5ae581` and [Constant-Time 40769987250](https://github.com/loadingalias/rscrypto/actions/runs/40769987250)
at `6c6bbc7f` found the resulting stale waivers. At `6c6bbc7f`, after the first renewal, the verdict passed
x86-64 Linux, Windows x86-64, RISC-V and IBM Z. `just ct-renew` compared each target with its last passing artifacts
(Constant-Time 40721967331 at `5af28f8e`). The scanner reports no finding in the new entry on any target.
73 waivers are renewed, all RSA except one P-256 ECDH condition on POWER:

- 54 kept an identical condition slice and identical open leaves (call addresses ignored): AArch64 23, IBM Z 14,
  POWER 13 and RISC-V 4.
- 5 differ only in relocations: RISC-V `auipc` page offsets, a `jalr` displacement to the same callee, and
  `lui` nearest-symbol annotations (3); an AArch64 `movk` annotation (1); and POWER PLT call displacements to
  the same `memset` and `memcpy` (1).
- 14 POWER slices (13 in `ct_entry_rsa_pkcs1v15_decrypt_fixed_blinding`, 1 in `ct_entry_p256_ecdh_agree`)
  differ only in offsets into the merged `.data.rel.ro` unit, each 64 bytes higher: the unit moved from
  `0x100260` to `0x1001e0`. The SHA-256 initial state at `+20016`/`+20032` (now `+20080`/`+20096`) and the 64
  P-256 bytes at `+19920` (now `+19984`) are byte-identical in the two linked binaries.

With the renewals, all four artifact sets scan with no stale waiver and no unwaived finding.
The review also updated 43 source references after the harness change moved their lines by 27.
[Harness at the reviewed revision](https://github.com/loadingalias/rscrypto/blob/6c6bbc7f2c272acc82e0019214d6fee7dbbc0569/tools/ct-harness/src/lib.rs)

### AES/TLS generated-code review (2026-11-02)

The full Constant-Time campaign at `06f36da0` exposed stale condition reviews after the AES/TLS and earlier
cleanup changes. The review covers the exact linked artifacts for Linux x86-64, Windows x86-64, Linux
AArch64, POWER, IBM Z and RISC-V, plus a local Apple AArch64 build of the same source. The IBM Z artifact
was prepared for native execution; cancellation of the campaign left its timing qualification incomplete.

The review replaces 137 stale primitive/condition bindings with 141 current bindings. All are public
conditions except the existing IBM Z RSA opaque success-or-failure disclosure, which keeps its original
contract. No primitive claim, exclusion, sampling requirement or timing threshold changes.

- The outlined SHA-256 secret finalizer has a constant-false cleanup-tail condition on x86-64 and POWER.
  Its former `finalize_secret` bindings are retired. The corresponding Linux AArch64 sites disappeared.
- The Linux AArch64 fixed-size clearing path changes inlined RSA cleanup. Its selectors use allocation
  descriptors, public lengths and alignment; the reviewed clear body loads only descriptors and writes
  literal zeros. Saved output descriptors and cleanup pointers remain disjoint from hash and output buffers.
- PSS mask conditions compare the public output bit length with `em_bits`. The review follows their current
  registers and protected stack slots, including changed Apple and RISC-V frames.
- The other renewed conditions retain their reviewed public loop bounds, modulus geometry, processor DIT
  state or existing disclosure. Complete-function checks resolve changed PLT references, consumed constants
  and Rust source-location records against the linked images rather than nearest-symbol annotations.

The review records, complete-function checks, current decisions and frozen artifacts are retained locally in
`benchmark_results/tls-aes-closure-20261102/ci-followthrough/`. The Apple review uses fresh current reaching
definitions; its available older baseline does not establish the current condition identities. Static acceptance
does not substitute for a passing full native campaign on the committed manifest.

### Full Apple qualification, 2026-11-03

The local full Apple gate passes at production commit `6926f298`, with sixteen
freshly reviewed Apple RSA condition bindings overlaid in `ct.toml`. The exact
checkout is `/private/tmp/rscrypto-gap2-ct-6926f298`, using `nightly-2026-10-24`
on the physical Apple M1 Pro. No production operation, claim, exclusion,
sampling requirement, or threshold changed.

All 135 required cases pass, with 4,024,528 raw samples. The largest absolute
t-statistic is 3.803, below the unchanged threshold of 10.
Strict artifact validation and the zeroization sentinel pass. The scan retains
78 accepted findings, zero stale bindings, and zero blocking findings.
The 7,242 remaining review warnings stay visible under the existing Apple
policy; native BINSEC is unsupported for Mach-O. This is the complete configured
Apple evidence gate, not a formal proof of every instruction.

The sixteen conditions use public output lengths, alignment, fixed-pattern
indices, PSS bit lengths, or saved PSTATE.DIT. Their reviews trace saved frame
slots and the ranges passed to intervening callees. Historical raw artifacts
were unavailable, so the review establishes current operands directly and makes
no baseline-equivalence claim. `ct.toml` retains the exact condition identities
and rationales; no waiver was added or removed.

Raw artifacts, current function excerpts and slices, per-condition decisions,
commands, hashes, source identities, and the quiet-host receipt were kept in the
untracked local directories
`docs/tasks/evidence/gap2-20261103/apple-condition-review/` and
`docs/tasks/evidence/gap2-20261103/apple-ct-qualified/`, beside the original
complete report with sixteen stale bindings in `apple-ct/`. Those directories
were deleted on 2026-11-10; regenerate the evidence before a claim relies on it.
See the
[resource record](provider-resource-evidence.md#cleanup-and-timing) for scope.
Owner-confirmed green workflows were accepted without polling. ML-DSA standard
signing retains its variable-retry exclusion; G1-D traffic qualification remains
deferred.

### Immediate-symbol re-encoding, 2026-11-04

At `813111b8`, six RISC-V RSA waivers went stale with no change to their code.
[Constant-Time 41775480473](https://github.com/loadingalias/rscrypto/actions/runs/41775480473)
and its RISC-V run [41776457804](https://github.com/loadingalias/rscrypto/actions/runs/41776457804) failed on them.
`ct_entry_rsa_pkcs1v15_decrypt_fixed_blinding` and `public_montgomery_r2_into` had the same instructions
as in the reviewed artifact. Their identities differed only in the symbol names that `llvm-objdump`
printed for two `lui` constants, for example `lui a1, 0x33333 <Projective::add+0x841>`,
which became `+0x869` when unrelated code moved.
The identity now drops those names, as described [above](#evidence-model).

Nine waivers were re-encoded on the artifacts they were reviewed against:
[Constant-Time 41534007498](https://github.com/loadingalias/rscrypto/actions/runs/41534007498) at `6926f298`,
its RISC-V run [41535692403](https://github.com/loadingalias/rscrypto/actions/runs/41535692403),
and the local Apple Silicon artifact from the 2026-11-03 full Apple qualification.
Six are the stale RISC-V waivers. Three are AArch64 Linux waivers in
`private_exponentiate_representative_with_scratch`. Their open slices bind a function whose `and` and
`movk` constants carried such names.
A waiver moved to its new identity only when its exact old identity named the same finding in that artifact.
The other 471 identities, classifications, rationales, and review dates are unchanged.
With the re-encoded waivers, the scanner accepts all seven reviewed artifact sets and the failed `813111b8`
RISC-V artifact with no stale waiver and no unwaived enforced finding.
The re-encoding binds existing reviews to the same binaries; it is not a review of later source.

The CT run at `27778fe7` ([41886090934](https://github.com/loadingalias/rscrypto/actions/runs/41886090934))
then showed stale waivers on x86-64 Linux (4), Windows (4), AArch64 Linux (32), and POWER (29),
while RISC-V and IBM Z passed. They date from `813111b8`; that commit's CT runs were cancelled
before their verdict jobs. Two of the causes were placement: POWER calls name their PLT stub as
`0000004f.plt_call.free@@GLIBC_2.17`, and AArch64 and POWER call versioned PLT entries, but the
identity looked such a destination up without its version, so the call stayed byte-exact.
The identity now resolves those destinations as described [above](#evidence-model).
26 AArch64 Linux and 26 POWER waivers moved under the same rule as the first re-encoding,
on the same reviewed artifacts; the other 428 identities are unchanged.
Most of the remaining staleness came from two code changes in `813111b8`, which `a0894a0d` and
`9c887998` remove: every inlined capability check copied the whole `Detected` value onto the stack,
and the AArch64 DIT guard no longer folded a compile-time DIT target.
On a same-path Apple build of `9c887998`, one waiver remained, in a function whose only change is an
unresolved `adrp` page; its slice and open leaves are unchanged, and it was renewed by review.

On x86-64, the slices of 47 Linux and 32 Windows waivers contained `nopw` padding that the memory model
read as an access at an unknown address. With padding removed from slices, those waivers moved under the
same rule. Against [Constant-Time 41899140228](https://github.com/loadingalias/rscrypto/actions/runs/41899140228)
at `a0894a0d`, two waivers per x86-64 platform then had unchanged slices in changed functions:
`ct_entry_p256_ecdh_agree` and `mont_mul_cios`. Their functions differ only in the capability-cache check,
its cold initializer, padding, and the branch targets that the longer check shifts. Each open leaf maps to the
same callee or import, except the initializer, which receives only the static cache. Those four waivers were
renewed by review, with the three instruction offsets that their rationales cite updated.

The lock-free capability cache calls detection directly, so `detect_uncached` is now inside the enforced
call closure of the P-256 ECDH and RSA roots; std's `OnceLock` had reached it only through an indirect call.
Its eight `select_branch` conditions on each x86-64 platform test CPUID leaf limits, CPUID and XCR0
feature bits, the CPU family, and the Intel hybrid-model bitmap. With implicit register operands modeled,
each slice ends at `cpuid`, `_xgetbv`, constants, or frame bytes stored from them; the Linux
`ARCH_GET_XCOMP_PERM` system call writes only its own permission word. The function's only argument is
its result pointer, which no condition reads. Each condition has a public waiver per affected primitive:
32 waivers, bound to the slices in the `a0894a0d` CI artifacts.

On AArch64 Linux, against [Constant-Time 41901417425](https://github.com/loadingalias/rscrypto/actions/runs/41901417425)
at `9c887998`, seven waivers in `ct_entry_rsa_pkcs1v15_decrypt_fixed_blinding`,
`private_exponentiate_representative_with_scratch`, and `P256EphemeralSecret::diffie_hellman` were stale.
Their functions differ only in the `DataIndependentTiming` guard: the owned FEAT_DIT cache byte and its
present bit replace std_detect's cache word and feature bit 8, and `probe_and_cache_dit`, which takes no
argument and writes only that byte, replaces `detect_and_initialize`. Six slices are unchanged; in the
seventh, the DIT-restore flag test is `cbz` instead of `tbz #0` on a flag that is only 0 or 1.
The four rationales that described the old guard were rewritten from the new code, and all seven renewed by review.

On POWER, against Constant-Time 41899140228 at `a0894a0d`, 19 waivers in the RSA decrypt entry, the RSA
private exponentiation and its workspace, and P-256 ECDH agreement were stale. The merged read-only unit
that their TOC references address, an anonymous `.data.rel.ro` `_MergedGlobals` block, lost the
`/proc/self/auxv` string, so its size and digest changed and offsets into it moved by 16. The functions
differ only in those constant references, and each reviewed slice differs at most in them: five are unchanged,
and in fourteen every changed node is that unit's descriptor or an offset immediate into it.
Read-only constants are public, the open leaves name the same callees, and no rationale cites a changed
immediate, so all 19 were renewed by review at their reviewed branch offsets.
On RISC-V, against that run's RISC-V run [41900798362](https://github.com/loadingalias/rscrypto/actions/runs/41900798362),
five RSA decrypt waivers were stale because one `auipc a6` page moved; the tool keeps that high part exact
because later calls may read `a6` as an argument. With its `addi` low part, it addresses
`Sha256::compress_blocks_portable` in both builds; four slices are unchanged and the fifth differs only in
that page, and the five were renewed by review.

### Direct-dispatch closure review, 2026-11-05

`9cc887eb` replaced std's `OnceLock` caches with the crate's lock-free `OnceCache` and made dispatch calls
direct. Against [Constant-Time 41973426452](https://github.com/loadingalias/rscrypto/actions/runs/41973426452)
at `21824d5f`, this staled waivers and widened enforced call closures.

Every inlined SHA-256 dispatch check now reads the cache's state byte and compares it with 2, where std's
state word was tested for zero (x86-64 `movzbl`/`cmpb`, AArch64 `ldarb`/`cmp`, RISC-V `lb`/`li`/`bne`).
The longer check moves later code. For that reason 25 waivers were stale: 8 on x86-64 Linux and 5 on Windows
(RSA OAEP decryption, PKCS #1 v1.5 signing, and PSS encoding), 6 on AArch64 Linux (OAEP decryption and PSS
encoding), and 6 on RISC-V (`Sha256::update_impl` for five primitives, and PSS encoding). Except on IBM Z,
each condition keeps its instructions and open leaves. Four x86-64 Linux slices, two Windows slices, and the RISC-V `update_impl`
slice list them in a different order, and the RISC-V PSS slice also differs in two `auipc` pages whose loads
still read the SHA-256 initial hash words. The AArch64 PSS-encoding function has a new frame and register
allocation, so its two rationales were rewritten from the current code. On IBM Z (`lb`/`llcr`/`cijlh`), 6 waivers
in the same three functions were stale. Three slices are unchanged; the other three reach the dispatch check
itself, whose state byte and argument-free `OnceCache::initialize` call replace std's state word and initializer,
while the condition's own operands are unchanged. All 31 were renewed by review, with their cited offsets
updated.

With direct calls, `detect_uncached` and `OnceCache::initialize` reach more primitives. On x86-64, the eight
detection conditions classified on 2026-11-04 now also reach 7 more primitives on Linux and 18 on Windows;
each received a public waiver per primitive on its reviewed slice, 56 and 144 waivers. On RISC-V and IBM Z,
conditions are new to the closure: the SHA-256 kernel choice in `OnceCache<sha256::Entry>::initialize`
(5 primitives each), the `riscv_hwprobe` bundle test in `detect_uncached` on RISC-V (13 primitives), and five
`getauxval` HWCAP and STFLE facility tests in `detect_uncached` on IBM Z (16 primitives). They test only
kernel-reported, hardware, or cached capability bits, and 103 public waivers cover them.
With these waivers, the scanner reports no stale waiver and no unwaived enforced finding on the run's
x86-64 Linux, Windows, AArch64 Linux, and IBM Z artifacts.

On POWER, the 19 waivers renewed on 2026-11-04 were stale again for the same reason: the merged read-only
`_MergedGlobals` unit shrank from 32,707 to 32,697 bytes, so its digest changed and offsets into it moved.
The functions and slices differ only in that unit's descriptor and offset immediates; five slices are
unchanged, no rationale cites a changed immediate, and the open leaves name the same callees. On RISC-V, the
same five RSA decrypt waivers were stale because the same `auipc a6` page moved; with its `addi` low part it
still addresses `Sha256::compress_blocks_portable`. These 24 waivers were renewed by review at their reviewed
branch offsets, and the POWER and RISC-V artifacts then also report none. The POWER cause is CT-TOOLING (a).

Constant-Time 41988218703 at c55dad7d, which adds the composite ML-DSA signatures, made 25 of these waivers
stale again without changing any condition: 19 on POWER, where the merged read-only unit's content digest
changed, and 6 on Windows (the IFMA `build_table` conditions), where 24-byte constants that `leaq` addresses
changed content. Every reviewed branch kept its offset, and its slice is identical except for those constant
descriptors. They were renewed by review; the scanner then reports no stale waiver and no unwaived enforced
finding on all six CI platforms. Constant descriptors that hash placement-dependent bytes remain CT-TOOLING (a):
each change to read-only data can repeat this renewal.

The local Apple artifact had 16 stale RSA waivers at `7cfd08f1` and the same 16 at `836f7a57`, both built
in the main checkout. These waivers bind open slices, so each also binds its enclosing function. Since their
2026-11-03 and 2026-11-04 reviews, those functions changed only in relocated constant addresses: the 24-byte
`panic::Location` arguments of their panic calls and, in `encode_pss_with_mask::<Sha256>`, one data-page
`adrp`. A `Location` holds a pointer to its file name, so its content digest moves with placement and with
the checkout path. Fifteen slices are unchanged at their reviewed offsets. The reviewed artifact for the
`encode_pss_with_mask::<Sha256>` waiver was not retained, so it was reviewed again: the instructions its
rationale cites are unchanged. All 16 were renewed on 2026-11-05; the cause is CT-TOOLING (a).

### Placement-independent data identity, 2026-11-06

[Constant-Time 42163391026](https://github.com/loadingalias/rscrypto/actions/runs/42163391026) at `ed0c66a7`
failed on Windows: six `rsa_x86_64_ifma::build_table` waivers were stale, with unchanged slices.
Their functions differed only in three 24-byte `panic::Location` constants. The file name that each
location points to was byte-identical; only the alignment padding after it changed, from 3 to 4 zero bytes,
because a PE unit ran to the next object start. These waivers had been renewed by review twice before for
the same cause, and the POWER, Apple, and RISC-V renewals of 2026-11-04 and 2026-11-05 had causes of the
same kind: the merged-unit digest and its offsets, location contents, and an `auipc` page kept exact.
This record removes that cause, recorded above as CT-TOOLING (a).

The identity now follows the rules [above](#evidence-model): locations describe as `loc`, inferred bounds
drop trailing padding, read-only global-merge units split into members (with a POWER dataflow for bases,
indices, and spills), and resolved high parts are described. Two latent defects are also fixed. Thread-local
template extents (`.tbss`, `.tdata`) and relocation input sections overlap ordinary data addresses and could
hide the extent that contains an address; they no longer form data extents, and the lookup searches back for
the containing extent. Writable merge units, such as AArch64 `.bss._MergedGlobals`, bind their symbol.

All 815 waivers were re-encoded on the artifacts they were reviewed against:
[Constant-Time 42110522557](https://github.com/loadingalias/rscrypto/actions/runs/42110522557) at `836f7a57`,
its RISC-V run [42112117336](https://github.com/loadingalias/rscrypto/actions/runs/42112117336),
and the local Apple artifact of `836f7a57`.
A waiver moved to its new identity only when its exact old identity named the same finding, by function,
kind, and offset, in that artifact. 145 identities changed: x86-64 Linux 37, IBM Z 22, Windows 20, POWER 19,
RISC-V 17, Apple 16, and AArch64 Linux 14. Classifications, rationales, and review dates are unchanged.
The re-encoding binds existing reviews to the same binaries; it is not a review of later source.

With the re-encoded waivers, every waiver matches a finding in each retained artifact set where the old
identity matched, and in each set where it went stale only through placement:

- POWER at `21824d5f` ([Constant-Time 41973426452](https://github.com/loadingalias/rscrypto/actions/runs/41973426452)):
  72 of 72, where 19 were stale.
- Windows at `21824d5f` and at `ed0c66a7`: 252 of 252, where 6 were stale.
- Apple at `9c887998`: 71 of 71, where 16 were stale.
- RISC-V at `a0894a0d` ([run 41900798362](https://github.com/loadingalias/rscrypto/actions/runs/41900798362)):
  the five RSA decrypt waivers that a moved `auipc a6` page staled now match. The 11 that still differ follow
  real code changes in `9cc887eb`, the `OnceCache` dispatch check.
- All six CI platforms at `64dc4b97` and `836f7a57`; POWER, Windows, and RISC-V at `c55dad7d`;
  x86-64 Linux and AArch64 Linux at `ed0c66a7`; and a local Apple build at `ed0c66a7`: every waiver matches.

The gate scanner reports no stale waiver and no unwaived enforced finding on the `ed0c66a7` x86-64 Linux,
Windows, and AArch64 Linux artifacts, on the `836f7a57` POWER, IBM Z, and RISC-V artifacts, and on the local
Apple build.

### x86-64 capability-closure review, 2026-11-12

`18609448` made x86-64 detection report a capability only with every feature that it implies.
It changed `decode_cpuid_x86_64`, which is inlined into `detect_uncached`.
Constant-Time 43164583905 at `22206ab9` and
[Constant-Time 43179492617](https://github.com/loadingalias/rscrypto/actions/runs/43179492617) at `b19e75e7`
then failed on x86-64 Linux and Windows.
Of the eight detection conditions reviewed on each target, seven changed, and ten new conditions had no waiver.
Thus 63 waivers were stale on Linux (9 primitives each) and 140 on Windows (20 primitives each).
The extended-leaf gate kept its closed slice and still matches.

Both reports failed only at these findings. Their DudeCT cases passed, and BINSEC passed on Linux.
`just ct-renew` compared each target with the artifacts of
[Constant-Time 42756022942](https://github.com/loadingalias/rscrypto/actions/runs/42756022942) at `64b1d5fc`.
Every stale slice changed, so no waiver was renewed with its old rationale.
The ten new conditions on each target were reviewed in the `b19e75e7` linked binaries:

- the AVX10 leaf gate and the leaf-7 snapshot selector;
- the family-6 model decode and the OSXSAVE gate;
- the AVX and AVX-512F gates, which combine CPUID feature bits with XCR0, and the AMX state gate;
- the Zen 5 family check and the Intel hybrid-model bitmap;
- the implication filter of `close_x86_implications`, which tests the decoded capabilities against the read-only
  `IMPLIED` table.

Each slice ends at `cpuid` results, XCR0 from `_xgetbv`, the Linux `ARCH_GET_XCOMP_PERM` result, immediates,
or the `IMPLIED` table. Frame bytes in a slice hold only these values.
On Linux, possible aliasing also puts stack stores and entry registers in the filter slice.
Its load address is the table base, a loop counter of at most 0x700, and a displacement of 0x60.
So the load reads only the table.
`detect_uncached` takes only its result pointer, which no condition reads.

The stale waivers were deleted.
Each new condition received a public waiver per affected primitive: 90 on Linux and 200 on Windows.
Each rationale cites its instructions and its `x86.rs` lines. The waiver set now has 902 entries.
With them, the scanner reports no stale waiver and no unwaived enforced finding on the x86-64 Linux and Windows
artifacts of that run.

### IBM Z `exrl` template identity, 2026-11-12

[Constant-Time 43187023831](https://github.com/loadingalias/rscrypto/actions/runs/43187023831) at `4fc3a822`
failed on IBM Z: 21 `rsa.private_ops` waivers were stale, and 22 enforced findings had no waiver.
They are in eight RSA functions: OAEP and PKCS #1 v1.5 decryption, PKCS #1 v1.5 and PSS signing,
PSS encoding, and three exponentiation kernels.

`just ct-renew` compared the run with the artifacts of
[Constant-Time 42756022942](https://github.com/loadingalias/rscrypto/actions/runs/42756022942).
In every function and slice, only `exrl` target descriptors changed.
The templates that `exrl` executes sit in an unnamed island of code after `frame_dummy`, which moved by 6 bytes.
The descriptor bound the template's offset from `frame_dummy` and 16 bytes from the template onward.
Each executed `mvc` or `xc` template was byte-identical. In two descriptors, the bytes after it differed.
The 22nd finding shares a slice with a waiver that covered both branches in the reviewed artifacts.

The descriptor bound placement, so the waivers were not renewed by review.
An `exrl` target now binds only the instruction that it executes, over the length that its opcode gives.
The 131 IBM Z waivers were re-encoded on the `42756022942` artifacts.
A waiver moved to its new identity only when its old identity named the same finding, by function, kind,
and offset. 21 identities changed, each in a slice or an open slice's function that holds an `exrl`.
Classifications, rationales, and review dates are unchanged, and no other target's identities change.
With them, the scanner reports no stale waiver and no unwaived enforced finding on the IBM Z artifacts
of both runs.

### Public-input detection class, 2026-11-13

`platform::detect::detect_uncached` runs one time per process, takes only its result pointer, and reads no secret.
It is in the enforced call closure of every dispatching primitive, so 412 waivers named it, one per primitive and
condition: x86-64 Linux 99, Windows 220, IBM Z 80, and RISC-V 13. A detection change made them stale.
Four `[[asm_public_input]]` rules now classify the function:

- x86-64 Linux: `cpuid`, `xgetbv`, `call core::core_arch::x86::xsave::_xgetbv`, and `syscall 158`,
  arch_prctl(ARCH_GET_XCOMP_PERM);
- Windows: `cpuid`, `xgetbv`, and `call core::core_arch::x86::xsave::_xgetbv`;
- RISC-V: `syscall 258`, riscv_hwprobe;
- IBM Z: `stfle` and `call getauxval@plt`.

The leaves follow from `x86.rs`, `riscv.rs`, and `s390x.rs`.
At the time, AArch64 Linux, POWER and Apple needed no rule.

The class needs a precise slice model. Six defects made a slice reach values that the code does not read,
or miss values that it does read:

- x86-64 `setcc` with a memory operand was a load without a location. It is a 1-byte store.
- x86-64 `movq` and `movd` took the width of a vector register or no width. They access 8 and 4 bytes,
  so a `movq` from xmm no longer replaces 16 bytes, and an immediate `movq` replaces its slot.
- RISC-V `ecall` had no effect, so the riscv_hwprobe slice ended at the zero stored before the call.
  It now reads a7 and a0-a5, returns in a0, and can write the memory that its arguments address.
- IBM Z `xc`, `nc`, and `oc` defined the base register of their first storage operand, so r15 stopped being
  the frame. They write only memory and the condition code, and `xc` of a location with itself reads nothing.
- IBM Z `stfle` was a store to an unknown address. It stores at its operand and reads and writes r0.

A run without each fix shows what it changes. Without the x86-64 width and `setcc` fixes, three Linux and
one Windows detection branches have an `entry memory` or `unknown load` leaf. Without the IBM Z fixes,
four branches have an `entry memory` or `unknown store` leaf. With them, these branches start only from
CPUID results, the `_xgetbv` result, system call 158, the getauxval results, and the STFLE list.
The RISC-V branch is accepted either way, but only the `ecall` model makes its leaf the system call.

Against [Constant-Time 43248759823](https://github.com/loadingalias/rscrypto/actions/runs/43248759823)
at `7ae05c1a` (IBM Z from attempt 2) and its RISC-V run
[43250911201](https://github.com/loadingalias/rscrypto/actions/runs/43250911201), the rules accept 383 waived
conditions, and those waivers were deleted: x86-64 Linux 90, Windows 200, IBM Z 80, and RISC-V 13.
The `close_x86_implications` filter branch keeps its waivers: 9 on Linux at +0x5df and 20 on Windows at +0x5bf.
Its slice loads the `IMPLIED` table through an indexed pointer, and only range analysis of the loop counter
could show that the load reads only the table. Its rationale now says so.

The model fixes made 82 other waivers stale in those artifacts. Each of their slices only lost nodes, and each
kept every instruction that its rationale cites. 77 waivers moved to the new identity of the finding that their old
identity named, by function, kind, and offset: 29 detection filter waivers and 48 RSA waivers
(x86-64 Linux 28, Windows 9, IBM Z 11). Five RSA waivers named two branches each, with one shared slice.
Each pair still shares one slice, so each waiver keeps one identity for both. They were reviewed again:

| Waiver | Branches | Slice change | Verdict |
| --- | --- | --- | --- |
| Windows `ct_entry_rsa_oaep_decrypt_fixed_blinding`, out_len >= prefix | `jae` +0x785, +0x8a9 | 126 to 107 nodes | renewed |
| Windows `ct_entry_rsa_oaep_decrypt_fixed_blinding`, seventh suffix zero | `je` +0x89c, +0x9fc | 129 to 110 nodes | renewed |
| Windows `ct_entry_rsa_pkcs1v15_decrypt_fixed_blinding`, seventh suffix zero | `je` +0x4cc, +0x63c | 443 nodes, new edges | renewed |
| Windows `ct_entry_rsa_pkcs1v15_decrypt_fixed_blinding`, out_len >= prefix | `jae` +0x28c, +0x4d9 | 440 nodes, new edges | renewed |
| IBM Z `ct_entry_rsa_oaep_decrypt_fixed_blinding`, error-output clearing | `clgrjhe` +0xb28, +0xc7a | 227 to 195 nodes | renewed |

In each pair, both new slices are identical, and every instruction that the rationale cites is still in them.
The removed nodes are stores that the precise widths no longer let reach the loads, and no node was added.
The slices stay open: their leaves include the function inputs, such as the output pointer and length that
the rationales name, the calls of the private operation, and vector instructions that the model does not know.
Each identity therefore still binds the function hash.

With the rules and the re-encoded waivers, the gate scanner reports the same verdict as before on all six CI
platforms, with no stale waiver and the same unaccepted findings. The waiver set now has 519 entries.
AArch64 identities did not change, so the local Apple artifacts need no new review.

### SHA-2 kernel-id renewal, 2026-11-15

`f3df3851` stores the selected SHA-256 and SHA-512 compression kernel as a one-byte id instead of a code pointer.
On 64-bit targets, `Sha256` shrank from 128 to 120 bytes, and the `OnceCache` initializer now stores the kernel id.
Inlining into the RSA, HMAC, MGF1, and PSS callers changed, so their frames and register allocation moved.
`src/auth/rsa.rs` is unchanged since `7ae05c1a`.
[Constant-Time 43670264860](https://github.com/loadingalias/rscrypto/actions/runs/43670264860) at `6f571652`,
its RISC-V run [43671012462](https://github.com/loadingalias/rscrypto/actions/runs/43671012462), and a local Apple
build at `6f571652` then had 129 stale waivers, all in SHA-2 code or in RSA functions that inline it.

`just ct-renew` compared each target with artifacts that every current waiver matched:
[Constant-Time 43248759823](https://github.com/loadingalias/rscrypto/actions/runs/43248759823) at `7ae05c1a`,
its RISC-V run [43250911201](https://github.com/loadingalias/rscrypto/actions/runs/43250911201), and a local
Apple build at `344971be`. Every stale slice changed, or binds a function that changed.
So each condition was reviewed again in the `6f571652` linked binary, and its rationale was written from that code.
Each rationale names the instructions, frame slots, and offsets that define the condition.
A merged condition shares the slice identity of a renewed waiver, which then matches both branches.

| Target | Stale | Renewed | New | Deleted | Cause of a new or deleted waiver |
| --- | ---: | ---: | ---: | ---: | --- |
| Apple | 13 | 13 | 5 | 0 | `finalize_inner_into::<true>` tests a constant 1 (one waiver per primitive) |
| AArch64 Linux | 14 | 9 | 0 | 5 | MGF1, HMAC, PSS, and PKCS #1 v1.5 conditions are gone or merged |
| x86-64 Linux | 21 | 21 | 0 | 0 | |
| Windows x86-64 | 17 | 17 | 2 | 0 | OAEP decryption has two more cleanup conditions |
| POWER | 24 | 23 | 0 | 1 | one OAEP decryption condition is gone or merged |
| RISC-V | 18 | 18 | 0 | 0 | |
| IBM Z | 22 | 21 | 0 | 1 | the PKCS #1 v1.5 signing cleanup branch is not select-shaped |

Every renewed or new condition is public. Most are cleanup extents: the alignment prefix, word count, or suffix
count of a public pointer and a public length. The others are public loop bounds of the implicit-rejection PRF
and the fixed-pattern shift, the PSS unused-bit test, constants, and the SHA-256 kernel selection.
Their operands come from entry arguments, scratch descriptors that `RsaPrivateScratch::new` writes, immediates,
and capability words. On every reaching path, a frame slot in a slice holds only a value derived from these.
On IBM Z, the shift bounds compare public indices with `ciphertext_len - 11`. The secret shift bit becomes a mask
byte that enters only the masked merges after each bound.
The PKCS #1 v1.5 decryption status test on IBM Z reads only the low word of `r10`, which `lhi` sets to 0 or 1.
It keeps its allowed-disclosure classification.

The deleted IBM Z waiver covered `clgrjhe %r8,%r5` at `ct_entry_rsa_pkcs1v15_sign_fixed_blinding+0x4dc`.
Its branch is now a `conditional_branch` finding in the default `needs-binsec` class, so no waiver applies.
Its condition is still public. `r8` is entry `out_len`, copied at +0x44 and not written again.
`r4` is the out pointer from frame slot 1120, whose only reaching store is the entry store at +0x48.
The function forms frame addresses only at 184, 216 (the scratch, `[216,1120)`), 456, and 1056, and its other stores
use heap pointers. So the branch compares a public length with the alignment prefix of a public pointer.

`6f571652` (Ed25519 verification) and `67dda27b` (Adler-32) changed no enforced condition on any target.
With these waivers, the gate scanner reports no stale waiver on the seven artifact sets.
The waiver set has 519 entries.

### X-Wing detection closure, 2026-11-15

`b5f7657e` added four CT roots: `ct_entry_xwing_keygen`, `ct_entry_xwing_encapsulate`,
`ct_entry_xwing_decapsulate`, and `ct_entry_x25519_public_key`.
On Windows, they put `detect_uncached` in the enforced closures of `kem.xwing` and `kx.x25519`.
Its implication-filter branch at +0x5bf has the identity of the 20 waivers reviewed on 2026-11-12,
so its slice and function are unchanged. Each of the two primitives received a waiver with that identity and rationale.
No other target reports an unwaived condition in these roots.

With them, the scanner reports no stale waiver and no unwaived enforced finding on the seven artifact sets of
Constant-Time 43670264860 and the local Apple build. The waiver set has 521 entries.

### HPKE and in-place key preparation renewal, 2026-11-15

`5f6f0a47` added HPKE Base mode with the primitives `hpke.x25519_aes128gcm` and `hpke.xwing_chacha20poly1305`.
`868dcbca` prepares ML-KEM and X-Wing encapsulation keys in place.
[Constant-Time 43699511183](https://github.com/loadingalias/rscrypto/actions/runs/43699511183) at `868dcbca`,
its RISC-V run [43700289282](https://github.com/loadingalias/rscrypto/actions/runs/43700289282), and a local Apple
build at `868dcbca` were compared with the artifacts of Constant-Time 43670264860, which every waiver matched.

The HPKE closures reach shared SHA-256 and detection code. In them, seven reviewed conditions now also list
the two HPKE primitives: `Sha256::finalize_inner_into::<true>` on Apple, Windows, and POWER,
`detect_uncached` +0x5bf on Windows, the SHA-256 `OnceCache::initialize` condition on RISC-V and IBM Z, and
`Sha256::update_impl` on RISC-V. Each identity equals the reviewed one, so each HPKE primitive received a copy of
the reviewed waiver: 14 new waivers.

On Apple, four waivers in `rsa_aarch64_pair::exponentiate_pair` kept their slices. The function differs only in
the read-only panic-location constant that the cold `overflow_panic::mul` path loads into x0. They were renewed by review.

On POWER, 15 waivers in `ct_entry_rsa_pkcs1v15_decrypt_fixed_blinding` were stale. In the whole function, only two
instruction identities changed, and each slice differs at most in them:

- `li 7, 20592` became `li 7, 20848`. It is the index of `lxvd2x 1, 23, 7`, and its base r23 moved by the same 256 bytes
  (`addi 23, 3, -31584` became `-31840`). So the load reads the same read-only address.
- `addi 14, 5, 372` became `addi 14, 5, 411`. It forms an address in a global-merge unit of read-only constants,
  whose layout the new HPKE constants changed.

The renewal procedure says that a diff of only placement means the identity binds placement, and that
`instruction_identity` is fixed and the waivers re-encoded. This renewal deviates from it by lead decision,
because of the session deadline. The 15 waivers were renewed by instruction-level review, and the identity defect stays open:

- In `power_member_identities` (`scripts/ct/asm_heuristics.py`), a constant loses its immediate only when every use
  is the index of a resolved access (`index_uses - other_uses`). A call counts as a use of each tracked constant in
  r3–r10, because `power_effects` (`scripts/ct/condition_slice.py`) gives `bl` those argument registers.
  `li 5, 20832` is redefined before the next call, so it becomes `<member-offset>`. `li 7, 20848` is still live at
  `bl Sha256::update_impl`, so the call adds it to `other_uses`, and it keeps its immediate.
- A formed address in a global-merge unit is described by its member, and `add_member_starts` sets member boundaries at
  every address that any function forms into the unit. The `addi 14, 5` member was 7 bytes and is now 21 bytes,
  because the set of formed addresses changed. So the identity binds the reference layout of other functions.

AArch64 Linux and x86-64 Linux needed no change. With these waivers, the gate scanner reports no stale waiver and
no unwaived enforced finding on the seven artifact sets. The waiver set has 535 entries.
The [2026-11-17 record](#identity-fixes-and-re-encoding-2026-11-17) fixes both defects and the Apple cause,
and closes this deviation.

### Identity fixes and re-encoding, 2026-11-17

This record fixes the causes of the 2026-11-15 renewals by review in the instruction identity, as the renewal
procedure requires. The waivers were re-encoded on the artifacts that they were reviewed against:
[Constant-Time 43707625493](https://github.com/loadingalias/rscrypto/actions/runs/43707625493), its RISC-V run
[43708411105](https://github.com/loadingalias/rscrypto/actions/runs/43708411105), and a local Apple build, all at `ddf3a965`.

The causes of the 2026-11-15 renewals:

- POWER `li 7, 20848` kept its immediate because a call counted as a use of each constant in r3–r10.
  Now each linked function has a summary of the argument registers that it can read before it writes them.
  `Sha256::update_impl` does not read r7, so the constant is an index only and loses its immediate.
- POWER `addi 14, 5, 411` changed its member from 7 to 21 bytes, because member bounds came from the addresses that
  all functions form into the unit. Now the bounds come from the compiler's assembly, so the member stays 7 bytes.
- Apple `exponentiate_pair` (four waivers) passes an assertion message to `core::panicking::panic` with
  `mov w1, #0x13d`. Its ld64 atom held 318 bytes, with one byte of alignment padding, at `6f571652`.
  At `868dcbca`, it held 317 bytes. The identity bound linker padding. Now the reference binds the 317 bytes
  that the call reads, and the 808 instruction identities of the function at the two builds are equal.

The same review found these identity defects:

- The PE rule of 2026-11-06 dropped trailing zero bytes of every reference, also bytes that code reads.
  `detect_uncached` reads a 1920-byte table in full (`cmpq $0x780, %r8`), and the identity bound 1893 bytes.
  `encode_pss_with_mask::<Sha256>` hashes the 8-byte zero prefix of PSS M' (RFC 8017, 9.1.1), and the identity
  bound 1 byte. `vpbroadcastq` in `rsa_x86_64_ifma::build_table` reads the top zero byte of `__real@000fffffffffffff`.
  Now only a known read extent trims, and never below it.
- A paired length counted as a byte extent for every callee. On Apple, `open(path, O_RDWR)` paired the path with 2,
  so the identity dropped the NUL that `open` reads. A `fmt::Arguments` literal passes `len << 1 | 1`,
  so 60 POWER references bound a whole merged unit of 30 696 or 32 724 bytes.
  Now the callee's IR must declare a byte slice, and the length must fit inside its object.
- An x86 broadcast had the width of its register. On PE, `vpbroadcastq` of an 8-byte constant bound 56 bytes of the
  constants after it.

The rules above also record the slice and transfer fixes. They cover atomic and exclusive accesses on five ISAs,
conditional stores, AArch64 x8, IBM Z `basr`, `balr`, and `br 0`, and RISC-V `jalr`. They also cover the POWER branch
forms of Power ISA 3.1, the RISC-V extensions that llvm-objdump decodes, and jump tables. With the RISC-V fix,
957 rows of V and Zknh code decode that were `<unknown>`, and the Zknh SHA-256 findings do not change.

These fixes add findings. No new finding is waived, and each one is a warning:

- POWER: 19 `conditional_branch` findings from conditional returns (`bclr`), whose leaves are public lengths, null-pointer
  guards, positions, and one once-state word. 26 `indirect_call` findings (`bctrl`). The 397 false `blr` findings are gone.
- IBM Z: 41 `indirect_call` findings (`basr`).
- 202 table jumps are `conditional_branch` findings: x86-64 Linux 28, Windows 169, IBM Z 2, and RISC-V 3.
  Their indexes are the SHA-512 and SHA-384 kernel ID (170, `src/hashes/crypto/sha512/kernels.rs:34`), the BLAKE3
  kernel ID (23), the HMAC-SHA256 padded length (6, `src/auth/hmac.rs:277`), the target architecture
  (2, `src/aead/targets.rs:319`), and a BLAKE3 parent count (1, `src/hashes/crypto/blake3/kernels.rs:1674`).
  Each slice is open, because a table jump has no successors in the control-flow graph.

`just ct-renew --reencode-from ddf3a965` re-encoded 48 waivers and refused none:

| Target | Waivers | Re-encoded |
|---|---:|---:|
| `powerpc64le-unknown-linux-gnu` | 73 | 17: 15 in `ct_entry_rsa_pkcs1v15_decrypt_fixed_blinding`, 2 in `ct_entry_p256_ecdh_agree` |
| `x86_64-pc-windows-msvc` | 120 | 31: 24 in `detect_uncached`, 6 in `build_table`, 1 in `encode_pss_with_mask` |
| `aarch64-apple-darwin` | 78 | 0 |
| `aarch64-unknown-linux-gnu` | 62 | 0 |
| `riscv64gc-unknown-linux-gnu` | 46 | 0 |
| `s390x-unknown-linux-gnu` | 52 | 0 |
| `x86_64-unknown-linux-gnu` | 104 | 0 |

On the seven artifact sets, the gate scanner reports no stale waiver, no unmatched waiver, and no unwaived
enforced finding.

### Closed-world scanner, 2026-11-18

CT-CLOSED-WORLD adds the closed-world checks above.
At `f4f0d6b0`, the enforced closures held instructions without an effect rule.
There were 47 distinct mnemonics on each x86-64 lane, 12 on POWER and on IBM Z, and 5 on each AArch64 lane and on RISC-V.
Most were x86 AVX-512 operations with mask registers in the RSA IFMA kernels. Each has a rule now.
The control check found no unclassified transfer.
The only rows that do not decode are AArch64 Keccak round constants after a `ret` and POWER zero words after a tail branch.
No edge reaches them.

The rules also correct the model where it named the wrong registers or memory:

- x86-64 vector operations change no flag, and an EVEX write mask is read.
  Without `{z}`, a masked vector destination is also read.
  The model had let these operations define the flags, so a branch could take its condition from one.
  The mask registers are call-clobbered.
- POWER VMX register n is VSX register n + 32, and the record form of a vector compare sets CR6.
  In `ct_entry_p256_ecdh_agree`, the curve-equation branch `bt 24` tests the `vcmpequb.` before it.
  The model took CR6 from an earlier call, so the reviewed slice held the wrong instructions.
  The update-indexed loads and stores, such as `lbzux`, write their base register.
- IBM Z `exrl` with an MVC, XC, or CLC template accesses memory, and MVC loads its source.
  Floating-point register n is the high doubleword of vector register n.
  BRANCH ON COUNT decrements its counter.

These rules changed 38 condition slices on the same artifacts:
[Constant-Time 44185315723](https://github.com/loadingalias/rscrypto/actions/runs/44185315723) at `f4f0d6b0`.
Each finding is the same instruction in a function with the same identity, so its code is the reviewed code.
Each waiver was compared with its new slice and bound to its new identity.
In the x86-64 IFMA `build_table` slices, the leaves lose only their `unknown` entries.
On POWER and IBM Z, some slices grew, because they now reach the stores that the model did not see.
Each new slice holds the instructions that its rationale names.

| Target | Renewed |
|---|---:|
| `x86_64-unknown-linux-gnu` | 9, all in `rsa_x86_64_ifma::build_table` |
| `x86_64-pc-windows-msvc` | 6, all in `rsa_x86_64_ifma::build_table` |
| `powerpc64le-unknown-linux-gnu` | 9: 7 in `ct_entry_rsa_pkcs1v15_decrypt_fixed_blinding`, 1 in `ct_entry_p256_ecdh_agree`, 1 in the RSA exponentiation |
| `s390x-unknown-linux-gnu` | 14: 12 in the RSA decryption roots, 2 in the RSA exponentiation |

`aead.quic_lb` is a new tier-B primitive with a `ct-intended` claim.
Its harness roots `ct_entry_quic_lb_encrypt` and `ct_entry_quic_lb_decrypt` construct the cipher and run one operation.
Four DudeCT cases compare a fixed key and buffer with random ones.
They time single-pass and four-pass encryption and decryption.
QUIC-LB is not an `[asm_select_branch]` primitive, as the other AES-based primitives are not.
In a local Apple build, its closure has no failing finding, and 2 of its 11 select-shaped branches decide from constants.

### Renewal on CT 44865874535, 2026-11-21

[Constant-Time 44865874535](https://github.com/loadingalias/rscrypto/actions/runs/44865874535) at `9375ede5`
failed on all seven CI targets. The run had two causes.

- On Windows, POWER, and IBM Z, the DudeCT gate stopped at one case below the timer floor.
  `300837f0` fixed the calibration; see [the DudeCT decision](#dudect-decision).
- The asm scans found unwaived select branches and stale waivers. The code had changed after the last review:
  - `12901dc9` keeps the AArch64 DIT save and restore inside each scope.
  - The compiler now inlines `diffie_hellman`, `encode_pss_with_mask`, and the five-bit window loop into their callers.
  - Since `455c61e2`, the ML-KEM owner-equality roots reach `detect_uncached`, because `try_from_slice` hashes the key.
  - Since `c3513d2e`, CI scans AArch64 MUSL, which had no waivers.
    MUSL has no 64-byte zeroization fast path, so each `RsaPrivateScratch` buffer clear has its own suffix test.

Each finding was reviewed in the linked binary of that run.
For RISC-V, the review used the run's prepared bundle.

| Target | Renewed | Deleted | New |
|---|---:|---:|---:|
| `x86_64-unknown-linux-gnu` | 3 | 2 | 2 |
| `x86_64-pc-windows-msvc` | 2 | 0 | 1 |
| `powerpc64le-unknown-linux-gnu` | 5 | 2 | 1 |
| `s390x-unknown-linux-gnu` | 6 | 0 | 1 |
| `aarch64-unknown-linux-gnu` | 27 | 4 | 0 |
| `aarch64-unknown-linux-musl` | 0 | 0 | 53 |
| `riscv64gc-unknown-linux-gnu` | 4 | 1 | 0 |

Each deleted waiver's branch is gone or now decides from constants alone: cleanup suffixes, a status mapping, and a merged DIT restore.
The RISC-V ECDSA closure no longer reaches the `Sha256::update_impl` branch that its waiver covered.
Ten MUSL waivers copy a GNU rationale.
In six of them, the function is identical. In the other four, the rationale cites no offset, or each cited instruction is the same at the same offset.

All reviewed conditions are public:

- the output, scratch, and fixed frame-object zeroization tests of public addresses and lengths;
- the output-pointer guards;
- the saved DIT state;
- the PSS unused-top-bits test, from the modulus bit length;
- the P-256 final-window and comb row bounds;
- the five-bit window next-byte test, from the exponent length;
- the PKCS#1 implicit-rejection window bound;
- the CPUID implication filter.

No condition depends on a key, limb, scalar, padding, or message byte.
On the seven artifact sets, the gate scanner reports no needs-fix, stale, or unclassified finding.
542 waivers remain. The Apple waivers were not reviewed, because CI does not build that target.

### Renewal on CT 44959985571, 2026-11-21

`39ff8593` and `1d0409e5` scan only the linked evidence binary, which retains every manifest root.
The complete closures moved the waived conditions into new functions and offsets.
The renewal reads the CI artifacts of [Constant-Time 44959985571](https://github.com/loadingalias/rscrypto/actions/runs/44959985571)
at `1d0409e5`, and the local Apple artifacts at the same commit.
Local zig cross-builds are not renewal evidence: they differ from CI, and the local x86-64 binary is stripped.

| Target | Renewed | Deleted | New |
|---|---:|---:|---:|
| `aarch64-apple-darwin` | 32 | 6 | 1 |
| `powerpc64le-unknown-linux-gnu` | 11 | 0 | 0 |
| `riscv64gc-unknown-linux-gnu` | 0 | 0 | 3 |
| `s390x-unknown-linux-gnu` | 0 | 0 | 1 |
| `aarch64-unknown-linux-gnu` and MUSL | 0 | 0 | 0 |
| `x86_64-unknown-linux-gnu` | 0 | 0 | 17 |
| `x86_64-pc-windows-msvc` | 0 | 0 | 4 |

- Apple: `diffie_hellman`, `public_key`, and `encode_pss_with_mask` are inlined into their harness entries, so their
  waivers move there. The six deleted waivers covered two zeroization tails, a DIT restore, and two status mappings,
  which no longer branch, and one paired CRT error return that now shares the success restore.
  The new waiver covers the DIT entry test of the PKCS#1 v1.5 decryption entry.
- x86-64 Linux: the closures of 17 more primitives reach the CPUID implication filter of `detect_uncached` through
  backend dispatch. Each takes the reviewed public rationale of its 11 peers; the slice is unchanged.
  On Windows, 4 more primitives reach the same filter, and each takes the rationale of its 24 peers.
  The CI binary names the BLAKE2 dispatch slot (`dispatch::ACTIVE`) in the `callq *disp(%rip)` comment. That name is
  the slot, not a callee, so the call graph no longer follows it.
- POWER: each slice is unchanged. Each function differs only in four trailing alignment `nop` rows, which moved
  between functions. The function identity binds that placement. This renewal keeps the slices, and the identity fix
  follows v0.13.
- IBM Z and RISC-V: 44959985571 cancelled their evidence, so these rows use
  [Constant-Time 44965044968](https://github.com/loadingalias/rscrypto/actions/runs/44965044968) at `4d619c12`.
  `rsa.private_ops` blocks the SHA-256 kernel selection in its `OnceCache` initializer, and on RISC-V also the
  `update_impl` buffering bound. Each primitive that reaches a blocking row needs its own waiver. The default P-256
  public key takes its coordinate blinding from HMAC-SHA-256 of the secret key, so
  `signature.ecdsa_p256_public_derivation` reaches both rows. On RISC-V, `signature.ecdsa_p256_sign` also reaches
  `update_impl`. Each new waiver takes the reviewed public rationale of its peers; the slice is unchanged.

All renewed conditions are public: saved DIT state, output-pointer guards, zeroization extents of public addresses and
lengths, the PSS unused-top-bits test, the `to_pair` and `from_pair` limb bounds of the AArch64 RSA pair, and the
PKCS#1 implicit-rejection window bound. On these lanes, the gate scanner reports no needs-fix, stale, or unclassified
finding.
562 waivers remain.

### v0.13.0 release qualification, 2026-11-23

Two Constant-Time runs qualify the v0.13.0 release source. Each platform verdict passed.

| Platforms | Run | Source |
|---|---|---|
| Linux x86-64, AArch64, and POWER; Windows x86-64 | [Constant-Time 44965044968](https://github.com/loadingalias/rscrypto/actions/runs/44965044968) | `4d619c12` |
| IBM Z and RISC-V | [Constant-Time 44978134209](https://github.com/loadingalias/rscrypto/actions/runs/44978134209) and its [RISC-V CT child](https://github.com/loadingalias/rscrypto/actions/runs/44978977604) | `50c708b2` |

The source under `src/` is the same from `1d0409e5` to the release source.
After `4d619c12`, `ct.toml` adds only the IBM Z and RISC-V waivers above.
`asm_heuristics.py` moves its verdict predicate into `fails_verdict` and keeps the predicate.
The commits after `50c708b2` change only documentation.
No Apple Constant-Time run is part of this qualification.

### ML-KEM, X-Wing, and HPKE timing

On 2026-11-30, the Linux x86-64, Linux AArch64, IBM Z, and RISC-V lanes passed at
`0b6b17a4`. Windows x86-64 and Linux POWER passed at `5db2a5ab`.
The later revision changes the assembly scanner and its review records.
The operation code and timing cases are the same in both runs.
[Linux and RISC-V results](https://github.com/loadingalias/rscrypto/actions/runs/46353114758) and
[Windows and POWER results](https://github.com/loadingalias/rscrypto/actions/runs/46502833206).

At `53e0aba2`, all 18 selected release-profile timing cases passed on an Apple M1 Pro.
The compiler was `nightly-2026-10-24`. Each case used 20,000 samples.
The largest absolute t-statistic was 3.34301. The threshold was 10.
These cases cover ML-KEM, X-Wing, and HPKE setup with X-Wing.
The Apple scan at `53e0aba2` reported 53 blocking findings and 39 stale review records.
The 11 sites that X-Wing HPKE reached read CPU capabilities through `sysctlbyname`.
The selected cases did not cover the full Apple timing suite.

### Apple assembly review at `20b6b03e`

The review replaced 43 stale records with 41 exact RSA conditions and eight P-256 conditions.
The [two Apple CPU rules](../ct.toml) cover 11 branches in `runtime_aarch64` and `detect_apple_sme_features`.
The only external input is the result of `sysctlbyname` for a fixed hardware flag.

### ML-KEM compression proof

The `kem.mlkem768.compression.portable.all` kernel uses the portable quotient code shared by all ML-KEM profiles.
BINSEC 0.11.1 reports `secure` for every numerator below 2²³ on Linux x86-64 and AArch64 ELF builds.
Both binaries use a multiply and a shift to calculate the quotient.
The proof covers control flow and memory addresses in that code.
Native tests measure instruction timing. The proof of the full decapsulation path remains open.

### v0.14 release gate 1, 2026-12-01

The two runs of [ML-KEM, X-Wing, and HPKE timing](#ml-kem-x-wing-and-hpke-timing) supply this evidence.
Each lane ran every required timing case, and each case passed. The threshold was 10.

| Lane | Cases | RSA cases | SLH-DSA-SHA2-128s cases | Largest absolute t |
|---|---:|---:|---:|---:|
| Linux x86-64 | 177 | 16 | 5 | 4.81 |
| Linux AArch64 GNU | 178 | 16 | 5 | 3.61 |
| Windows x86-64 | 177 | 16 | 5 | 3.89 |
| Linux POWER | 173 | 16 | 5 | 3.23 |
| Linux IBM Z | 178 | 16 | 5 | 3.40 |
| Linux RISC-V, two shards | 178 | 16 | 5 | 3.88 |

These results close the open timing evidence of
[HMAC verification and RSA qualification after v0.13](#hmac-verification-and-rsa-qualification-after-v013).
The full and truncated public HMAC-SHA256 verification cases passed on Linux x86-64, Linux AArch64, and Windows.
BINSEC 0.11.1 ran every kernel that `ct.toml` assigns to each GNU lane: 53 on x86-64 and 53 on AArch64.
Each kernel reported `secure`. They include both PBKDF2 drivers and the x86-64 AVX2 and IFMA Ed25519
basepoint selectors.

**RSA on RISC-V.** The physical report at `0b6b17a4` keeps the seven branches of the earlier review:

- Four select branches keep their offsets and their public waivers: `decode_pkcs1v15_implicit_rejection +0x1aa`,
  `decode_pkcs1v15_with_implicit_rejection +0x21e`, SHA-256 `encode_pss_with_mask +0x1fa`, and
  `implicit_rejection_prf +0x128`.
- The alignment branch `decode_pkcs1v15_with_implicit_rejection +0x1a2` is unchanged. It is an ordinary
  conditional branch.
- `decrypt_pkcs1v15_with_blinding_factor_and_scratch` now has three inlined copies of the output clear,
  at `+0x3a`, `+0x1d6`, and `+0x272`, in place of `+0x218` and `+0x2fe`.
  Each copy compares the output length with the bytes to the next 8-byte boundary of the output address.
  These are ordinary conditional branches.

**ML-KEM hash check.** The `ct_entry_owner_eq_{1632,2400,3168}` roots import their keys, so they run the
FIPS 203 hash check. On each lane, the check compares the SHA3-256 hash of the embedded `ek` with the
stored `H(ek)` at `dk[768k + 32..]`. Both values are public. The machine code has three forms:

- Linux x86-64, Windows, and RISC-V: four 64-bit compares, each with an early exit.
  LLVM sees through `ct::public_len_eq(..).into_mask() == 0xff` and stops at the first word that differs.
- Linux POWER and IBM Z: vector compares, then one branch on the whole result.
- Linux AArch64 GNU and musl: `cmeq` and `csinv` write the result without a branch.
  The code branches on it only after `msr DIT, #0`.

The PKCS #8 import of an expanded key compares two shared secrets with the same expression
(`check_decapsulation_key_pair`). No linked root reaches that check.

**Promotion scans.** The current scanner read the retained artifacts of each lane with
`mac.poly1305_authenticate`, `keyed_hash.siphash`, and `signature.slhdsa.sha2_128s` set to `ct-intended`.
Linux AArch64 GNU and musl and Linux POWER had no new finding. On the other lanes, the closures reached
only reviewed public conditions:

- Linux x86-64 and Windows: the ten CPUID decoder branches and the hybrid-model test of `detect_uncached`
  (Poly1305 and SLH-DSA).
- Linux IBM Z and RISC-V: the SHA-256 kernel selection in its `OnceCache` initializer (SLH-DSA).
- Linux RISC-V: the SHA-256 `update_with_fn` buffering bound (SLH-DSA).
- Linux IBM Z: the MGF1-SHA-256 output bound (SLH-DSA).

Each such waiver now names `signature.slhdsa.sha2_128s`, and its slice is unchanged.
Poly1305 takes the two x86-64 groups when it becomes `ct-intended`.
With these waivers, the scanner reports no needs-fix, stale, or unclassified finding on any lane.
`signature.slhdsa.sha2_128s` is `ct-intended`. Its BINSEC kernel passed on both GNU lanes.

The tier A profile requires BINSEC evidence where it is practical.
Poly1305 and SipHash had no kernel of their own. `mac.poly1305_authenticate.block_portable.all` analyzes the
portable block function that the standalone engine runs. `keyed_hash.siphash.portable.all` analyzes both
SipHash hashers with a secret key.

### v0.14 release gate 3, 2026-12-02

Constant-Time 46777711718 ran at `675a916b` on every lane, with `signature.slhdsa.sha2_128s` `ct-intended`.

- Linux x86-64, Windows, IBM Z, POWER, and RISC-V passed.
- BINSEC reported `mac.poly1305_authenticate.block_portable.all` and `keyed_hash.siphash.portable.all`
  `secure` on the Linux x86-64 and AArch64 GNU lanes. Both kernels are required.
- Linux AArch64 GNU and musl failed: 5 waivers of `implicit_rejection_prf` and
  `encode_pss_with_mask::<Sha256>` went stale. These lanes had not run since the `os-entropy` change of
  `e05f82c9`, which moved a merged data unit by 8 bytes. `ct-renew` on the artifacts of runs 46073157179
  and 46777711718 finds each reviewed condition slice unchanged. Each function differs only in its
  `DIT_STATE`-relative displacements. The 5 waivers take the new slice digests.

`mac.poly1305_authenticate` and `keyed_hash.siphash` are now `ct-intended`. The 22 x86-64 waivers of
`decode_cpuid_x86_64` and `detect_uncached` name Poly1305. An offline scan of the AArch64 artifacts of
run 46777711718, with these changes, reports no needs-fix, stale, or unclassified finding.

## Public decisions and exclusions

Ordinary equality is allowed for public values, such as nonces, encoded public keys,
ciphertext lengths, and signature inputs.
Where a comparison must stay opaque until explicit declassification, secret owners return a `CtDecision`.

Secret masks and selections pass through one register barrier, `ct::opaque` in `src/traits/ct.rs`,
on every target. An empty `asm!` holds the value in a register, so LLVM cannot turn a mask into a
branch, a conditional load, or an early exit, and the value does not pass through memory.
`ct::select` and `ct::select_word` apply it to every bitwise selection.
WASM has no stable `asm!` and uses `black_box`, which stores the value in linear memory.
The barrier does not establish a timing claim: the linked-binary evidence of each lane does.

These operations are outside the constant-time claims on purpose:

- unkeyed hashes, checksums, and XOFs on public data;
- signature verification and public-key parsing;
- RSA prime generation;
- Argon2d, the data-dependent phase of Argon2id, and scrypt memory access;
- caller callbacks, operating-system allocation, thread scheduling, and entropy acquisition;
- external implementations of public traits.

Authentication failures stay opaque, also when their inputs are public.

### Best-effort rows

`ct.toml` registers eight primitives with `claim = "best-effort"`.
The owner signed off these ten for v0.13 on 2026-11-20, in three groups.
`signature.slhdsa.sha2_128s` split from `signature.slhdsa` on 2026-11-28 and became `ct-intended` on 2026-12-01.
`mac.poly1305_authenticate` and `keyed_hash.siphash` became `ct-intended` on 2026-12-02.

- **Variable time by specification.** These rows stay best effort.
  `password.argon2d_argon2id` and `password.scrypt` use password-derived memory access.
  `signature.mldsa` and `signature.composite_mldsa` retry signing until the first accepted candidate.
- **No secret arithmetic to claim.** `public_hashes_and_checksums` takes no secret.
  `signature.ed25519_verify_failure_shape` is public-key work, and only its failure shape is checked.
  `secret_wrappers.exposure_and_display` covers the shape of the wrapper API, not arithmetic.
- **No timing case or root yet.** `signature.slhdsa` covers the other SLH-DSA calls and sets.

### P-256 ECDH

Scalar sampling and canonical SEC1 validation are public prelude operations.
They are outside the private-arithmetic claim.
When a valid scalar and peer point exist, public derivation and agreement use: fixed loop bounds,
full-table scans for secret digits, masked selection of exceptional points,
and no secret-dependent addresses.

`ct.toml` sets the required linked-binary and target evidence.
A source-level fixed-work design is not a release claim by itself.
The operation entry separates the portable implementation from the selected assembly for Apple
and Linux AArch64, Linux x86-64, and Windows x86-64.
On IBM Z, both curves have a PCC path for valid scalars and points.
The hardware query identifies the supported function. On IBM Z machine 8562, the four fixed-versus-random scalar tests passed.
Their largest absolute t-statistic was 3.47. Each test requested 20,000 samples.
[Native P-256 and P-384 timing results](https://github.com/loadingalias/rscrypto/actions/runs/45317719955).
The [September 2026 P-256 ECDH snapshot](https://github.com/loadingalias/rscrypto/blob/50c708b29905bb3221e7b22b9c7cce8fcc700818/benchmark_results/OVERVIEW.md#p-256-ecdh-development-snapshot) keeps the historical Graviton3, Graviton4,
and Intel Granite Rapids results.
Those development bundles keep binaries and raw timing samples,
but later source changes need new evidence for the exact candidate.

### P-384 ECDH

P-384 ECDH has the same public prelude boundary.

- Public derivation uses a fixed 48-row comb with full 256-entry table scans.
- Agreement uses 77 fixed signed radix-32 windows with full 16-entry table scans,
  masked conditional negation, and masked handling of infinity and equal operands.
- AArch64 replaces the field arithmetic and the comb scan with inline assembly
  that keeps the same fixed schedule.
  It replaces Fermat inversion with a fixed 1116-step Bernstein–Yang divstep inversion.
- x86-64 uses the same divstep inversion and the inline-assembly field kernels.
  Runtime detection selects BMI2/ADX multiplication and fused point doubling.
  Window additions use the portable formula over those kernels.
- IBM Z uses PCC scalar multiplication if the machine reports the P-384 function.
- Other targets run the portable implementation.

`ct.toml` declares the DudeCT cases and the bounded BINSEC selector kernels.
The full Constant-Time workflow measures the DudeCT cases on every native platform.
A manual run can skip RISC-V; see [Native evidence by platform](#native-evidence-by-platform).

### DudeCT decision

Each required DudeCT case is decided in up to two steps on the same prepared binary.

1. A screening measurement runs with the case's sample budget and its fixed seed.
   A failure is final.
2. If a passing |t| reaches `review_fraction` of the threshold, a confirmation measurement runs
   with a fresh random seed and `sample_factor` times the samples.
   The case passes only when both measurements pass.

`[dudect_confirmation]` in `ct.toml` sets both values.
Neither step changes a threshold.
With stable distributions and independent samples, a fixed class difference grows
expected |t| by about the square root of the sample ratio.
Four times the samples therefore roughly doubles the expected |t|.
The fresh seed gives the confirmation new inputs and a new class order.
Each measurement launches a new process, immediately after the preceding step
on the same host.
Persistent host or measurement bias can survive confirmation.
A confirmation result does not by itself distinguish that bias from
secret-dependent behavior.
The report keeps the screening result under `screening`.

A case also fails when its median sample spans fewer timer ticks than
`[dudect_resolution].min_median_ticks`.
At start, the runner measures the smallest step of its timer.
On the first sample of each case, it doubles the calls of the operation in one sample
until each of 16 timed samples spans twice `min_median_ticks` ticks, and both classes then use that count.
A count set by one timed sample failed at CT 44865874535.
That first sample lasted 2.2 to 3.7 times the later median,
so three cases timed one call per sample and their medians fell below the floor.
The report records the tick, the calls per sample, and the median ticks of each case.

### ECDSA

ECDSA hardening keeps masked point selection and table traversal with fixed bounds,
and generator-table loads stay unconditional under LLVM optimization.
Without ECDSA field assembly, ECDSA P-384 uses the field multiply and square of P-384 ECDH,
which keep their final reduction mask opaque.
Without such a barrier, RISC-V LLVM branched on the secret reduction borrow in each field operation of the earlier ECDSA field.
CT 44887249434 at `e4b2e395` then failed `ecdsa_p384_default_public_key_fixed_vs_random_secret` on RISC-V (t = −11.5).
The safegcd order inversion also keeps its selection mask opaque.
Without that barrier, RISC-V LLVM branched on the sign of the final `f` when it chose the P-256 and P-384 inverse.
The complete linked-binary closure found that branch; DudeCT did not, because it skips a few cycles once per inversion.
These changes keep signature behavior the same.
They do not establish a timing claim for a release or a downstream build by themselves.

On IBM Z, signing and public-key derivation compute the fixed-base product with the PCC function that
ECDH uses, when the machine reports it (owner decision, 2026-12-06). The nonce and the secret key are
nonzero and below the order, as PCC requires. The order arithmetic around it keeps the blinded
fixed-work multiplier. Machines without the function keep the blinded software comb. The claim needs a
native IBM Z Constant-Time run of the signing and public-key cases at this change.

### Ed25519 signing on RISC-V

Ed25519 signing and public point decoding share the Curve25519 squaring and inversion code.
`66f0676b` gave decoding a cheaper squaring for public coordinates.
That change also changed the inlining and instruction order of the secret field inversion.
The new code had no secret-dependent branch, division, or address.
On the C910 RISC-V runners, about 4.5% of random-secret signatures then took 1.0 to 1.7 µs longer.
`ed25519_sign_fixed_vs_random_secret` failed at t = −13.09 (CT 45496494345).
Tag `v0.13.0` passed on the same machine (CT 45552153779).
The mechanism is not known.
The fix returned the field code to its earlier form and removed the public squaring.
With it, signing passed on a runner that had shown the leak (CT 45562559029, |t| = 2.28).
On this core, a clean instruction review does not prove constant timing.
Each change to the shared field arithmetic needs native RISC-V DudeCT.

### Secret limb multiplication on RISC-V and IBM Z

Owner decisions, 2026-10-21: ECDSA, ECDH, and RSA private arithmetic, including the RSA blinding
inverse, multiply secret limbs with the hardware multiplier on IBM Z and 64-bit RISC-V, gated by
native DudeCT.

- IBM Z uses the plain 64-bit by 64-bit `MLGR` product, for which IBM publishes no timing
  guarantee. With it, P-384 ECDH agreement failed native DudeCT (fixed against random scalar,
  t = -19.3 at the 80,000-sample confirmation, Constant-Time 39717348652 at `9c8dfffd`), so IBM Z
  ECDSA order arithmetic, the ECDSA fixed-base fallback, and the ECDH software fallback keep the
  fixed-work multiplier. RSA private operations keep `MLGR`.
- 64-bit RISC-V sets the top bit of both operands, multiplies, and subtracts the correction terms.
  This defends against multipliers that finish early on leading zeros.
  The open RTL of the RISC-V runner's C910 core shows a fixed-latency multiplier.
- 32-bit RISC-V keeps the fixed-work software multiplier, because no runner gives it timing evidence.

The CT artifact gate reports these multiplies for review instead of rejecting them.
It still rejects a scalar multiply in ECDSA on IBM Z and 32-bit RISC-V,
and in the RSA blinding inverse on 32-bit RISC-V.
Native DudeCT runs on each target qualify the claim; the instruction choice alone does not.

### RSA blinding inverse

Each blinding attempt needs the inverse of a fresh blinding factor `r` modulo `n`.
The inverse never reads `r` itself:

1. Draw a fresh mask `s` from the same entropy source. Redraw it while it is zero or not below `n`.
2. Compute the Montgomery product `m = r·s·R⁻¹ mod n`, where `R = 2^(64·limbs)`.
3. Invert `m` with the target's fixed-schedule inverse.
4. Return the Montgomery product of `m⁻¹` and `s`, which is `r⁻¹`.

For a uniform `s`, `m` is uniform and independent of `r`.
The inverse's running time can therefore depend on its input without depending on `r`.
Both products use the Montgomery multiplication of the private operations.
Each attempt costs one more modulus-width entropy request and two Montgomery multiplications.

Before the mask, Constant-Time 39717348652 at `9c8dfffd` failed
`rsa_blinding_inverse_fixed_vs_random_factor` on AArch64 (t = −21.4).
The 62-bit Bernstein-Yang inverse separated a fixed factor from random factors
on Graviton4 and the M1, with DIT set. x86-64 passed.
Experiments tied the difference to the update of `f` and `g` after they converge,
but no single instruction explained all of it.
The 31-bit inverse passed on Graviton4, but it cost about 75 µs per RSA-2048 signature on the M1.

On Graviton4 (c8g.xlarge), interleaved 80,000-sample DudeCT runs at `2e46e609`,
with and without the mask, gave these largest |t| values (threshold 8):

| Case | Without the mask | With the mask |
| --- | --- | --- |
| Fixed against random 64-bit factor | 16.5, 16.9, 19.3 (fail); 3.1 | 1.8, 1.8, 2.5 |
| Fixed against random full-width factor | 20.5, 20.7, 21.0 (fail) | 2.8 to 5.3 (6 runs) |

Every masked full-width maximum had the sign of the original difference.
In that case, the fixed class copied its factor from one hot source buffer before each sample,
and the random class from a cold one.
With a cold per-sample copy for the fixed class too, the maxima fell to 1.4 to 2.7 (4 runs),
still with that sign. The harness now prepares both classes that way.
A residual difference at that level is not excluded.

In [Constant-Time 39835996527](https://github.com/loadingalias/rscrypto/actions/runs/39835996527) at `21908411`,
both inverse cases passed on every CI platform, with largest |t| values (fixed against random 64-bit factor,
then full width) of 1.71 and 3.80 on Linux AArch64, 1.99 and 3.81 on Linux x86-64, 3.16 and 3.96 on Windows,
1.05 and 2.21 on POWER, 2.12 and 1.92 on IBM Z, and 1.53 and 1.67 on RISC-V.
The full-width case reached its highest values on the x86-64 targets as well, where the unmasked inverse never leaked.

On a loaded M1, the mask adds about 2 µs to the inverse at RSA-2048, 4 µs at RSA-3072,
and 6 µs at RSA-4096. RSA-PSS signing time did not change beyond run-to-run noise of about 1%.

The mask protects the 31-bit inverse on RISC-V and IBM Z in the same way,
including the `MLGR` products on IBM Z.
Native DudeCT in the Constant-Time campaign gives the timing evidence for those targets.

### Process origin

`ChaCha20Rng` seeding, `NonceCounter`, `ChaCha20Poly1305SealingKey`, and HPKE sender seals use `platform::ProcessOrigin`.
The check reads a public generation word or process ID. The owner rejects a detected fork before it uses a secret.
The BINSEC generator leaf runs the Linux page-mode setup through the harness's `mmap` and `madvise` shims,
because BINSEC loads its initial memory from the file.

On `aarch64-unknown-linux-gnu`, the setup's atomics call the compiler-rt outline-atomics helpers. In each
helper, the byte `__aarch64_have_lse_atomics` selects one LSE instruction or an LL/SC loop. A startup
constructor sets the byte from HWCAP_ATOMICS, but BINSEC starts at the leaf. So the BINSEC script sets the
byte to 1, as on a FEAT_LSE host, and unisim 0.0.14 models the setup's `ldadd` and `casal`.

On AArch64 hosts without FEAT_LSE (ARMv8.0), the outline-atomics LL/SC path of the process-origin setup has
no BINSEC proof. That path reads and writes only public `LAST`, `STATE`, and the page. Closing it needs
exclusive-monitor semantics in unisim. This residual applies to `aarch64-unknown-linux-gnu` with unisim
0.0.14.

### RSA signing workspace

`RsaSigningWorkspace` signing changes only the source of the blinding pair.
A refresh runs the candidate draw, masked inverse, and public `rᵉ` of the uncached path.
Reuse squares the cached power and inverse with the modular multiplication
that blinds and unblinds every private operation.
The public use count and the process origin choose between the two.
A workspace of another key is refused by its public key binding before any secret work.
The PSS salt and each refresh come from separate caller callbacks.
The warm workspace has no separate timing claim.

### DudeCT case migration from v0.13

The v0.13 manifest classified 62 cases as diagnostic. None supplied required evidence for an operation or evidence unit.
The table maps their input classes to the claims that retain coverage. [Original case names and input definitions](https://github.com/loadingalias/rscrypto/blob/836e6d61226c19fd98c17fea04f8d02302b9bce0/ct.toml)

| Original cases or class | Count | Claim and retained evidence |
|---|---:|---|
| AES-128/256-GCM-SIV raw tag AES, varying block | 2 | `aead.open_authentication` retains the fixed-block key comparisons and the full open cases. |
| P-256 ECDH agreement, same/same and fixed/fixed. P-256 field multiply, same/same and fixed/random | 4 | `kx.p256_ecdh` retains public derivation, agreement, and both window-selection proofs. |
| P-256 ECDSA nonce reduction, blinded basepoint, scalar finish, fixed-r order multiply, blinded order multiply, nonce inverse, final multiply | 7 | `signature.ecdsa_p256_sign` retains signing, wide reduction, and blinded nonce inversion. |
| P-384 ECDSA nonce reduction, blinded basepoint, scalar finish, fixed-r order multiply, nonce inverse, final multiply | 6 | `signature.ecdsa_p384_sign` retains signing, wide reduction, and blinded nonce inversion. |
| RSA PKCS #1 v1.5 warm blinding workspace and full-width versus short canonical CRT exponent | 2 | `rsa.private_ops` covers fixed-width private operations. The warm workspace has no separate timing claim. |
| RSA PKCS #8 import, export, full validation, validation stages 0–4, 30–32 and 40–42, and import stages 50–54 | 19 | `rsa.private_key_material` covers same-width component validation. The two import fixtures have different public moduli. |
| AES-SIV seal, fixed/fixed keys, equal/distinct key halves, and fixed distinct/random keys | 3 | `aead.symmetric_transform.aes_siv_cmac256` retains the full seal and portable S2V cases. |
| ML-DSA product, Montgomery multiplication, forward NTT, and inverse NTT. Each compared zero/zero, zero/fixed, and high/random coefficients. | 12 | `signature.mldsa.secret_kernels` retains dense inputs and target-specific zero-input cases for all four kernels. |
| ML-DSA product with one/fixed, minus one/fixed, offset zero/fixed, and one/minus one coefficients | 4 | `signature.mldsa.secret_kernels` retains the production polynomial product comparisons. |
| ML-DSA-44, ML-DSA-65, and ML-DSA-87 key preparation with zero/random secrets | 3 | `signature.mldsa.secret_kernels` retains valid-key preparation for all three parameter sets. |

The compiler inventory includes four direct-buffer methods and three internal `DirectKernel` methods.
The `aead.direct_buffers` entry in [`ct.toml`](../ct.toml) covers both AEGIS-256 and XChaCha20-Poly1305.

DudeCT starts one native library test process for each selected timing case.
BINSEC builds its public harness and private proof entries with `portable-only`.
The x86-64 basepoint proof calls the AVX2 selector directly.

Five additional ML-DSA cases have a diagnostic verdict only on POWER. Other targets still require them.
The POWER qualification and its operand distributions appear under [Power and frequency channels](#power-and-frequency-channels).

### HMAC verification and RSA qualification after v0.13

The RISC-V binary at `604f6695` calls RSA functions that the earlier binary inlined.
The table traces the seven earlier findings through those calls. Offsets are relative to their linked functions.
[Earlier report](https://github.com/loadingalias/rscrypto/actions/runs/45735935304) · [Rebuilt binary](https://github.com/loadingalias/rscrypto/actions/runs/46038951597/job/140641645251)

| Earlier function and offset | Function and offset at `604f6695` | Values that control the branch |
|---|---|---|
| PKCS #1 v1.5 decrypt entry `+0x166`, `+0x214` | `decrypt_pkcs1v15_with_blinding_factor_and_scratch` includes `+0x218` and `+0x2fe` | Output length and the bytes to the next aligned address select the prefix to clear. |
| Same entry `+0x760` | `decode_pkcs1v15_with_implicit_rejection +0x21e` | The encoded block length minus 11 determines whether the maximum message length is zero. |
| Same entry `+0x9f0` | `decode_pkcs1v15_implicit_rejection +0x1aa` | The loop index, shift step, and maximum message length determine whether a source byte exists. |
| Same entry `+0xb00` | `decode_pkcs1v15_with_implicit_rejection +0x1a2` | The scratch buffer address and length select the prefix to clear. |
| PSS signing entry `+0x24c` | SHA-256 `encode_pss_with_mask +0x1fa` | The encoder compares eight times the output length with the encoded bit width before masking the first byte. |
| `implicit_rejection_prf +0x126` | `implicit_rejection_prf +0x128` | The remaining output length and the 32-byte HMAC block size select the next chunk length. |

The three alignment branches now have ordinary conditional-branch findings.
This review used the linked binary retained after preparation failed. The run produced no RISC-V timing measurements.

At `2ec2e196`, all seven RISC-V sites retained the same enclosing function bytes, branch offsets, and controlling values shown above.
The review also traced 235 flagged sites across six linked Linux binaries and recorded 226 distinct branch conditions in `ct.toml`.
The binaries cover x86-64 GNU, AArch64 GNU and musl, POWER, IBM Z, and RISC-V.
Applying the updated records to those binaries left no blocking assembly findings, stale records, or missing roots.
Three RSA branches return the opaque operation status permitted by `rsa.private_ops`. Their records cite that disclosure contract.
[Campaign and artifacts](https://github.com/loadingalias/rscrypto/actions/runs/46073157179)

The campaign recorded 146 passing timing cases on POWER, 83 on IBM Z, and 80 on RISC-V.
On each machine, a Rust test progress message interrupted the next result line. Each archive retained the complete sample set for that case.
The remaining cases need measurements. Linux x86-64 and AArch64 completed four fixed-width equality proofs each before the private test executable failed to link.
That run stopped before public HMAC verification and the x86-64 Ed25519 AVX2 basepoint selection proof. Windows stopped during tool setup.
[RISC-V timing archive](https://github.com/loadingalias/rscrypto/actions/runs/46075155382)

At `2338424a`, AArch64 GNU completed 50 of 52 proofs. These include full and truncated public HMAC-SHA256 verification.
Both PBKDF2 proofs stopped at the Linux `getauxval` call. The solver starts at the operation and skips the dynamic loader.
The proof harness now supplies both public Linux capability words. It models the three DIT register instructions that its AArch64 decoder lacks.
The model admits either initial DIT state and follows the production capability check, enable, and restore.
x86-64 Linux completed eight proofs before its AVX2 library-test build stopped. These two jobs stopped before native timing.
[GNU proof results](https://github.com/loadingalias/rscrypto/actions/runs/46088642577)

Local BINSEC 0.11.1 reported both AArch64 PBKDF2 drivers secure on `de22881e`. Each completed three paths.
The x86-64 AVX2 Ed25519 selector completed its single path and passed. All seven paths reached the intended endpoint.
[Proof harness and scanner changes](https://github.com/loadingalias/rscrypto/commit/de22881e4f3d786e94863e2ebdd6438d7c7d9dbb)

The Windows job linked the release binary. Its scanner stopped on `vextracti32x4` and `vbroadcasti32x4` in SHA-512.
Scanning that binary with both instruction rules exposed 58 blocking branches. The review traced 56 distinct conditions and retired 76 stale primitive-scoped records.
Two conditions return the opaque RSA operation status. Invalid PKCS #1 v1.5 padding still produces an implicit-rejection result.
The updated records cover all 58 branches. The Windows job stopped before timing.
[Windows release binary](https://github.com/loadingalias/rscrypto/actions/runs/46088642577/job/140809388670)

On `2338424a`, POWER passed all 169 required timing cases and IBM Z passed all 174.
Each lane passed 16 RSA cases and reported zero blocking findings. AArch64 musl passed its assembly scan.
The x86-64 Linux, AArch64 GNU, and Windows results above provide no native timing measurements for that commit.
[POWER results](https://github.com/loadingalias/rscrypto/actions/runs/46088642577/job/140809388665) · [IBM Z results](https://github.com/loadingalias/rscrypto/actions/runs/46088642577/job/140809388686) · [AArch64 results](https://github.com/loadingalias/rscrypto/actions/runs/46088642577/job/140809388700)

### ML-DSA

ML-DSA has a separate required boundary, `signature.mldsa.secret_kernels`.
Its timing cases, listed in `ct.toml`, cover transforms, products, accumulation, the fused row product
that prepared signing uses for `Â·ŷ`, norm-rejection position, rounding, secret samplers, and valid-key
preparation for ML-DSA-44/65/87.

- Polynomial classes use canonical coefficients.
- Preparation compares one fixed key with a pool of 32 independently seeded valid keys.
- Key generation and input selection happen outside timing.
- Public matrix expansion and redundant-field validation are outside the preparation boundary.
- Retained roots support closure review of the linked binary, including direct tail transfers.
- The bounded BINSEC root analyzes the production portable Montgomery leaf over all operand pairs
  below 2q.
  It does not prove full transforms, accelerated arithmetic, samplers, preparation,
  or hardware instruction latency.

These are requirements for candidate qualification.
They do not state that every target has passed.
Standard signing retries until the first accepted candidate, so it stays variable-time.
Whole ML-DSA signing is best effort, with no strict constant-time claim.

### Composite ML-DSA

`ct.toml` registers `signature.composite_mldsa` as best effort.
The composite builds its message representative from public data and calls the ML-DSA-65, Ed25519, and ECDSA P-256
signing operations, whose own primitives carry their claims and evidence.
Two DudeCT cases sign with a fixed ML-DSA-65 key, randomness, and message, and compare a fixed with a random
Ed25519 or P-256 secret.
No linked-root closure, BINSEC kernel, or key-generation or import timing case covers the composite entry points.
Standard ML-DSA signing has variable retries, so composite signing has no whole-signing timing claim.

### SLH-DSA

`ct.toml` registers two SLH-DSA rows. `signature.slhdsa.sha2_128s` is `ct-intended`, and
`signature.slhdsa` is best effort.
`signature.slhdsa.sha2_128s` owns five SLH-DSA-SHA2-128s calls, the calls of the rsauthnz custody
code and the via trust roots. `signature.slhdsa` covers the other calls and the other 11 sets.

Five DudeCT cases measure the five calls, with a fixed against a random SK.seed and SK.prf:

- key generation by value, and with `generate_keypair_in` into a box from the global allocator;
- PKCS #8 import with `from_pkcs8_der_in`, which regenerates PK.root;
- deterministic signing of random messages, and hedged signing of one message with random `addrnd`.

The digest selects the revealed leaves and chain lengths, and it depends on the key.
A random message or random `addrnd` in both classes gives that public work one distribution.

Five linked roots, `ct_entry_slhdsa_sha2_128s_*`, reach the same calls. Each signing root imports
its key first. The asm scan walks the closure of each root.
The BINSEC kernel `ct_binsec_slhdsa_sha2_prf_f` proves the portable SHA2 suite where a secret
first enters SHA-256: one WOTS+ PRF over SK.seed, then one F step. Whole operations take 287,000
to 2.2 million SHA-256 compressions, which is beyond the proof budget.

Import compares the regenerated PK.root with the encoded one with `ct::fixed_eq`, and declassifies
only the result. Before 2026-11-28 it compared the two with `!=`. The signing path splits its FORS
trees and hypertree layers off one at a time. With `chunks_exact_mut`, the shared SHA2 category 1
code had divided by the runtime tree and layer sizes: two `udiv` instructions in signing.

On 2026-11-28 a local Apple scan of the linked binary, with the row set to `ct-intended`, walked the
29 reachable functions of the five roots. It found no division, multiplication, or indirect jump.
The 12 register-indexed accesses of the SLH-DSA functions use public positions: the pad offset of
the SHA-256 block, the digit cursor of `base_2b`, the depth of the tree-hash stack, and DER offsets.
The PK.root check compiles to `eor`, `orr`, and a branchless `csinv`. `msr DIT` brackets each call.

The row became `ct-intended` on 2026-12-01. The five cases passed on the six CI timing lanes, and the
closure scan was clean on all seven CI targets. See [v0.14 release gate 1](#v014-release-gate-1-2026-12-01).

## Native evidence by platform

Windows x86-64 needs the same evidence as the other selected native lanes:
the native timing campaign, the compiler API inventory, artifact validation,
and the cleanup sentinel.
BINSEC proofs for Windows (PE) binaries are not part of the release gate.
"Required" means that the evidence must be collected.
It does not mean that a candidate has passed.
Each release still needs passing native results for the exact source on every selected architecture.
Cross-compilation is not timing proof, and neither is a result from a different microarchitecture.

The AArch64 Linux job also runs `ct-full` for `aarch64-unknown-linux-musl`.
One GNU-only gate, the 64-byte clearing path of `ct::zeroize_no_fence`, changes the code there, so the job scans those artifacts.
`ct.toml` marks the target `physical_timing = "unsupported"`, and `ct-full` times no case for such a target.
The run's verdict reads every target report in each platform archive.
On x86-64, the pre-link code of MUSL and GNU builds is the same, except `Blake3::update_file`, which reads files through libc, so no MUSL lane runs.
A change to a `target_env` gate needs this comparison again; the last one followed `8e6bdfec`.

For RISC-V, POWER, and IBM Z, CI prepares the CT artifacts on x86-64,
then measures the transferred executables on matching native hardware.
The preparation bundle binds the exact source, compiler, binary, disassembly,
and validation evidence.
The timing reports keep both host identities.
Preparation alone gives no timing result.
Transferred execution keeps the same required cases and acceptance thresholds.
See [the transfer workflow](../scripts/README.md#constant-time-evidence).

RISC-V measurement runs on a donated runner pool, in a separate `RISC-V` run.
In a manual run, if no runner starts it within 30 minutes, the job passes with a skip notice,
and that run gives no RISC-V timing evidence.
Release qualification sets `require_riscv` and waits for a runner.
The pool can assign another core, and RISC-V arguments here depend on the core: the C910 multiplier
has a fixed latency. Each CT report records the core under `host.cpu`, and its timing evidence covers
that core only.

These targets have no CT evidence, and their `ct.toml` rows state why.
Windows Arm64 builds are not scanned or timed, and the x86-64 Windows lane does not qualify them.
The scanner reads native instruction sets only, so `wasm32-unknown-unknown` and `wasm32-wasip1` are not scanned,
and their timing needs a WASM runtime policy.
The harness needs `std`, `full`, `parallel`, and `os-entropy`, so the four bare-metal targets are not built.
Memcheck runs on the six Linux evidence targets only.

The [Constant-Time workflow](../.github/workflows/ct.yml) runs on manual dispatch and in release qualification.
It does not run on each pull request or push.
Its AWS measurement profiles use fixed On-Demand instances.
They are sized separately from the benchmark profiles in [`.github/runs-on.yml`](../.github/runs-on.yml).
Preparation uses Spot instances, and its completion gives no timing evidence.
Diagnostic replay is separate from the full release campaign.

## Arm data-independent timing

On AArch64 cores with `FEAT_DIT`, the architecture guarantees data-independent timing
for its listed instructions only while `PSTATE.DIT` is set.
On Linux and macOS, it is clear by default.

`rscrypto` sets DIT for the full duration of every asymmetric, post-quantum, and password operation,
then restores the caller's state: X25519, Ed25519, ECDSA, P-256 and P-384 ECDH, ML-KEM, X-Wing,
HPKE setup and `DeriveKeyPair`, ML-DSA, SLH-DSA, RSA private operations, Argon2, scrypt, and PBKDF2.
One toggle costs about 30 ns on Apple Silicon,
which is less than 1% of these operations at realistic parameters.

Short symmetric operations do not toggle DIT on each call: MACs and tag verification, AEADs,
keyed hashes, HKDF, HPKE context seal, open, and export, and fixed-size `ct_eq`.
For them, a toggle would cost between 14% and 15×.
To use DIT there, wrap the work, or a whole worker loop, in `rscrypto::traits::ct::with_data_independent_timing`.
A unit test checks that the guard sets DIT and restores the caller's state, also when scopes nest or a panic unwinds.
Every guarded operation runs as a closure between two compiler barriers.
Thus the compiler cannot move its work out of the DIT scope.

A review of the AArch64 GNU evidence binary followed the control flow of each of the 249 functions that write DIT.
It modeled the FEAT_DIT test, the saved restore flag, and nested scopes, which find DIT set and skip their restore.
No call that a scope holds in source runs outside it.
The calls outside a scope copy or clear key bytes, check or hash a public key, or encode a public key.
Loads and stores have no data-dependent timing, so copies need no scope.
The review found one gap: raw ECDSA secret-key import checked the scalar range outside DIT. That check now has its own scope.
Without `std`, Linux and Android read `FEAT_DIT` from `getauxval`, and Apple targets read it from `sysctlbyname`.
Other targets without `std` set DIT only when the build enables the `dit` target feature.
DIT is hardening.
It does not replace the evidence in `ct.toml`.
Cores without `FEAT_DIT` run unchanged.

## Power and frequency channels

The constant-time claim covers control flow, memory addresses, and variable-latency operands.
Data-dependent power is outside it, as [`THREAT_MODEL.md`](../THREAT_MODEL.md) states for physical side channels.
Power can still affect timing.
On x86, frequency scaling reacts within milliseconds (Hertzbleed).
POWER9 and POWER10 slow the clock within nanoseconds when current causes a voltage droop.

The POWER CI hosts show this effect.
On some POWER10 hosts, DudeCT probes find vector Montgomery products faster
when every coefficient repeats one value than when the coefficients are random.
Random operands with the same distribution cannot be told apart.
This is a power effect on those hosts, not a secret-dependent instruction choice.
The v0.13 `mldsa_probe_*` cases recorded this difference.

Scalar Montgomery products show the effect on some hosts too.
On `f2e6c205`, `mldsa_montgomery_fixed_vs_random` failed on one POWER10 CI host at |t| = 12.16.
On `2909bd4e`, it reached |t| = 9.39 on a second host. On six other hosts, |t| was at most 3.6.
The failing binary runs one scalar instruction path for both classes, and both classes have the same median time.
A delay of about 0.5 µs occurred in 1.1% of the zero samples and in 4.4% of the random samples.

ML-DSA secret polynomials have small, heavily repeated coefficients.
On POWER, their forward NTT is therefore blinded, on the vector backend and on the scalar path:
key generation and key preparation transform `s + r`, then subtract `NTT(r)`, where `r` comes from the secret seed `K`.
The outputs do not change.
Other targets transform directly.

The ML-DSA gate measures the operand distribution that production uses.
POWER sends four ML-DSA kernels to its vector unit: forward NTT, inverse NTT, product,
and accumulation.

- The `mldsa_*_dense_fixed_vs_random` cases compare one fixed dense polynomial with new ones, at 200,000 samples.
  They are required on every target,
  because NTT-domain secrets and the signing mask are dense residues.
- The all-zero cases of those four kernels, and of the fused row product, which runs accumulation on
  POWER, are required on every target except POWER.
  On POWER, `diagnostic_targets` in `ct.toml` marks them as non-gating diagnostics and gives the reason:
  production never gives those kernels zero or small repeated secrets on POWER.
  Products, accumulations, and inverse NTTs take NTT-domain operands.
  Small secrets reach the NTT only blinded, and the required `mldsa_prepare*` cases measure that.
- The zero scalar Montgomery case is required on every target except POWER.
  On POWER it is a diagnostic for the same reason: small secrets reach the scalar NTT only blinded,
  and scalar products and inverse NTTs take NTT-domain operands.
  The required `mldsa_montgomery_dense_fixed_vs_random` case gates scalar products on every target.
- The required `mldsa_inverse_ntt_portable_dense_fixed_vs_random` case gates the scalar inverse NTT on every target.
  The zero scalar inverse NTT case is required on every target except x86-64 Linux, x86-64 Windows, and POWER.
  On x86-64 it is a diagnostic: on Intel Granite Rapids, the all-zero input runs slower when the kernel and
  the buffer clear run together, and only in some code layouts of the harness.
  A fixed dense input passes in the same build.
  On POWER it is a diagnostic for the scalar multiply effect.
  It reached |t| = 4.26 on the host where the zero scalar Montgomery case failed.
- The POWER evidence build selects the vector backend.
  No timing case measures the blinded scalar NTT of a `portable-only` POWER build.

ML-KEM decapsulation follows FIPS 203.
It decompresses the ciphertext polynomial before its NTT,
so an attacker cannot choose the sparse NTT inputs that frequency attacks on the inverse NTT need
(Yu et al., CHES 2024).
Prepared decapsulation keys add a second barrier.
Before the inverse NTT, decryption adds a secret dense polynomial,
derived once from the implicit-rejection secret `z`.
The fused final pass of the inverse NTT removes its transform.
The message and the work for each call do not change.
One-shot decapsulation does not mask yet.

X-Wing decapsulation always uses a prepared ML-KEM-768 key, so it gets the mask.
It rejects a small-order X25519 part before ML-KEM decapsulation.
X25519 clamps its scalar, so that early return depends only on the public ciphertext.

See [`secret-ownership.md`](secret-ownership.md) for comparison capabilities,
and [`secret-lifecycle.md`](secret-lifecycle.md) for cleanup evidence.
