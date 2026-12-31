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

The SipHash harness entry `ct_entry_siphash_hash`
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
- Memcheck reports each conditional branch, memory address, and system-call argument that a marked bit reaches.
  Each report must match a site that the root declares.
  A site specifies the linked function, report kind, origin and maximum count of distinct instruction addresses.
  A site with `caller` requires one call in that function and one binary object.
  For multiple calls, `caller_deltas` specifies the exact offsets from the first call in address order.
  The same rule applies to `ip_deltas` for the reported instructions.
  The `operand` field matches a specific IBM Z instruction and operand. The `what` field matches the complete diagnostic.
  The `max_count_by_object` table gives the limit for a named library. Other libraries use `max_count`.
- A root names its sites through groups in `[memcheck.declassified]`. Each group gives one reason for
  its sites, for example the accept or reject decision of an AEAD open, or SampleNTT on the public `rho`.
- On IBM Z, Valgrind checks the memory operands of KM, KMA, KIMD and PCC as it checks system-call arguments.
  The `s390x_cpacf` group lists the reviewed data operands.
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

### Linked assembly for v0.16

The [v0.15 record](https://github.com/loadingalias/rscrypto/blob/v0.15.0/docs/constant-time.md) preserves the earlier reviews.
The [review procedure](../scripts/README.md#waiver-renewal) compares each condition with its linked instructions in that release.
The review covers the release profile with `nightly-2026-10-24`.
It supplies no timing measurements or publication approval.

| Target | Source of the linked files |
| --- | --- |
| Arm64 Linux (GNU and musl), POWER and RISC-V | [Review builds at `b0f6ad3b`](https://github.com/loadingalias/rscrypto/actions/runs/52056617740) |
| x86-64 Linux, x86-64 Windows and IBM Z | [Review builds at `3f17e051`](https://github.com/loadingalias/rscrypto/actions/runs/52060153974) |
| Apple Silicon | Local build of the same library at `b0f6ad3b`, disassembly `8cdbff8592099b17` |

The first run failed on three targets. The second selected only those targets.
The two revisions have identical library and harness sources.
The Mac build recorded local changes to the review scripts, workflow and their documentation.
The final checks build the committed sources again.

The [manifest](../ct.toml) lists each retained condition, its source and the reason for its classification.
Of 276 prior records, 163 kept their identifiers and one needed only a new encoding.
The remaining 112 records no longer matched the linked conditions.
The review replaced them with 147 records, bringing the total to 311.
Each shared record names the primitives that reach that condition.
The review checked the loop bounds and buffer lengths after inlining.
It also checked the DIT state on Arm64 and the output pointer checks in the P-256 entry points.
The Argon2i stack worker uses the public memory cost and lane count to calculate matrix dimensions.
Its limit stays at three division instructions.

On RISC-V the linker placed one call at a zero displacement.
LLVM prints the register alone in that case.
Re-encoding the earlier binary kept the call destination, instructions, edges and open inputs.
One identifier changed. The other 63 RISC-V identifiers stayed the same in that comparison.

### Native Memcheck review for v0.16

The [diagnostic run](https://github.com/loadingalias/rscrypto/actions/runs/52064758115) used the library at `3f17e051`.
The review compared the saved reports with the disassembly of each measured binary.
[Release qualification](https://github.com/loadingalias/rscrypto/actions/runs/52101513574) ran Memcheck again at `cc8248f4` and passed.
v0.16.0 adds only release metadata to that commit.

On IBM Z, all three canaries fired and all 118 roots ran.
The previous manifest rejected 209 reports from binary `63b50809d3d66161`.
The manifest at `2d3af035` accounted for all 726 reports in the XML files.

- The HMAC entry points branched on the final tag comparison. The open operations compare both halves of each 16-byte tag.
  The X-Wing workers test the X25519 result after the stack scrub.
- In AES-GCM-SIV, the public chunk length determines the block count in [`ctr32_xor`](../src/aead/aes.rs).
  `TMLL` tests the low four bits of the length.
  [`IPM`](https://www.ibm.com/docs/en/module_1678991624569/pdf/SA22-7832-14.pdf#page=816) writes the condition code above the low 24 bits of the counter register.
  Adding `0x70000000` leaves those 24 bits unchanged. `RISBGZ` retains only the high bit of the low word.
  Both AES key sizes have the same six reported offsets relative to the first length check.
- In AEGIS-256, the vector permutations now run inside `crypt::<true>`.
  The 163 reports concern 16-byte vectors. The [permutation](../src/aead/aegis256/s390x_vperm.rs) selects bytes in registers.
- In X-Wing HPKE open, [`mac_fused`](../src/auth/hmac.rs) initializes the inner and outer messages.
  The two calls to the SHA-256 kernel are 552 bytes apart.
  Both reports name the KIMD message operand and the same instruction in that kernel.

On POWER, all three canaries fired and all 118 roots ran.
The previous manifest rejected 20 reports at 10 instructions in binary `acdc8b6bcf2871f3`.
Four instructions test HMAC tags. Three test the full tags for ChaCha20-Poly1305, XChaCha20-Poly1305 and Ascon.
Two test X25519 results in X-Wing. The last tests the [SLH-DSA key import result](../src/auth/slhdsa.rs) after the stack scrub.
The AEGIS-256 decision stayed in `ct_entry_aegis256_open`.
The manifest at `2d3af035` accounted for all 359 reports in the XML files.

[Qualification at `2d3af035`](https://github.com/loadingalias/rscrypto/actions/runs/52070860566) passed Memcheck on IBM Z and POWER but failed HMAC timing.
The verifier cleared its computed tag only on rejection.
It now clears the tag before it releases either result. The manifest no longer permits a branch in the four HMAC entry points.
The timing cases, sample counts and limits stay the same.

That run also identified three locations for existing public decisions.
On Arm64 musl, `X25519SecretKey::diffie_hellman` tests the all-zero status after the stack scrub.
On RISC-V, each AES-GCM-SIV open entry point combines both halves of the tag comparison before the final branch.

### Reviews for v0.16.1

v0.16.1 has new kernels for BLAKE3, SHA-384 and SHA-512, and one sampler for the public ML-KEM matrix on each architecture.
[Release qualification](https://github.com/loadingalias/rscrypto/actions/runs/52248108855) built and checked the source at `692e4beb`, and every CI target passed.
v0.16.1 adds only release metadata to that commit.

The manifest now holds 309 assembly records. The previous AVX2 kernel of SHA-512 is gone, and so are its two records.
On Linux and Windows x86-64, the record of the SHA-512 kernel selection has a new identifier. The branch still tests only the CPU capability word.
The scanner has a rule for `vprorq`, because the AVX-512VL kernel of SHA-512 rotates with it.

On Arm64 and x86-64, Memcheck reports new locations in the ML-KEM sampler. They depend only on the public seed `rho`.
On IBM Z, the two calls to the SHA-256 kernel in X-Wing HPKE open are now 596 bytes apart. They still read the same initialized messages.

No CI host has the x86-64 SHA-512 instructions.
So the timing cases and Memcheck do not run the [kernel that uses them](platforms.md#notes-by-primitive). Only the instruction scan covers it.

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

### ML-KEM compression proof

The `kem.mlkem768.compression.portable.all` kernel uses the portable quotient code shared by all ML-KEM profiles.
BINSEC 0.11.1 reports `secure` for every numerator below 2²³ on Linux x86-64 and AArch64 ELF builds.
Both binaries use a multiply and a shift to calculate the quotient.
The proof covers control flow and memory addresses in that code.
Native tests measure instruction timing. The proof of the full decapsulation path remains open.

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
   If its |t| stays below `review_fraction` of the threshold, the case passes.
2. Otherwise `processes` confirmations run, whether the screening passed or failed.
   Each is a new process with a fresh random seed and `sample_factor` times the samples.
   The case passes only when each confirmation passes.

`[dudect_confirmation]` in `ct.toml` sets the three values.
Neither step changes a threshold.

The process is the unit of replication, because one process fixes the addresses of its stack, heap, and code.
An effect of these addresses is in all its samples.
More samples of the same process thus cannot separate it from an effect of the code.
From 2026-12-27 to 2026-12-31, 3 of more than 900 measurements on the RISC-V boards reached |t| ≥ 10, each in another case.
With the same seeds, new processes passed 36 of 36 times.
A secret branch, address, or operand is in the code, so each process shows it.
With stable distributions and independent samples, a fixed class difference grows
expected |t| by about the square root of the sample ratio.
Four times the samples therefore roughly doubles the expected |t|,
and a real difference that fails the screening fails its confirmations by a wider margin.

The rule has two limits.
An effect that only a few processes show can pass.
A persistent bias of the host can survive each confirmation,
so a failure does not by itself distinguish that bias from secret-dependent behavior.
The report keeps the screening result under `screening` and each confirmation under `confirmations`.
The job summary shows them all, so a cleared failure stays visible.

A case also fails when its median sample spans fewer timer ticks than
`[dudect_resolution].min_median_ticks`.
At start, the runner measures the smallest step of its timer.
On the first sample of each case, it doubles the calls of the operation in one sample
until each of 16 timed samples spans twice `min_median_ticks` ticks, and both classes then use that count.
A count set by one timed sample failed at CT 44865874535.
That first sample lasted 2.2 to 3.7 times the later median,
so three cases timed one call per sample and their medians fell below the floor.
The report records the tick, the calls per sample, and the median ticks of each case.

### Rejected inputs

The time of a rejection must not show more than the verdict that the caller sees.
Each of these DudeCT comparisons uses one key for both classes:

| Operation | Classes |
| --- | --- |
| HMAC, KMAC256, and keyed BLAKE3 verification | a valid tag, and a tag with a wrong first byte |
| AEAD opening | a tag with a wrong first byte, and a tag with a wrong last byte |
| ML-KEM and X-Wing decapsulation | a valid ciphertext, and a ciphertext with one changed bit |
| RSAES-PKCS1-v1_5 and RSAES-OAEP decryption | valid and invalid padding |

ML-KEM and RSAES-PKCS1-v1_5 return no verdict, so an accepted and a rejected ciphertext must take the same time.
An AEAD returns a verdict, and a rejected open also clears the message.
It thus takes longer than an accepted open, and the AEAD cases compare two rejections.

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
Both cases consume the complete signature. The P-256 case supplies fresh blinding for each sample.
The P-256 signer writes the public DER directly after the ML-DSA signature. The DER length can vary.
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
closure scan was clean on all seven CI targets. See [v0.14 release gate 1](https://github.com/loadingalias/rscrypto/blob/v0.15.0/docs/constant-time.md#v014-release-gate-1-2026-12-01).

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

A review on 2026-12-14 followed the control flow of the 249 functions that wrote DIT in the AArch64 GNU evidence binary.
That binary also had AEAD scopes, which later code does not have.
The review modeled the FEAT_DIT test, the saved restore flag, and nested scopes, which find DIT set and skip their restore.
No call that a scope holds in source ran outside it.
The calls outside a scope copy or clear key bytes, check or hash a public key, or encode a public key.
Loads and stores have no data-dependent timing, so copies need no scope.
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
