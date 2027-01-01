# Scripts

The scripts in this directory implement the local development, test, evidence,
and benchmark commands.
The entry points for users are the recipes that `just --list` shows.
Those entry points call the supporting modules.

## Check entry points

| Script                                 | Caller |
| -------------------------------------- | ------ |
| `check/check.sh`                       | `just check` (local: repair, then validate the Mac); CI `check.sh native` and `check.sh targets` |
| `check/compat.py`                      | CI compatibility row |
| `check/provider.py`                    | CI compatibility row, `check/check.sh` |
| `test/test-musl.sh`                    | `just test-musl` |
| `check/macos.sh`                       | `just check-macos`, background Mac qualification |
| `check/macos_async.py`                 | `just qualify-macos`, `just macos-status` |
| `check/qualified.py`                   | local qualification reuse and release status identity |
| `check/dependencies.sh`                | `just check`, CI x86-64 Linux row |
| `check/lint-independent-workspaces.sh` | `check/check.sh` |
| `asm/p256.py check`                    | `check/check.sh` |
| `asm/p384.py check`                    | `check/check.sh` |
| `asm/rsa_pair.py check`                | `check/check.sh` |
| `asm/keccak.py check`                  | `check/check.sh` |
| `asm/provenance.py check`              | `check/check.sh` |
| `check/rule1.py`                       | `check/check.sh` |

`check/check_runner_test.py` tests command selection, repair behavior, and failure propagation with substitute executors.
Run it with `scripts/lib/python.sh scripts/check/check_runner_test.py`.

`check/lint-independent-workspaces.sh` lints every independent Cargo workspace that Git tracks or would add.
Ignored manifests, such as local evidence crates, are not repository policy.

`check/rule1.py` fails when production source holds an item that only a test `cfg` compiles (AGENTS.md RULE 1).
It follows module declarations and `include!` from `src/lib.rs`, so test modules and test files pass.
It rejects test-only items outside the test modules.

### Provider workspace checks

`check/check.sh` checks rscrypto across the full target catalog. It checks
`rscrypto-rustls` separately, with the provider's own native and portable features,
on every catalog target with `std`, including both WebAssembly targets, iOS, and Android.
Bare-metal checks cover rscrypto alone. Workspace documentation and host builds include both crates.

The two mobile targets use `cargo build --lib` for native release and portable debug builds.
The pinned Clippy flags the initializer that Rust generates for Android thread-local storage even when the declaration already uses `const`.

For `wasm32-unknown-unknown`, Clippy and `provider.py features` omit `default` and `os-entropy`.
CI checks the remaining provider features on the pinned compiler and the MSRV.
The provider runs its connection tests on the host.

`provider.py features`, `no-c`, and `runtime` check empty, default, each individual feature, all production
features, and all features on the host and minimum-Rust toolchain. CI runs them in
the compatibility row. Usable TLS and QUIC feature
bundles also execute the connection matrix in native and portable modes:
mutual authentication, stateful/stateless resumption where available, exporters,
key updates, and closure against independent rustls crypto backends.
The `tls-cnsa2-aes` bundle has no curve and no RSA. It must run the `cnsa2_provider()` tests.
The `quic-endpoint` bundle (`aes-gcm` and `hkdf` only) runs the transport-neutral
QUIC key, Retry, and Initial-key tests without `os-entropy`.
Each feature row also runs `cargo tree -p rscrypto-rustls -e normal,build --target all`.
The gate rejects `ring`, `aws-lc-*`, `openssl-sys`, `boring-sys`, `cc`, and `cmake`.
The all-features row contains every additive dependency feature, so its graph
covers arbitrary feature combinations as well as the compiled rows.
The shared lockfile is not the gate: it includes rscrypto's dev-only crypto oracles.

Every `check/provider.py` mode, so `just check` as well, also requires `tools/Cargo.toml`, each tool manifest,
and `fuzz/Cargo.toml` to pin each `rustls` or `rustls-*` crate that they name with the same version and source
keys as `rscrypto-rustls/Cargo.toml`; features may differ. A tool inherits the pins of `tools/Cargo.toml` with
`workspace = true`, and no manifest may name a rustls crate that the provider does not pin. The tools and fuzz
workspaces have their own lockfiles, so a pin change makes the same edit in the provider, `tools/Cargo.toml`, and
`fuzz/Cargo.toml`, then refreshes those two lockfiles.

Dependency policy checks duplicate versions without dev edges, matching the
existing exclusion of dev-only duplicates. This keeps oracle-only features on
shared dependencies from appearing as production duplicates. A second pass keeps
every other deny rule, including wildcard checks, on the complete workspace graph.

`test/test.sh` and cross-target Nextest archives include both workspace members.
`lib/workspace_features.py` qualifies each feature with its package name, including
when Cargo-Rail selects only the provider. A workspace plan explicitly selects
`--workspace`; Cargo's root-package default would omit the provider.
Explicit `-p`/`--package` or `--exclude` runner arguments replace the wrapper's scope:
`--exclude` alone adds `--workspace`, and the two cannot be combined. Native features
then name only the selected packages and their workspace dependencies, which Cargo
accepts; for example, `just test -- -p rscrypto --lib hmac` builds only the core.
Coverage still measures core rscrypto
and its corpus replays. Package checks and publication explicitly select rscrypto.

## Generated P-384 assembly

`asm/p384_x86_64.py` and `asm/p384_aarch64.py` generate two things in `src/auth/p384_x86_64.rs` and `src/auth/p384_aarch64.rs`: the P-384 field kernels, and the x86-64 in-place point doubling.
The other assembly in those files is written by hand.
`asm/p384.py` is the entry point:

- `check` (run by `just check`) fails when a committed block differs from its generator.
- `write` generates the blocks again after a generator change.
- `simulate [--cases N]` runs every generated kernel in bit-exact x86-64 and AArch64 models against Python integers.
  It includes edge values and carry chains that random operands almost never reach.

`asm/p384_test.py` (part of `just test-scripts`) checks that edits and single dropped carries are detected.
Native differential tests against the portable implementation are the runtime evidence.

## Generated P-256 verification assembly

`asm/p256_x86_64.py` generates the x86-64 field kernels in `src/auth/ecdsa_p256_verify.rs`: BMI2/ADX
multiplication and squaring, and baseline addition and subtraction for public-input ECDSA verification.
`asm/p256.py` has the same `check`, `write`, and `simulate [--cases N]` modes as `asm/p384.py`, and simulates
the kernels in the same bit-exact x86-64 model against Python integers.
`asm/p256_test.py` (part of `just test-scripts`) checks that template edits and each kernel's first and last
dropped carry are detected.
Native differential tests against the portable field are the runtime evidence.

## Generated paired RSA assembly

`asm/rsa_pair_aarch64.py` generates `mul_kernel` and `square_kernel` in `src/auth/rsa_aarch64_pair.rs`, the Apple
AArch64 engine that runs an RSA private key's two CRT exponentiations in the two vector lanes.
`asm/rsa_pair.py` has the same `check`, `write`, and `simulate [--cases N]` modes as `asm/p384.py`.
Its simulator runs both kernels on bounds-checked memory against digit-serial radix-2^28 Montgomery reduction
in Python integers, for every supported prime width and two other block counts.
`asm/rsa_pair_test.py` (part of `just test-scripts`) checks that template edits and single-instruction mutations
are detected.
`private_exponentiation_matches_big_integer_power` in `src/auth/rsa/exponentiation/tests.rs` is the native differential evidence.

## Generated Keccak assembly

`asm/keccak_aarch64.py` generates the AArch64 Keccak-f[1600] kernels `src/hashes/crypto/keccak/aarch64_x*.S` for one,
two, and three states. Its docstring explains their structure.
`asm/keccak_aarch64_orders.json` holds the instruction orders that a search found by measurement on Neoverse V2 and V3.
`asm/keccak.py` has the same `check`, `write`, and `simulate [--cases N]` modes as `asm/p384.py`.
Its simulator compares each kernel with the permutation of FIPS 202. It also checks that a kernel restores the
registers of its caller and leaves no lane on the stack.
`asm/keccak_test.py` (part of `just test-scripts`) checks that single-instruction mutations are detected.
The tests in `src/hashes/crypto/keccak/kernel_test.rs` are the native differential evidence.

## Derived assembly provenance

Each `src/**/*_assembly_provenance.tsv` manifest pins the upstream archive, the upstream members, and the SHA-256 of
every committed output derived from them.
`asm/provenance.py check` fails when an output differs from its manifest, or when assembly under `src/` without an
`rscrypto contributors` copyright header has no manifest output.
It does not download upstream archives.

## Test entry points

| Script                   | Caller |
| ------------------------ | ------ |
| `test/test.sh`           | `just test` |
| `test/cross.py`          | `just test-cross prepare TARGET ARCHIVE`, `just test-cross run TARGET ARCHIVE` |
| `test/test-examples.sh`  | `just test-examples` |
| `test/test-miri.sh`      | `just test-miri` |
| `test/test-fuzz.sh`      | `just test-fuzz` |
| `test/test-fuzz-asan.sh` | `just test-fuzz-asan` |
| `test/coverage_report.py` | `just test-coverage` |
| `test/coverage_run.py`   | Coverage-only nextest target runner, invoked by `coverage_report.py` |
| `test/test-rsa-asm.sh`   | `just test-rsa-linux-asm`, `just test-rsa-macos-asm` |

- `just test-scripts` runs each `scripts/**/*_test.py` outside `scripts/ct`, with substitute executors.
- `just test-fuzz-asan` rebuilds the standard library and replays the selected corpus tests
  with address instrumentation, building `rscrypto` itself at opt-level 1 with debug assertions
  and overflow checks on. On AArch64 Linux it disables outlined atomics: the current
  rebuilt Rust runtime otherwise reads sanitizer shadow memory inside `__asan_init`, before
  that memory exists. Inline LL/SC atomics preserve the sanitizer checks and corpus inventory.
- Check recipes run `test/fixtures.py` before compilation.
  It verifies Git-visible payloads under `testdata/`, `tests/vectors/`, and
  `rscrypto-rustls/tests/vectors/`.
  Each directory's `SHA256SUMS` must cover its payloads, including new untracked inputs.
  Missing, extra, duplicate, changed, or symlinked inputs fail.
  `README.md` and `NIST-NOTICE.txt` are provenance metadata, not hashed payloads.
  Git-ignored scratch files stay outside this inventory.
  `test/provider_vectors.py` reproduces the provider's TLS/QUIC vectors from
  checksum-pinned RFC Editor text; it performs no cryptographic computation.
  `test/provider_credentials.py` generates equivalent fresh TLS credentials and
  independent signatures with pinned OpenSSL 4.0.3 in a new output directory.
  These scripts and `just test-provider-interop` run the OpenSSL 4.0.3 peer that
  `lib/openssl_peer.py` builds once per host from the checksum-pinned release
  tarball (static, under `~/.cache/rscrypto` or `RSCRYPTO_OPENSSL_CACHE`), so no
  host needs that version installed.
  `test/rsa_implicit_rejection_vectors.py --draft <text>` extracts the
  checksum-pinned RSA guidance draft's Appendix B, cross-checks every message
  with OpenSSL 4.0.3, and records seeded and Wycheproof decryptions;
  [fixture provenance](../testdata/rsa/implicit_rejection/README.md)
  records the command, seed, hashes, and unsupported 2049-bit import.
- `just test-provider-interop` builds the bounded loopback endpoint and runs the
  full suite/group/credential matrix in both roles against OpenSSL 4.0.3 and
  Go 1.27. Each row requires a full and resumed mutually authenticated
  connection. Go also supplies an independent exporter check. This POSIX process
  harness retains commands, source, versions, stdout/stderr, and results beneath
  `benchmark_results/`; `--quick` selects one diagnostic profile and is not full
  qualification. `--protocol tls12` runs only the opt-in TLS 1.2 suites, with the
  classical credentials and groups and the extended master secret required;
  `--protocol tls13` runs only the TLS 1.3 matrix. `--group NAME` (repeatable) restricts the TLS 1.3 groups,
  including the provider's opt-in SecP256r1MLKEM768 and MLKEM768; Go 1.27 has
  no MLKEM768, so those rows run against OpenSSL only. The ephemeral session files and exporter values protect only
  public test fixtures. The runner enforces timeouts and reaps peer processes.
  `just test-provider-interop --peer openssl --protocol tls13 --quick` also runs the documented ECH client.
  It checks the HTTP response, recovery after key rotation, and rejection of a certificate for the wrong public name.
- `just test-provider-bogo` prepares pinned upstream rustls and runner checkouts,
  applies the retained provider/fixture patches, and runs the declared TLS 1.2/1.3 profile.
  The rustls checkout is the commit of the provider's `rustls` pin: the `rev` of a Git pin, or, for one
  registry version (`=X.Y.Z`), the `git.sha1` that Cargo packaged in that crate's `.cargo_vcs_info.json`.
  The evidence records the version and the commit. Any other pin form, or a crate packaged without a clean
  VCS record, fails before the checkouts.
  Scope exclusions come from protocol/version requirements and the explicit profile,
  not observed failures.
  The shim opts into all six TLS 1.2 suites and all eight key exchange groups.
  EMS rejection cases run with the provider's mandatory-EMS policy;
  cases that need an initial successful legacy-master-secret handshake are outside that policy.
  Failures remain nonzero.
  The shim treats ML-DSA as an explicit `-verify-prefs` opt-in for the runner's default-policy tests;
  all signature operations still use this provider.
  `--test` narrows the campaign for diagnosis.
  It is not full-profile qualification.
  Run `just test-provider-bogo --test '*ECH*'` for client ECH.
  The shim selects rscrypto's HPKE suite for ECH and GREASE.
  The runner requires passes for AES-128-GCM, GREASE, authenticated retry configurations, and rejection of an incorrect public-name certificate.
  `summary.json` records each selected result and the upstream exit code.
- The `provider_*` fuzz targets call the provider's public API.
  Ordinary builds compile and lint them, and `just test-fuzz-asan` replays their
  committed corpora. Live campaigns use the normal
  `just test-fuzz --targets` front door with explicit duration and limits.
- The `tls-provider` benchmark selector and `just bench-provider-scorecard`
  use the [provider benchmark package](../tools/provider-bench/README.md) in the tools workspace.
  Default runs and CI measure the rustls TLS and QUIC peers.
  Explicit local TLS selectors also compare OpenSSL 4.0.3 unless you set `openssl=false`.
  Criterion measures complete TLS pairs and application records; the supplementary
  command retains individual latencies, process CPU, wire flights and process RSS.
- `just bench-provider-resources` uses the same production TLS fixture with a
  System-allocation observer on macOS/Linux. It shares signing keys and trust
  anchors, seeds separate ticket stores for concurrent resumed connections, and
  holds every pending pair live before releasing the workers. Reports retain
  configuration/preparation, individual-pair and concurrent live-heap peaks,
  allocation counts, source and binary identity, and cap failures. It does not
  measure latency or establish static stack or hostile-input bounds.
  `--portable` disables accelerated rscrypto backends. ML-DSA rows also isolate
  public-provider key loading, signing, and destruction, including owned DER,
  retained key storage, and compact mode's per-signature preparation. The exact
  measured signature is checked by the independent AWS-LC verifier afterward.
- Each ChaCha20 differential test must report execution of every backend marked runnable.
  All three tests must report the same inventory and target architecture.
  The inventory includes required features and availability.
  Portable-only and unavailable results do not claim accelerated execution.
- `just ct-test` runs the CT tooling regressions, the harness self-tests,
  and the raw timing exporter tests, without timing cases.
- Coverage publishes raw LCOV, its merged profile, the exact executable inventory, and `provenance.json`.
  `provenance.json` binds the report to the effective source, tool versions, suite arguments,
  the environment that affects execution, and the core artifact hashes.
  Schema 2 records discovered tests, ignored/filter status, executed tests, executable hashes,
  and profile counts per test and suite.
  The coverage-only target runner separates discovery profiles from test profiles.
  Collection requires every selected test to execute successfully and produce a nonempty profile.
  Executable replacement and incomplete publication fail; `provenance.json` is published last.
  Per-suite LCOV files remain in `coverage/suites/` and are hashed in provenance.
  The replay helper records consumed paths only during coverage collection.
  The collector reconciles those receipts with corpus hashes taken before and after each suite,
  including ignored local discoveries when requested.
  This does not authenticate a compromised runner, or detect a file that changed and was restored between checks.
  `test/coverage_test.py` exercises attribution and deliberate publication failures through `just test-scripts`.
- `just test-transfer` checks source binding, artifact integrity, safe extraction,
  and the pinned rustdoc compile-and-run contract, including deliberate failures.
  It needs the repository-pinned nightly and runs a small Rust fixture.

### SLH-DSA ACVP fixtures

`test/slhdsa_acvp.py derive` writes `testdata/slhdsa/acvp/sigGen.bin`, `sigVer.bin`, and the WASM
runtime subset `runtime.bin` from the pinned ACVP-Server SLH-DSA JSON. It fetches the files from the pinned commit, or reads them
with `--source DIR`, and refuses any file whose SHA-256 differs from the pin. The output is
deterministic; the fixture README documents the format. No recipe or check runs it: `just check`
verifies the committed bytes through `SHA256SUMS`.

### Cross-built tests

RISC-V, POWER, and IBM Z CI build on Ubuntu x86-64 with the `--ci-cross-build TARGET` tooling.

CI, CT, Bench, and Profile share two preparation actions:

- [cross-build/setup](../.github/actions/cross-build/setup/action.yml) runs the pinned cross-build installer and adds its Cargo tools to `PATH`.
  CI selects compiler-cache authority afterward.
  The other workflows keep compiler caching disabled.
- [cross-build/upload](../.github/actions/cross-build/upload/action.yml) requires the prepared suite and its runner tools.
  It keeps them together for seven days for CT and two days for other suites.
  A Bench suite is a directory with one sealed archive per catalog target, and it must hold at least one.
  Diagnostic logs retain their separate failure handling and retention periods.

Each workflow still owns its preparation command, runner selection, timeout, native execution,
and matrix. No multi-target matrix fails fast: each target is its own signal.

A cross-built test suite also holds the `introspect` example. Before its suites, `just test-cross run` executes it
on the target host and records the capabilities that runtime detection reports, and the kernels that it selects,
in `introspect.txt` and in `detection` of `summary.json`. The RISC-V run also prints the `isa` lines of
`/proc/cpuinfo`.
Then it runs the painted-stack measurements, and then the suites. A failed measurement fails the run at once. The run
does not judge the measurements: the CI `stack` job does that ([Painted stacks](#painted-stacks)).

Release qualification runs all four required RISC-V CT shards in the same matrix as the other native platforms.
Each shard downloads the same sealed build. Each shard has its own six-hour execution budget.
GitHub can rerun one failed shard and its verdict without another workflow dispatch.

Push CI and optional CT use a separate [RISC-V](../.github/workflows/riscv.yml) run to limit queue time.
The runner checks out the caller's commit and downloads the caller's prepared archives.
`lib/dispatched_run.py` reports the result to the caller.

- If no runner starts within 30 minutes, the dispatcher cancels the run and reports a skip.
- A started run must pass within 180 minutes for CI tests or 360 minutes for each CT shard.
- A failure in another job leaves the other jobs running.
- For CI, `require_riscv` removes the queue limit. For CT, it puts RISC-V in the native matrix.
- Fork pull requests skip the dispatch because their token has read access only.
- The dispatcher sets `run-id` at dispatch and `skipped=true` only for a queue timeout.
  The CI `stack` job uses those outputs to find and judge the stack measurements.

Initial reads of the dispatched run and its jobs may return 404 before GitHub exposes them.
The dispatcher retries those responses within its existing polling-error budget, only until a runner starts.
A missing parent run and authorization failures remain fatal.
Cancellation waits for a completed run; a 202 acknowledgment or 409 conflict is not proof that it stopped.
If normal cancellation does not finish within a minute, cleanup tries force-cancel.
If completion cannot be confirmed within the cancellation budget, cleanup fails and retains the run ID.

Only the dispatching job holds `actions: write`; it runs no build or test tooling.
`lib/dispatched_run_test.py` and `test/cross_workflow_test.py` check these outcomes and that wiring through `just test-scripts`.
The actions do not select tests or qualify targets.
`test/cross_workflow_test.py` exercises the action shell steps, including installation failure and either missing archive,
and checks their caller/consumer wiring through `just test-scripts`.
The transfer regressions in `just test-transfer` remain responsible for source, compiler, target, suite,
and file-integrity checks.

Test preparation and native execution retain these contracts:

- The build runs the same target-specific checks.
  It builds all release tests in both dispatch modes.
- Nextest archives move to the matching native runner.
  Its `--ci-cross-run TOOLS_ARCHIVE` tooling only runs them.
- The test bundle uses XZ compression; existing gzip bundles remain readable.
- Doctests compile and run on the native CI rows only.
- Transferred tests use the `cross` Nextest profile on hardware and `emulated` under QEMU.
  The SLH-DSA small-set independent-implementation comparisons run in the native CI jobs. [Nextest profiles](../.config/nextest.toml)
- `just test-cross run ... --emulated` (the RISC-V QEMU jobs of CI) runs only the native-dispatch suites,
  which select the extension kernels, under the `emulated` profiles. They skip SLH-DSA signing, which
  chains millions of hash calls through the same kernels and runs on every native row, and give each
  other test 16 minutes under emulation. The run takes no painted-stack measurement: the RISC-V
  hardware run takes them, and the CI `stack` job judges them.
- Preparation is not a runtime pass.
- The Rust release profile, target compiler, feature sets, and test assertions do not change.
- Profile CI uses the same exact-artifact transfer boundary for x86-64, AArch64, RISC-V, POWER,
  and IBM Z.

Each preparation job also cross-builds the pinned `just`
and Nextest tools into a separate archive bound to the source.

- The native bootstrap verifies that archive, and the ELF architecture of each tool,
  before it adds the tool directory to `PATH`.
- No Cargo tools compile on the execution runner.
- Both Nextest builds use the same locked crate release.
  The producer and consumer identities must match, except for the host architecture.
- GNU cross-compilers and target libc development packages
  come from the same Ubuntu CI archive as native provisioning.
- The x86-64 preparation jobs use the shared Cargo Rail compiler cache.
  Trusted `main` pushes can populate it.
  Other jobs with credentials are read-only, and pull requests from forks build cold.
- The native execution jobs enable no compiler cache,
  because they run the sealed programs without compiling the crate.

Cross-builds run dependency build scripts and procedural macros on x86-64.
They keep the target runtime evidence, but they do not qualify those tools as native POWER, IBM Z,
or RISC-V host programs.

The archive records the Git revision, the effective source digest, the compiler, Nextest,
the release settings, and the digest and executable bit of every file.
Execution rejects different sources, missing or changed files, inherited selection overrides,
and the wrong host architecture.
The source checkout supplies fixtures, and it must match the build checkout,
including untracked source files.
CI downloads only the named artifact from the current workflow run.
Artifacts are not shared caches.
The build runner and the artifact service stay trusted.
Digests detect corruption and mismatches.
They do not detect a compromised producer that forges its own metadata.

### Examples, Miri, and fuzzing

- Example names and feature requirements come from Cargo metadata.
- Use `just test-miri --rsa` for the focused RSA scope.
- Use `just test-fuzz --targets A,B` for an explicit group of fuzz targets.
- `just test-fuzz --build` builds every fuzz target without starting fuzzing.
- `fuzz_ci.py plan` (CI only) accepts a manual dispatch, or the schedule with the daily campaign.
  It selects the requested exact target names, the daily rotation, or every target,
  in every package that contains each name, and validates the live-fuzzing budget.
- `fuzz_ci.py restore` merges the corpus checkpoint into the working corpora by SHA256.
  It rejects symlinks and invalid hashes and preserves committed seed files.
  `snapshot` prepares a new checkpoint after successful replay and fuzzing.
- `fuzz_ci.py retain` minimizes the planned corpora and collects branch coverage with
  the pinned compiler's LLVM tools. It keeps committed regression seeds even when edge
  minimization drops them. The merge runs the built production fuzzer directly because
  `cargo-fuzz` 0.13.2 can return success after a failed `cmin` merge.
  A failed merge, replay, or coverage export cannot publish a successful campaign.
  `target/fuzz-logs/campaign.json` binds the compiler, effective source, selected targets,
  binary hashes, and corpus hashes to each report. `branch-gaps.json` lists unobserved
  outcomes in production code, including parser, decrypt, and verify paths; it does not
  prove those outcomes are feasible. Coverage is specific to the recorded corpus and build.

## Constant-time evidence

| Script                 | Caller |
| ---------------------- | ------ |
| `ct/zig-cc.sh`         | `ct/artifacts.sh`, `ct/binsec.py`, `stack/frames.py` |
| `ct/test.sh`           | `just ct-test` |
| `ct/build-tools.sh`    | `ct/artifacts.sh` and `ct/dudect.sh` share Cargo target variables and LLVM tool lookup. |
| `ct/artifacts.sh`      | `just ct-artifacts`, `ct/full.py` |
| `ct/dudect.sh`         | `just ct-dudect`, `ct/full.py` (preparation only) |
| `ct/dudect_execute.py` | `ct/dudect.sh`, `ct/full.py`, `ct/replay.py` |
| `ct/memcheck.py`       | `ct/full.py` |
| `ct/renew_waivers.py`  | `just ct-renew` |

- `ct/full.py`, `ct/binsec.py`, and `ct/validate.py` implement `just ct-full`, `just ct-binsec`,
  and `just ct-validate`.
- `just check` runs `just ct-validate --manifest-only`. It fails when the public API differs from the reviewed
  inventory. Classify each new operation in `ct.toml`, then update the item count and digest of every target.
- `ct/manifest.py` owns the shared target and measurement selection.
- `ct/provenance.py` owns the shared file hashing and build identity.
- `ct/linked_image.py` reads the linked ELF, PE, or Mach-O binary and its linker map, so that
  `ct/asm_heuristics.py` can describe data references independently of their placement.
- The other Python files under `ct/` implement local artifact provenance, disassembly analysis,
  report parsing, and their focused regression tests.

`just ct-dudect --smoke` uses each selected case's `smoke_samples` from `ct.toml`.
`--samples` overrides the environment sample setting,
and the environment setting overrides the manifest smoke budgets.
Each smoke case keeps its own measurements.
The latest report summarizes the selected cases and their requested budgets.

### Waiver renewal

A waiver binds the backward slice of the condition it reviewed (`slice_sha256`,
[docs/constant-time.md](../docs/constant-time.md#evidence-model)), so it goes stale only when the condition
changed or, for an open slice, when its function changed.
A stale waiver fails the verdict; the evidence and timing of the run are still complete.
A branch that decides from constants alone needs no waiver
([docs/constant-time.md](../docs/constant-time.md#evidence-model)). The verdict reports a waiver of such a branch
as matching an accepted finding: delete it, do not renew it.

#### Build review inputs without timing

Waiver review needs the linked program, its disassembly, and the compiler files that identify its data and instructions.
Keep the complete `release/artifacts` directory with its provenance for each reviewed target.
The [CT review builds](../.github/workflows/ct-review.yml) workflow produces these files on demand.
It builds the seven Linux and Windows targets with waivers. It cross-compiles POWER, IBM Z, and RISC-V.
It runs no measurements. Only [Release qualification](../.github/workflows/qualify.yml) can qualify the final commit.

1. Check the retained review files before you start a build.
   Use the files from the last review if they match the conditions in `ct.toml`.
2. For a new candidate, run `gh workflow run ct-review.yml --ref main`.
   To rebuild only missing inputs, add a list such as `-f architectures=x86_64-linux,x86_64-win,s390x-linux`.
   If the old files are missing, add `-f rebuild_previous=true` to that command.
   The same jobs then build the previous core release and compare the two sets of files.
   The workflow selects the most recent `v[0-9]*` tag on the first-parent history of `main`.
3. Download the results with `gh run download RUN_ID -p 'review-*' -D target/ct-review/RUN_ID`.
   GitHub retains these files for 90 days. The Arm64 Linux job includes GNU and musl.
   Failed jobs keep partial files for diagnosis. Check the report and provenance before use.
   With both builds, read `candidate/target/ct/TARGET/release/review/renewal-record.md` in each download.
   With retained files, run `just ct-renew` as shown below.
4. On the physical Mac, run `just ct-artifacts --target aarch64-apple-darwin` for each missing build.
   A separate checkout of the reviewed release can supply the old files.
   Keep the outputs apart. Each build replaces its own target directory.
5. Review each changed condition. A missing old condition needs a fresh review.
   Reserve the full timing, fuzz, and Miri runs for the final commit.

The build script returns 3 when its report contains findings. The workflow keeps those findings for review.
It cannot update waivers or authorize publication.

To check changed Memcheck sites separately, use `-f memcheck_only=true` with a list of Linux platforms.
Each native job builds the candidate harness, runs Memcheck and keeps the report and XML files in `memcheck-TARGET`.
This mode runs no timing cases. It cannot supply qualification evidence.

#### Compare the two builds

`just ct-renew --target TARGET --reviewed-artifacts REVIEWED --artifacts NEW --out DIR` prepares the review.
`NEW` is any retained CT artifact directory of the run.

- It runs the gate's scanner on the new artifacts (`ct/asm_heuristics.py`, with slices from
  `ct/condition_slice.py`).
- For each stale waiver, it finds the reviewed branch in `REVIEWED` and lists the new branches of the same kind
  in the same function, with their slices and identities.
  A candidate whose slice is unchanged differs only because its open slice binds the function:
  confirm its open leaves.
- For each stale waiver, it shows the instruction identities that changed in its function, ignoring offsets.
  Read this diff first. If it is empty, or holds only placement, such as a symbol name that moved,
  the identity is binding placement: fix `instruction_identity` and re-encode on the reviewed artifacts
  (below). Do not renew such a waiver by review.
- It lists every enforced `select_branch` finding that no waiver covers, with its slice and identity.
- It writes `renewal-record.json` and `renewal-record.md` under `--out` and changes nothing.
  To renew a waiver, set its `slice_sha256` to the reviewed candidate's identity and update `reviewed_at`.

After an identity fix,
`just ct-renew --target TARGET --reviewed-artifacts REVIEWED --reencode-from COMMIT --out DIR`
re-encodes the waivers of `TARGET`. `COMMIT` is the commit whose scanner gave the current identities, and
`REVIEWED` holds the artifacts that the waivers were reviewed against.

- It finds the branches of each waiver with the scanner of `COMMIT` and the same branches with the current scanner.
- A waiver moves to its current identity only when each branch keeps its instructions, edges, and open reasons,
  and all of its branches get one identity. It refuses every other waiver, which then needs a review.
- It writes `reencoding-record.json` and `reencoding-record.md` under `--out`: the old and the new identity
  of each waiver, and the slice diff of each refusal. It exits with status 3 when it refuses a waiver.
- `--apply` then changes only the `slice_sha256` of each re-encoded waiver in `ct.toml`.

A call defines every register that the target's calling convention lets the callee change.
On Windows x86-64, `rsi` and `rdi` keep their values across a call; every vector register is still clobbered,
because callees may change the upper bits of `xmm6`-`xmm15`.

### Constant-time verdict

`ct/full.py`, `ct/artifacts.sh`, `ct/validate.py`, and `ct/asm_heuristics.py` exit with status 3 when the
evidence is complete and its findings fail the verdict. Other nonzero statuses mean missing or inconsistent evidence.
The Constant-Time `evidence` matrix jobs fail only for missing evidence, so a finding on one platform never cancels
another platform's timing. A green evidence job is not a passing report.
Each job uploads its JSON reports first. The `verdict` job downloads only those reports and runs `ct/ci.py verdict`.
It checks the source commit, target, coverage, and findings, including both GNU and MUSL reports on ARM64.
Required RISC-V shards must share one build and cover every required timing case exactly once.
Optional RISC-V dispatches supply their own results. A diagnostic run cannot qualify a release.

### Transferred CT

RISC-V, POWER, and IBM Z use `just ct-full --target TARGET --prepare-archive ARCHIVE` on the x86-64 build host, and `--run-archive ARCHIVE` on the matching native hardware.

- Preparation keeps strict API and artifact validation, the generated-code checks,
  and the cleanup sentinel.
  It also compiles and disassembles the exact DudeCT executable that will be timed.
- The consumer verifies the source and the artifacts.
  It then runs the full manifest campaign, with the same sampling, threshold, and per-case timeouts.
- `--dudect-shard K/N` times only shard K of N disjoint sets of the required cases.
  RISC-V uses four shards. The scheduler assigns the slowest cases first using measured RISC-V durations.
  Each of the two long SLH-DSA signing cases runs separately.
  Other targets use the timeouts to estimate cost. Scheduling changes no test, sample count, or timeout.
- The native runner measures the prepared binary without rebuilding it.
- The preparation job retains one sealed build per target.
  [cross-build/measurements](../.github/actions/cross-build/measurements/action.yml) sends the JSON verdict and the measurement archive as separate files.
  The archive contains reports, logs, raw samples, Memcheck data, and the preparation identity.
  Its `shared/prepared.json` records the SHA-256 of the source archive under `metadata.transfer.archive_sha256`.
  To inspect the binary, use the matching `<target>-ct-prepared` artifact from the preparation run.
- Only the three targets in `lib/cross_build.py` can use this transfer mode.
  It cannot bypass native BINSEC on targets that need it.

### DudeCT runs

DudeCT prepares one binary, disassembly, symbol map, linker log,
and provenance snapshot for each invocation, under `target/ct/<target>/<profile>/dudect/runs/<run>/shared/`.

- The bundle is read-only after preparation.
- Each `ct-full` case runs the release-profile library test in a fresh process with one test thread.
  It writes its own CSV, stdout, and report under `cases/<manifest-name>-<unique>/`.
  Reports reference the shared files and their hashes; they do not copy them.
- A failed screening measurement fails the case. A passing required case needs confirmation when its absolute t-statistic reaches `review_fraction` of the threshold.
  Confirmation uses the same binary, a fresh seed, and `sample_factor` times the samples. Both measurements must pass.
  The manifest sets both values in `[dudect_confirmation]`. [Timing decision](../docs/constant-time.md#dudect-decision)
- Standalone selection evidence is under the same run's `selection/` directory,
  with a small latest report at `dudect/dudect-report.json`.
- A failed preparation or execution cannot reuse the measurements of an earlier run.
- Historical runs stay on disk until you remove them.
  Full reports list only their current run.

### Memcheck runs

`ct-full` runs `ct/memcheck.py` on each target whose `ct.toml` row sets `memcheck = "required"`.
It uses the binary that DudeCT prepared; a target with no DudeCT case prepares the same binary.
[Memcheck evidence](../docs/constant-time.md#memcheck)

- The installer builds the pinned Valgrind from `[ci-memcheck]` in `.config/tooling.toml` and exports it as
  `RSCRYPTO_VALGRIND`. It stays off `PATH`, so Gungraun keeps the Ubuntu Valgrind.
  A cross-run CT lane sets `RSCRYPTO_REQUIRE_MEMCHECK=1`; cross-run test lanes skip the build.
- Each root runs in its own Memcheck process. The report is `memcheck/memcheck-report.json`, beside one XML
  report and the output of each process.
- A shard runs every Nth canary and root, so the RISC-V shards share the work.
- A root skips each target that its `unexecuted` table names, and the report lists it with the reason.
- Valgrind 3.28.1 fails a VEX assertion on large AArch64 blocks with origin tracking, so every lane uses
  short unchased blocks.

### Replay

`just ct-replay --target TARGET --source-root SOURCE --archive ARCHIVE --out OUTPUT --case CASE` repeats prepared POWER, IBM Z, or RISC-V cases three times on one allowed CPU.

- `--case` takes an exact manifest case, a comma-separated list of cases, `mldsa` for every required
  ML-DSA kernel case.
- The suite lists all planned cases, keeps each case's original budget and every result,
  and fails if any required case fails.
  A tooling failure leaves the inventory explicitly incomplete.
- `--repetitions 1` measures each case once, at the same sample count.
- The target defaults to RISC-V for existing callers.
  It must match both the archive and the physical runner.
- Replay validates the original source and the transferred binary,
  keeps the manifest sample count and timeout, and keeps all results at threshold 10.
- Timing failures do not shorten the planned campaign.
  Execution failures do.
- Host snapshots record affinity, frequency settings where the host exposes them, load,
  and processes.
  They do not guarantee an otherwise idle machine.

Replay is diagnostic evidence, not full qualification.

### Diagnostic CT runs

The CT workflow's `diagnostic_case` input takes exact case names, a comma-separated list,
or the `mldsa` group, on any requested Linux architecture.
Native rows run `ct-full --dudect-case`.
Cross rows (POWER, IBM Z, RISC-V) verify the complete prepared archive and replay the cases once.
These runs provide scoped evidence and do not qualify a release.

For a P-384 public-key diagnostic on RISC-V, set `architectures` to `riscv64-linux`
and `diagnostic_case` to `ecdsa_p384_public_key_fixed_vs_random_secret`.

The planner rejects unknown cases and unsupported targets before it schedules builds.
Release callers, and manual runs with no diagnostic input, keep the full required lane.

## Secret stack evidence

| Script             | Caller |
| ------------------ | ------ |
| `stack/frames.py`  | `just stack-frames [--target TARGET]... [--profile PROFILE]... [--portable \| --all-configurations] [--rustflags FLAGS] [--json PATH] [--evidence DIR] [--whole-calls GROUPS \| --mldsa-preparation] [--allowances FILE] [--budgets FILE] [--write-budgets FILE]`, `just stack-budgets` |
| `stack/msvc-link.sh` | `stack/frames.py`, as the linker of its Windows programs |
| `stack/residue.py` | `just stack-residue [--board BOARD]... [--backend native\|portable]... [--output DIR]`, or `--native-secrets`, or `--native-slhdsa --output DIR` |
| `stack/painted.py` | `just stack-allowances [--check [FILE]] [--output DIR]`, `just stack-worker [--all-configurations \| --portable] [--debug] [--check [FILE]] [--output DIR]`, `just stack-debug-frames [--target TARGET] [--portable \| --all-configurations]` (also the CI `debug frames` job), `scripts/test/cross.py`, `painted.py judge REPORT... --expect TARGET...` (the CI `stack` job) |

### Frame review

`stack/frames.py` reviews each scrubbed secret-worker boundary of `rscrypto` and `rscrypto-rustls` in a linked program.
It covers the five Linux targets, Windows on x86-64 and Arm64, macOS on Arm64, and Thumbv6-M.

It covers two profiles of `tools/Cargo.toml`. `release-symbols` has the release settings of this repository, and
`default-symbols` has the default ones of Cargo, which most users build with. `--profile` selects one.

`--whole-calls GROUPS` instead reviews whole public calls, for comma-separated groups or `all`:
`mldsa-preparation` (owned and borrowed preparation for all three parameter sets, with separate
roots that include successful destruction), `mldsa-signing` (deterministic, prepared hedged
signing, and verification), `mlkem` (key generation, encapsulation, decapsulation, and prepared
decapsulation for all three sets), `xwing` (the same four X-Wing operations), `hpke` (HPKE
DeriveKeyPair, single-shot seal, and single-shot open for the X25519 and X-Wing suites), `hpke-in`
(DeriveKeyPair and sender and receiver setup with a caller's allocator, for both suites),
`aead-records` (in-place seal and open for AES-128-GCM, AES-256-GCM, and ChaCha20-Poly1305), and
`composite` (deterministic, hedged, and prepared signing, and verification, for ML-DSA-65 with
Ed25519 and with ECDSA P-256). `--mldsa-preparation` is shorthand for its first group.
Both kinds include recoverable error branches. `--evidence DIR` retains the binary,
its hash, symbol tables, relocations, disassembly, complete parsed call graph,
source hashes, compiler identity, and reports in a new directory for each target, configuration, and profile.
A review of whole calls uses only the `release-symbols` profile.

- It builds `tools/frame-review` with `-Z emit-stack-sizes` and
  `-C llvm-args=-emit-jump-table-sizes-section`. Each flag adds only a non-allocated ELF section
  of compiler records: frame sizes, and the address and entry count of each jump table.
  Three builds and reviews run at the same time.
  Windows and macOS programs have no such sections. For them, the compiler writes each frame size as a remark, and
  the build keeps the remarks next to the binary.
  The binary runs every ML-DSA, ML-KEM, X-Wing, HPKE, and composite ML-DSA public operation once, each public
  operation that uses the `scrubbed` helper once, and
  AES-GCM and ChaCha20-Poly1305 seal and open at lengths that reach each length-selected worker.
  It also links every table of functions that `rscrypto-rustls` gives to rustls, except on Thumb.
- The review finds each linked worker of the two `scrubbed` helpers, in `src/backend/stack.rs` and in
  `rscrypto-rustls/src/scrub.rs`. The name of a worker carries the size of its scrub. `BOUNDARIES` in `frames.py` names
  the workers with a scrub of their own.
- The build also lists the workers in the two compiled libraries. The review fails when the binary links none for one
  of their functions. A library does not hold an inline or generic function that nothing calls, so the list cannot
  show it. Workers with the same code can be one function with several names.
- A named boundary can state the targets whose artifact links its workers, and whether a
  `--portable` build does; elsewhere it is skipped rather than failed.
- The SHA-2 and BLAKE3 kernels also process public data. For them, the review starts from each function that
  calls the scrub: what this function calls on a path to a kernel must fit. A kernel without a scrub must
  not use the stack. On x86-64 Windows, the SHA-2 kernels with hash instructions have a scrub of their own size,
  because they save vector registers of their caller.
- Another compiler version can make a worker deeper, by up to 192 bytes in a comparison of four versions (2026-12-31).
  So leave at least 64 bytes when you set a size. `RUSTUP_TOOLCHAIN=nightly-DATE just stack-frames` reviews the code of
  another nightly.
- The depth of a `scrubbed` worker stops at another `scrubbed` worker. It also stops at a worker of a named boundary,
  when the same function then calls a scrub of that boundary's size. It continues through a jump to a worker, because
  no scrub can follow a jump.
- The depth also stops at a libc call, and at the entropy source that the user of `rscrypto-rustls` supplies. These get
  no secret from the worker. But their first frames save its registers, so each such call adds 512 bytes.
- In the default profile, a panic unwinds. The code that only the unwinder enters does not count. The unwinder saves
  registers deeper than each scrub, so no scrub covers a panic.
- Linux targets other than the host link through `ct/zig-cc.sh`, with the pinned Zig on the Mac.
  POWER links against glibc 2.32,
  the first release with the IEEE-128 `printf` entry points that Zig's ppc64le libunwind calls.
  Windows programs link through `stack/msvc-link.sh`, which needs no Windows SDK: each missing symbol becomes an
  import. Thumb links with the linker of the toolchain.
  The linked binaries are reviewed, never run.
- Frame sizes come from the compiler's records. A frame that starts at a multiple of a large alignment also gets
  the gap that its record leaves out. Calls come from the linked disassembly, resolved by address.
- Code without a record, such as hand-written assembly and the precompiled standard library, gets a frame from
  its instructions. One region covers the symbols that a routine reaches by direct jumps or by running
  off its end, because ELF-visible labels split a routine and a jump keeps its frame. The frame is the
  sum of the region's stack decrements: pushes, immediate subtractions, and on x86-64
  `and $-N, %rsp`, counted as `N - 8` because the ABI keeps `rsp` 8-byte aligned.
  On x86-64, `movq OFF(%rsp), %rsp` is accepted only after `movq %rsp, %R`, decrements,
  and `movq %R, OFF(%rsp)` into bytes those decrements allocated, with no branch, call, address
  escape, or overlapping store between the store and the reload, and no other stack-address
  escape in the region. An indexed stack operand, such as `(%rsp,%rax,8)`, is accepted only as
  the source of a `mov`, `movz`, or `movs` load into a register other than `rsp`. A load writes
  no stack memory. A decrement inside a backward branch, an unresolved jump, any other indexed
  stack access, any other stack-pointer write, or an access below the stack pointer beyond the
  red zone leaves the frame unknown. One access there is accepted: a store of zero clears a slot
  that the routine released, so the frame includes the slot. Calls leave the region; jumps out of
  it are charged below its frame.
  Each derived frame appears in the report's assumptions.
- On x86-64, IBM Z, and RISC-V, a register jump through a compiler jump table is resolved when an
  unsigned bound check precedes it, every instruction in between is a table step or a store, no branch
  enters that span, and every relative entry for every checked index, read from the linked image,
  lands on an instruction of the same function. Its destinations then add nothing beyond that
  function's frame and calls.
- A jump table whose index no bound check proves gets its index range from the compiler's
  jump-table record. LLVM omits the check when the index cannot leave the table, as in an
  exhaustive `match` on an enum. A check proves nothing when a branch enters at its fall-through,
  or when the tool does not read its form, such as the signed IBM Z `cijh`. Such a jump is
  resolved only when four conditions hold:
  1. The table base has an entry count in the binary's `.llvm_jump_table_sizes` record.
  2. Each instruction from a start row through the jump is a table step or a store. It can also be a
     load on RISC-V, or an instruction on IBM Z that writes only its first operand. Such an instruction
     writes an unknown value, which no later step accepts. A register that the steps read before they
     write it holds the index, and the steps scale it by exactly the 4-byte entry width.
  3. No branch enters after the start row. A branch may enter at the start row, because the
     record, not the path, bounds the index.
  4. Each recorded entry, read from the linked image, lands on an instruction of the same
     function.
  The residual assumption is that the index is in range, unless the program already has undefined
  behavior. A binary without the record, such as a `--binary` artifact built without the flag,
  keeps such a jump unresolved.
- On Thumb, the table follows its jump. The jump is resolved when it ends the compiler's own sequence of steps, and
  no branch enters that sequence.
- Each resolved table appears in the report's assumptions, and a table that no bound check
  proves appears as an `unchecked jump table`. Any other register jump stays an indirect transfer.

The review fails when:

- a worker's depth below its caller is larger than the scrub buffer;
- a worker of a named boundary reaches capability detection;
- a caller of a worker does not also call the scrub, or it ends with a jump to the worker. A worker of the
  same boundary and a `scrubbed` worker can call one without a scrub: their depth includes it, and their own callers
  must call the scrub. A closure that calls a worker and has no scrub is a worker too;
- a path cannot be bounded: a function without a frame record or derivable frame, an indirect transfer,
  an unresolved import, or recursion.
  These paths are reported, never dropped.
  Traversal continues below missing frame records to retain their callbacks and
  cleanup edges. Reports show one shortest witness for each unresolved edge;
  the retained graph preserves alternate callers.

#### Stack budgets

[`.config/stack-budgets.json`](../.config/stack-budgets.json) holds one owned-bound budget for every
`--whole-calls all` root, per Linux target and per native or `--portable` build: the reviewed bound
plus 12.5%, rounded up to 1 KiB.

- The CI `stack` job reviews both builds of each Linux target against the file. A root fails when its
  owned bound is unresolved, it has no budget, or the bound exceeds the budget; a budget for a root the
  review no longer has also fails. It composes the libc allowances that the same CI run measured
  ([Painted stacks](#painted-stacks)), so a root also fails when it has no whole-call bound or its
  whole-call bound exceeds the 8 MiB worker cap. No allowance is committed.
- `just stack-budgets [--target TARGET]...` rewrites the reviewed entries from the current bounds and
  refuses while any bound is unresolved. Run it after a reviewed change moves a bound, and commit the
  file with that change.
- The CI `stack` job runs `x86_64-linux.sh --ci-stack`, which installs `llvm-tools`, the four other
  Linux targets, and the catalog's Zig. It judges the painted-stack reports, writes their edge allowances,
  then runs `frames.py --whole-calls all` with them. The x86-64 build links natively and the
  others link through `ct/zig-cc.sh`, as on the Mac. Without Zig, the review links a non-host target
  with its GNU cross compiler when one is on `PATH`.

#### Preparation bounds

The preparation review reports two bounds for each root.

- `owned_bound_bytes` covers the code linked into the artifact:
  rscrypto and the linked parts of the Rust standard library.
  Traversal stops at each declared edge.
  A declared edge charges only its caller's frame and call slot.
  For each edge, `declared_edges` lists the call sites and the maximum stack depth
  at the edge's entry over all paths (`max_entry_depth_bytes`).
- `whole_call_bound_bytes` composes the owned bound with a measured allowance for
  each declared edge that the root reaches:
  `max(owned bound, max over edges of (entry depth + allowance))`.
  It is null until every reached edge has an allowance, and the review fails.
  When a root's complete graph resolves, the static whole-call bound applies
  without allowances. That requires a root that reaches no libc import.
  `whole_call_bound_basis` names the rule that applied.

Each of these declared edges has a measured allowance: the libc imports `calloc`, `malloc`, `free`,
`memcpy`, `memmove`, `memset`, `memcmp`, `bcmp`, `getauxval`, `getpid`, `mmap`, and
`madvise`, named by a GOT relocation or a PLT stub. `getauxval` is the AArch64, POWER,
and IBM Z Linux capability read. `getpid`, `mmap`, and `madvise` are the process-origin
calls of `src/platform/process.rs`. In glibc 2.39, each one is a system-call wrapper:
`getpid` in `sysdeps/unix/sysv/linux/syscalls.list`, `madvise` in
`sysdeps/unix/syscalls.list`, and `mmap` in `sysdeps/unix/sysv/linux/mmap64.c`.

The `hpke-in` roots pass the frame review's bump arena, `ReviewArena`, as their
allocator. The arena reserves blocks from a static buffer and never frees them.
So these roots reach no allocator edge, such as `posix_memalign`, and their bounds
cover rscrypto's frames plus the arena's. A caller that passes its own allocator to
an `_in` form adds that allocator's depth. Each `hpke-in` root also drops what it
creates, so the drop and the deallocation are in its call graph.

Cold first-call detection is otherwise owned code: the lock-free capability
cache, CPUID, STFLE, RISC-V hwprobe, and the AArch64 `DataIndependentTiming` probe.
Detection reads no environment variable.
Any other import, IFUNC relocation, indirect transfer, missing frame record, or
recursion keeps the owned bound null, and `owned_unresolved` lists it.
An entry depth is null while the owned bound is null.
`recorded_entry_depth_bytes` is then diagnostic information only.

`--allowances FILE` supplies the measured allowances, as JSON:
`{TARGET: {"libc": IDENTITY, "edges": {EDGE: BYTES}, "evidence": OPTIONAL}}`.
An allowance is the stack an edge may use below the stack pointer at its entry,
including its red zone and every callback it runs.
It applies only to the named deployed libc, and for detection also to the kernel.
The review rejects unknown edge names, negative or non-integer values, and a
missing libc identity. It records the identity and the file's hash, and copies
the file into the evidence directory. It cannot check how a value was measured.
Without the file, every root that reaches a declared edge fails.

Assumptions and limits:

- libc `memcpy`, `memmove`, `memset`, `memcmp`, and `bcmp` count as frameless leaves plus the target red zone.
  Each scrub report lists this assumption. Preparation reports make no such
  assumption. A declared edge needs a measured allowance, and every other
  import and loader/IFUNC selection stays unresolved.
  When the owned bound or the whole-call bound is null, the sum of known
  frames is diagnostic information, not a stack bound.
- Panic exits are listed but not counted, because they do not return.
- The tool does not check where the buffer sits inside the scrub frame.
  It checks only that the scrub's extent can hold the buffer.
- The review of whole calls covers only the Linux targets.
- It is static build evidence for the reviewed compiler, target, and features.
  It does not run the binary.
  The preparation roots use `Global`, and the `hpke-in` roots use the review arena.
  Neither bounds an arbitrary caller-supplied allocator, enclosing TLS/worker frames,
  or asynchronous signal handlers.
  Caller-owned prepared storage is outside the borrowed preparation call's frame.
  `--binary` reviews a supplied artifact; its build configuration and source
  identity need separate evidence.

`stack/frames_test.py` (part of `just test-scripts`) checks the parsing and failure rules on synthetic disassembly for each architecture.

### Painted stacks

`stack/painted.py` measures native stack use on a painted, guarded private stack. It builds
`tools/stack-paint` with the shipping release profile (fat LTO, one codegen unit, overflow checks,
panic abort, no target CPU flags), once per dispatch configuration, unless `--binary-dir` names
prebuilt binaries. The worker also builds with `--debug` in Cargo's default `dev` profile, which a
downstream debug build uses. That build keeps full debug information in code generation, because it can
enlarge unoptimized frames, and strips it only from the linked binary, which changes no code.

- The library maps a private stack between two inaccessible 1 MiB guards, fills it with a paint byte,
  and runs one call on it through a small assembly wrapper for each ABI: x86-64 System V and
  Windows, AArch64 Linux and macOS, POWER ELFv2, IBM Z, and RISC-V. A Linux wrapper passes up to six
  integer arguments, as `mmap` needs, and the Windows and macOS wrappers pass up to three. On Windows the
  wrapper also moves the TEB stack bounds to the private stack for the call. After the call, the lowest byte that lost its
  paint gives the high-water mark. A changed lowest 4 KiB stops the run.
- `just stack-allowances [--check [FILE]] [--write FILE --evidence NOTE] [--output DIR]` runs on a
  Linux GNU host. It calls each declared edge of the [preparation bounds](#preparation-bounds) through
  the symbol the executable binds: memory functions over sizes 0 to 64 MiB, alignments, overlaps,
  and equal or different inputs; `getauxval` for every type; `getpid`, `mmap` of one private anonymous
  page and of zero bytes, and `madvise` with invalid advice and `MADV_WIPEONFORK`; and `malloc`,
  `calloc`, and `free` in
  first calls on fresh threads, a pseudo-random workload across every bin size and the mmap threshold,
  bulk release, frees of other threads' chunks, and failure returns. Every call alternates two paints.
  The allowance is the deepest use below the entry stack pointer, rounded up to 16 bytes, plus the ABI
  red zone, then 12.5% more, rounded up to 64 bytes. The report records the libc version and package,
  the hash of the loaded `libc.so.6`, the kernel, the CPU, and the hardware capabilities, because the
  loader's IFUNC selection depends on them.
- `just stack-worker [--all-configurations | --portable] [--debug] [--check [FILE]] [--write-budgets [FILE]]
  [--output DIR] [--jobs N]` runs every scenario that `rscrypto-stack-worker --list` prints, each in a
  fresh process, on an 8 MiB painted stack. One call builds both configurations and drives the
  connections; a second call repeats the connections. Scenarios cover every credential, group, and
  suite, mutual and server-only authentication, intermediate chains, resumption, HelloRetryRequest,
  compact ML-DSA keys, TLS 1.2, and each recoverable failure: bad signatures, untrusted or expired
  certificates, corrupt records, invalid key shares, failing entropy, foreign tickets, and no common
  group or suite. A failure scenario that completes, or a success scenario that fails, fails the run.
  `--all-configurations` measures native and portable builds, each in release and in debug.
- `--check` compares a release worker measurement with [`.config/stack-worker-budgets.json`](../.config/stack-worker-budgets.json).
  A worker configuration fails when any scenario fails or the deepest scenario exceeds its budget: the
  measured high-water plus 12.5%, rounded up to 1 KiB. A debug worker has no budget. It fails when any
  scenario fails or the deepest scenario exceeds the debug cap, `DEBUG_STACK_CAP` in `painted.py`: 256 KiB,
  a small part of the 2 MiB that a Tokio worker or a std thread has. `painted.py record REPORT...` writes
  the budgets file from saved release worker reports. `painted.py judge --allowances FILE` writes the edge allowances of the judged reports
  for `frames.py`.
- `painted.py judge REPORT... --expect TARGET...` checks saved reports of several targets in the same way.
  It also fails when an expected target has no worker report for one of its four configurations, or no edge
  report on Linux GNU.
- CI measures without `--check`: both measurements on the x86-64 and AArch64 Linux rows, and the worker on
  the Windows row. RISC-V, POWER, and IBM Z build the binaries in the cross-build job, seal them in the test
  bundle, and measure them before the native suites. Each leg uploads its reports as `stack-paint-PLATFORM`.
- The CI `stack` job judges all reports with `painted.py judge` after every leg, also after a failed
  leg, and takes the edge allowances of that run from them. An absent report fails the job. Only the documented RISC-V skips leave the RISC-V reports unjudged:
  a fork pull request, or no runner within 30 minutes in a run without `require_riscv`. The job then names
  the unjudged reports in a notice and in the step summary.
- macOS is measured locally with `just stack-worker --all-configurations --check`.
- `just stack-debug-frames [--target TARGET] [--portable | --all-configurations]` builds the library with every
  feature in Cargo's `dev` profile, for each Linux target of `frames.py` unless `--target` names one. It reads
  the `.stack_sizes` records of the library's own object code with the toolchain's `llvm-readobj`, so no link
  drops a function. It fails when one function needs a frame above `DEBUG_FRAME_CAP` in `painted.py`, 64 KiB.
  `DEBUG_FRAME_BUFFERS` names the one exception: the BLAKE3 reader holds a 64 KiB stack window and a 64-byte
  probe, so its bound is that buffer plus 4 KiB. On IBM Z, a local aligned above 8 bytes is allocated after the
  static frame, and the records do not count it. The CI `debug frames` job runs it with `--all-configurations`.

These are measurements of the reached paths on the measured host, not static proofs of glibc, rustls,
or every input. They do not cover signal handlers or caller frames outside the measured call.

### Residue measurement

`stack/residue.py` measures the moved-copy residue of secret owners.

1. It builds `tools/residue-harness` for RV32 (`riscv32imac-unknown-none-elf`)
   and Cortex-M3 (`thumbv6m-none-eabi`), with native and `portable-only` backends.
1. It boots each build in QEMU on the `virt` and `mps2-an385` boards.
1. Each scenario runs once, on a painted stack and painted allocator arenas.
1. When the scenario returns, the harness copies the dead stack and both arenas to a snapshot,
   with loops that make no calls.
   Only then does it derive the scenario's secret byte strings again.
   HKDF scenarios derive the HMAC prefix states with the independent `sha2` crate.
1. The host searches the aligned 4-byte words of each region for each 4-byte word of each secret, in both
   byte orders. So it also finds one spilled register, and the big-endian words of SHA-256 and SHA-512.

Pass and fail rules:

- A scenario marked `none` fails on any secret byte found.
- Two controls must find a planted secret in full:
  one in a returned frame, and one in a freed allocation.
- A third control clears its copy before it returns, and must find nothing.
- A panic, a missing scenario, or a truncated log also fails.

`--output DIR` keeps the raw UART logs and `report.json`.
QEMU runs show what the compiled code leaves in memory under emulation.
They are not device timing evidence or device stack evidence.
`stack/residue_test.py` (part of `just test-scripts`) checks the parsing and the judgement on synthetic logs.

`just stack-residue --native-secrets` surveys the dead stack and the freed heap blocks after each call of `rscrypto`
and `rscrypto-rustls` that takes or returns a secret. It runs on macOS and Linux, on AArch64 and x86-64, and on x86-64
Windows, with both backends and with both profiles of the [frame review](#frame-review). It repeats the native run
without some CPU capabilities, so that it also covers the kernels for older CPUs. Some kernels run only on AMD Zen 5.
The four builds and their runs go at the same time.

- Each row runs its calls on a private painted 1 MiB stack between inaccessible guard ranges,
  two times with each of two input sets.
- A 4-byte word is a find when each set leaves the same word both times, and the two sets leave different words.
  So the survey needs no list of secrets, and it also finds intermediate values.
- Bytes that a call makes public and heap addresses do not count. A find fails the run.
- `rscrypto-secrets-residue-native NAME` runs only the rows whose names contain `NAME`. An empty selection fails.
  Use `"rustls tickets"` for ticket construction, use, rotation, expiry and drop.

It does not cover registers, or a value that stays in an allocated block.

`just stack-residue --native-slhdsa --output DIR` checks SLH-DSA-SHA2-128s on macOS
AArch64 and Linux AArch64/x86-64, with both dispatch configurations. It uses the
same private painted stack for each production call: key generation, raw import,
rejected import, deterministic, hedged, and pre-hash signing, and the failed key
generation and hedged signing callbacks. It also runs `generate_keypair_in`,
`try_from_slice_in`, `from_pkcs8_der_in`, and a rejected `from_pkcs8_der_in` into
a painted caller arena, and searches that arena for SK.seed and SK.prf after the
box drops. After each call, an independent FIPS 205
oracle over RustCrypto `sha2` derives the call's secrets: SK.seed, SK.prf,
`addrnd`, each WOTS+ chain value below its revealed or public end, and each
unrevealed FORS leaf secret. The oracle must find every revealed value of the
signature on its chain or leaf, so a wrong derivation stops the run. The search
covers the touched stack in byte order and in SHA-256 word order, as whole
16-byte values and as 8-byte halves. Any find fails the scenario.
A counting allocator also fails any call that allocates from the global
allocator. Planted, planted-word, cleared, and freed-arena controls check the search. `--cases N` sets the keys and messages per
scenario (default two). Snapshots, binaries, and `report.json` stay in
the output directory. It records no timing measurements, and it does not cover
registers or the other parameter sets.

## Benchmarks

| Script                | Caller |
| --------------------- | ------ |
| `bench/runner.py`     | `just bench`, `just profile`, `just bench-export`, code inspection recipes |
| `bench/execution.py`  | Shared Cargo build, discovery, and provenance for measurement and profiling |
| `bench/measure.py`    | Runner: measurement and completion verification |
| `bench/file_cache.py` | Optional BLAKE3 file harness: file-scoped Linux cache conditioning and residency evidence |
| `bench/profile_runner.py` | Captures one case with Samply locally or with `perf` on a native host. |
| `bench/profile_ci.py` | Validation and dispatch of manual CI profile requests |
| `bench/evidence.py`   | Shared build and runtime environment collector |
| `bench/settings.py`   | Measurement, profiling, and watchdog settings |
| `bench/transfer.py`   | Compile-only preparation and verified native consumption for RISC-V, POWER, and IBM Z |
| `bench/bounded.py`    | `just bench`, `just bench-structural`, `just profile`: process-tree deadline |
| `bench/mldsa_tail.py` | `just bench-mldsa-tail`: ML-DSA signing-tail baseline |
| `bench/portable_aes.py` | `just bench-portable-aes`: portable AES timing and Wasm stack use |
| `bench/compare.py`    | `just bench-compare`, Bench `Score comparisons` job: catalog comparison scorecard |

- `bench/benchmark_catalog.py` owns the selector name space (targets, algorithms, groups, and `all`),
  curated profile-preset selection, and the validation of comparison declarations.
  A target's optional `architectures` limits where it runs: the runner skips it on other hosts and
  transfer targets, and each Bench platform job skips it as well.
  Optional `rustflags` build that target as its own configuration;
  the runner appends them to the inherited flags as `CARGO_ENCODED_RUSTFLAGS`.
  Profiling, code inspection, and cross builds reject targets with `rustflags`.
- `bench/compare.py` pairs each declared comparison's canonical `rscrypto` row with the fastest external
  row of the same task, on each platform, from retained runs.
  A comparison's optional `architectures` and required `availability` explanation record where an external
  implementation exists. Elsewhere, the measured rscrypto row remains in coverage and the report explains why
  it has no comparison. Unexpected external rows on an excluded architecture fail validation.
  It fails on an incomplete comparison point, on a missing competitor build for the platform,
  and on a measured group that has external rows but no declaration.
  `--cases` checks the declarations against `just bench --list` output without measuring.
  It rejects a listing without case lines and reports how many comparisons the listed binaries cover.
  The Bench workflow's `Score comparisons` job runs it on the run's extracted measurement archives.
- Bench's `rescore=RUN_ID/ATTEMPT` mode runs only a report job and ignores measurement inputs.
  `bench/ci.py rescore-source` verifies a completed main-branch Bench attempt and every native job's success.
  `bench/ci.py rescore` requires its exact archive set, revalidates measurements, and records the source run,
  attempt, measured revision, and report revision. It never permits partial comparisons or claims new measurements.
- `bench/ci.py evidence` packs one measurement job's `target/bench/` into the single raw archive that the job uploads,
  without the transferred binaries that the preparation artifact keeps.
- `.config/criterion.json` owns the shared Criterion defaults, the ordinary run budget,
  and the ceiling for catalog comparison exceptions.
- `benches/common/criterion.rs` applies them to every Criterion harness.
  `bench/settings.py` resolves overrides for one invocation.
- Catalog algorithms on split targets may declare `max_run_seconds` within that ceiling.
  `bench/runner.py` grants it only to one complete operation without a filter; quick runs
  keep the ordinary budget. `bench/bounded.py` gives cross-build preparation the build budget.
- `bench/bounded.py` stops the whole benchmark or profile process tree within the budget.
  Native campaigns measure one target at a time,
  splitting unfiltered targets marked `split: algorithms` into their complete catalog operations.
  Each measurement gets its own budget and result directory; the first failure stops the campaign.
  Before measuring a target, it builds and discovers that target within the `max_comparison_seconds` ceiling.
  Preparation and measurement select the same features and compiler flags,
  so moving between targets does not trigger rebuilds inside the measurement budget.
  `--list` only runs those per-target preparation invocations.
  On macOS, cleanup accepts `EPERM` only after checking that the process group has no live members.
- `bench/runner.py` resolves filters to unique cases and records the budget in `requests.json`.
- `bench/measure.py` runs one process for each configuration,
  passes the cases and budget to the compiled harness through `RSCRYPTO_BENCH_CASES`,
  and verifies the statistical artifacts before the runner marks a run complete.
- Export is a separate runner command.
- `just bench --list` uses the same resolver to list the actual cases with their catalog work classes,
  without starting a measurement run.

`just test-scripts` runs the benchmark catalog, runner, and profiling regression tests in `bench/`.
Run one alone, for example, with `scripts/lib/python.sh scripts/bench/benchmark_catalog_test.py`.
It tests the Python runner, Just argument forwarding, and export in temporary directories,
with substitute Cargo, benchmark, and profiler executors.
It does not run cryptographic benchmarks.

`just bench-mldsa-tail` measures production signing latency for fixed keys and messages.
It measures compact and prepared keys with deterministic and hedged signatures.
It writes raw rows, summaries, and build provenance to `benchmark_results/mldsa-tail-<time>/`.

`just bench-portable-aes [--target host|wasm32-wasip1] [--portable]` times the AES of hosts without AES
instructions. It builds `tools/portable-aes` with the shipping release profile. The default target,
`wasm32-wasip1`, runs under the `wasmtime` on the `PATH`, and the report records its version.
`--target host --portable` measures the native portable dispatch, as on x86-64 without AES-NI.
For AES-128 and AES-256, each of 31 samples times a fixed number of production calls:
header-protection key setup (one key expansion), one header-protection mask (one block), and
AES-GCM sealing of 16 KiB in place. The report gives the minimum and median nanoseconds per call.
On wasm32 it also gives the deepest shadow-stack use of one call; 256 bytes is the floor of a call
that stays in Wasm locals. It writes the rows and build provenance to
`benchmark_results/portable-aes-<time>/`.

Local and development-machine benchmarks share unique run directories under `benchmark_results/criterion/<run-id>/`, with logs, the plan,
provenance, raw data, and completion status.
Explicit exports and checksums are in `benchmark_results/.transfers/`.
See [benchmarking](../docs/benchmarking.md) for explicit baseline comparisons and remote collection.

Cargo Rail planning supplies the affected scope for `just test`.
Check, Miri, and fuzz commands run independently of that plan.

## Shared libraries

| Script                                 | Sourced or called by |
| -------------------------------------- | -------------------- |
| `lib/rail-plan.sh`                     | `test/test.sh`       |
| `lib/fuzz.sh`                          | Fuzz scripts         |
| `lib/python.sh`                        | Python-based check, test, CT, and benchmark scripts, through uv |
| `lib/dispatched_run.py`                | The CI and CT `riscv64-linux` jobs |
| `lib/toolchain.py`, `lib/toolchain.sh` | Shared toolchain selection for installers, builds, checks, tests, and benchmarks |
| `tooling/transfer.py`                  | Cross-build and verify the pinned native runner tools |
| `tooling/uv.sh`                        | Install the catalog-pinned uv and Python on Linux and the Apple Silicon Mac, including jobs that run no installer |
| `tooling/zig.sh`                       | Select the Zig that `ct/zig-cc.sh` runs: the catalog pin on the Apple Silicon Mac, otherwise the one on PATH |
| `tooling/fingerprint.py`               | Digest the inputs of one platform's installation, so a converged host or image can trust it |
| `lib/evidence_bundle.py`               | Source binding, sealing, and transfer integrity for cross-compiled tests, tools, and CT |
| `lib/cross_build.py`                   | Explicit target identities and the cross-compiler environment for test, tool, and CT preparation |

The recipes use `lib/python.sh` to select the uv project in this checkout.
Executable Python scripts use `#!/usr/bin/env -S uv run python`.
uv selects the interpreter in [`.python-version`](../.python-version).
[`uv.lock`](../uv.lock) pins the packages in [`pyproject.toml`](../pyproject.toml).
The wrapper rejects a stale lock file.
It also sets `UV_PROJECT`, so each worktree runs its own lock file.
Checks and benchmarks use only the standard library.
The catalog and workflow tests use the `tooling` group.
`just test-scripts` selects its interpreter once and runs each test file in a separate process.
To check the scripts with installed Ruff and ty, run these commands in the repository root.

```sh
uv run --locked --group tooling ruff format --check
uv run --locked --group tooling ruff check
uv run --locked --group tooling ty check
```

To apply formatting, omit `--check` from the first command.
The installers install the catalog's pinned uv.
On the Apple Silicon Mac, `lib/python.sh` runs the catalog's `aarch64-macos` uv, which `tooling/uv.sh` installs under `~/.local/share/rscrypto-tooling/uv/` on first use;
a uv on PATH, such as Homebrew's, is neither used nor changed.

## Native tooling

### Runner profiles

[`.github/runs-on.yml`](../.github/runs-on.yml) defines the AWS runner profiles.
Change CPU, instance families, images, storage, and Spot policy there.
Workflows refer to profile names, and do not override their shapes.

- CI, CT, and benchmark cross-builds have separate profiles.
  So do native CI, fuzzing, and CT measurement.
- Release and every AWS profile used by its called CI and CT workflows use On-Demand.
  This includes planning, cross-build preparation, package verification, compatibility,
  and publication.
  The workflow regression tests resolve the complete runner graph,
  including the generated CT matrix, and require explicit `spot: false` without job-label overrides.
- Fuzz and Miri also use On-Demand.
  CT and benchmark measurement use separate fixed On-Demand profiles.
- Only benchmark cross-build preparation uses price-capacity-optimized Spot.
- Cargo Rail cache setup and reporting are enabled only for native x86-64
  and Arm64 Linux compilation, and for the three x86-64 cross-build producers.
  Execution-only target jobs, and the CT, fuzz, benchmark, and profile workflows, stay cold.
- For this public repository, RunsOn reads the catalog from the default branch.
  A new profile must be on the default branch before workflow jobs can resolve its name.

### Toolchain

`rust-toolchain.toml` pins the one canonical nightly for every host, target, and tool lane, including formatting, Miri,
fuzzing, coverage, and CT evidence.
`lib/toolchain.py` reads that pin.
Build, check, test, and benchmark entry points use it, not an ambient `RUSTUP_TOOLCHAIN`.

The MSRV lane uses the released Rust toolchain that `rust-version` in `Cargo.toml` names.
The lane does not run on a nightly or a beta, so it fails until that release exists.

### Installers

Run `scripts/tooling/<platform>.sh` on the native Ubuntu version pinned in [the catalog](../.config/tooling.toml).
The platforms are `aarch64-linux`, `x86_64-linux`, `riscv64-linux`, `s390x-linux`, and `powerpc64le-linux`.
The installers use `sudo` when needed.
On Windows, use `aarch64-win.ps1` or `x86_64-win.ps1` in an elevated PowerShell session.
Local macOS tools are managed locally, except the uv and Zig that the catalog pins for `aarch64-macos`.
The scripts install those two on first use under `~/.local/share/rscrypto-tooling/` and keep them off PATH,
so a Homebrew uv or Zig stays as it is.
`scripts/tooling/aarch64-macos.sh` can install the pinned prerequisites for `just check-macos`.

All full profiles install the prerequisites for `just check`, `just test`, and Criterion `just bench`.
RISC-V, IBM Z, and POWER use native CMake and Clang from the Ubuntu archive.
They do not install cross targets, Miri, browsers, or profiling tools.

Only x86-64 and ARM64 Linux development setup installs `perf`, Valgrind, Gungraun, and samply.
That installer enables perf events, and it needs `perf` for the running kernel.
Use `just bench-structural` for Gungraun and `just profile` for samply.
Criterion benchmarks are available on every native platform.
Provisioning checks the tools, but you must still verify native test, benchmark,
and profiling execution on each machine.

### CI provisioning

CI calls the same installers with `--ci` on Linux or `-Ci` on Windows.

- The catalog's `ci` section selects the Cargo tools that `check.sh native`, `just test --all --release`, and `just test --all --release --portable` need.
  Both test commands include doctests.
- Only Linux x86-64 adds the `ci-policy` tools and runs `check/dependencies.sh`.
  Cargo Deny checks the full target graph in `deny.toml`, and Cargo Audit checks the lockfile.
- Only Linux x86-64 adds Intel SDE. After the native tests, `ci.yml` runs the SHA-512 tests again
  on the Arrow Lake CPU that SDE emulates, because no runner has the x86-64 SHA-512 instructions.
- Every host keeps native and portable Clippy, independent-workspace linting, documentation,
  and runtime tests.
  RISC-V, POWER, and IBM Z run their compilation checks on the cross-build host,
  and run the tests on native hardware.
- Linux CI omits OpenSSL development packages, pkgconf, and recommended APT packages.
  CMake, Clang/libclang, Perl, and the C/C++ build tools stay,
  because native test dependencies need them.
- This mode omits Cargo Rail, because `--all` bypasses affected-work planning.
  Use the full installer for ordinary `just test` and benchmark work.
- CI does not install optional profiling, mutation, or live-fuzzing tools,
  and it does not change shell startup files.
  These jobs validate CI provisioning, not the full optional development toolset.
- Cargo Binstall selects compatible binaries on x86-64, ARM64, and RISC-V,
  and falls back to source when no binary exists.
  IBM Z and POWER build Cargo tools from source.

After Linux installation, source `$HOME/.local/share/rscrypto-tooling/environment.sh` in each new CI step.
Windows CI runs installation and validation in one PowerShell step,
to keep the MSVC and SDK environment.
Windows x86-64 installs catalog-pinned NASM for native dependency assembly in both modes.
It also installs pinned Strawberry Perl and selects it only through `OPENSSL_SRC_PERL`:
the vendored OpenSSL that lints `tools/provider-bench` cannot configure under Git's MSYS Perl.

### Ubuntu packages and converged hosts

Linux CI uses the catalog's `linux-ci` Ubuntu release; development uses `linux`.
Both install Ubuntu packages from the guest's own archive, with retries.
A host that already holds every selected package skips APT,
and a baked image keeps the versions it installed.

Every installer can fingerprint its inputs on any host:
`scripts/tooling/<platform>.sh fingerprint [<operation>]`, or the `.ps1` front door on Windows.
An operation is `dev` or a flag without its dashes, such as `ci` or `ci-ct-full`;
the installers also accept it in that form (`-Operation` on Windows).
The fingerprint covers the files that the platform's installer reads for that operation,
the operation, the required OS release, and the platform.

- A complete run writes it to `fingerprint.<operation>` in the tooling prefix.
- While it matches, a later run republishes the environment, checks the pinned tool versions, and stops.
  A failed check converges instead.
- Otherwise each step checks before it acts:
  rustup and Cargo tools by their reported versions,
  and on Windows Visual Studio by vswhere and Git and jq by their versions.
- Cross-build and cross-run installations depend on a target or a transferred archive,
  so they always converge.
- Inside a container, development setup leaves perf and its kernel setting to the host.

[`.config/images.toml`](../.config/images.toml) lists the dev-machines images baked from these installers,
with the operations each RunsOn image runs.

### Workflows

**`ci.yml`** also runs `--ci-package` provisioning and `scripts/check/package.py` on an independent runner.
It runs the examples, then packages `rscrypto` and `rscrypto-rustls` in one `cargo package`
call, so Cargo verifies the provider archive against the packaged `rscrypto`. It runs external `std`, `core`,
and `alloc` consumers against the unpacked `rscrypto` on the canonical and MSRV toolchains.
`core` and `alloc` also compile on the existing Thumb sentinel.
Each file of the provider archive must equal its `rscrypto-rustls/` source, apart from the files that Cargo
writes, and the provider's library tests build and run from the unpacked archive on the canonical toolchain.
Packaging keeps only a dependency's version. The provider pins only registry versions, so the run verifies
the archive against the crates.io releases. If the provider pins a crate by Git revision, the lane patches that
crate back to the pinned revision with `--config patch.crates-io`, derived from `rscrypto-rustls/Cargo.toml`.
No package is published.

**`fuzz.yml`** uses `--ci-fuzz` for ASan corpus replay and bounded live fuzzing.

- It runs through a manual dispatch of Fuzz, and every day at 06:17 UTC on `main` with the daily rotation
  on both architectures. Pushes, pull requests, and Release do not start it.
- Manual runs select x86-64, ARM64, or both, exact target names, and a duration for each target.
  Blank target names select every target.
  Every run builds all fuzz targets and replays committed and restored inputs under ASan
  before live fuzzing.
- Smoke campaigns default to 120 seconds per selected target.
  All campaigns have a planned live-fuzzing budget of 30 minutes
  per architecture, with eight concurrent package/target pairs.
- Scheduled runs, and manual runs with `campaign=daily`, rotate eight target names according to the UTC date.
  They divide the same 30-minute budget across the selected package/target batches,
  then minimize those corpora and retain source and branch coverage for each one.
  Repeated runs across dates cover the rotation; reports from earlier cohorts retain their original
  source and corpus identities and do not qualify a newer build.
  The daily budget determines its per-target duration.
- Successful `main` runs save a separate corpus checkpoint for each architecture.
  Runs on other branches can restore checkpoints but cannot save them.
  Checkpoints contain inputs only, never build outputs. GitHub caches can be evicted;
  every run also uploads corpora, logs, and crash reproducers as 30-day artifacts.
  Concurrent runs restore independent snapshots; the latest cache is a starting point,
  while each run's artifact preserves its discoveries.
- Fuzz jobs have a 90-minute limit, including installation, builds, corpus replay,
  live fuzzing, and daily coverage when selected. Miri jobs have a 60-minute limit.
- `--ci-miri` installs the pinned interpreter for an independent focused Miri row,
  including the RSA unsafe-boundary tests.
- No row cancels another: each architecture and Miri is its own signal.
- `qualify.yml` calls the workflow with both architectures, every target, and the default smoke campaign of 120 seconds per target.
  Publication requires all three jobs to pass.

**`ct.yml`** runs full CT evidence, only through manual dispatch or a reusable workflow call.
It does not run on pull requests or pushes.
A manual `diagnostic_case` input replaces the full campaign with scoped evidence;
see [Diagnostic CT runs](#diagnostic-ct-runs).

- Manual runs select one, several, or all six native platforms.
  The default is all.
- `qualify.yml` requires all platforms on the release candidate, including native RISC-V.
- Linux uses `--ci-ct-full`, and Windows uses `-CiCt`.
- On a native GNU Linux x86-64 or ARM64 development host,
  `scripts/tooling/x86_64-linux.sh --ct-proof` or `scripts/tooling/aarch64-linux.sh --ct-proof` adds the same pinned proof tools to the native tool catalog.
  The `--ci-*` modes retain their separate operating-system checks.
- On GNU Linux x86-64 and ARM64, the Linux installer also installs the pinned BINSEC, Bitwuzla,
  and the decoder.
  Proof dependencies use a fixed opam repository revision from `.config/tooling.toml`.
- Targets without proof support keep their explicit `ct.toml` policies.
  No solver is installed there.
- CT architectures run at the same time, on fixed AWS instances or donated native runners.
  Each host completes builds and proofs before the serial timing cases.
- `just ct-full` uses the cases and budgets that the manifest requires, without filtering.
- RSA timing lives in this one harness, including entropy-backed signing.
  Its consolidated operation cases keep 2,000 observations per class and a threshold of 8.
- Proof failures stop timing.
  A failed required timing case stops the later cases.
- Local `just ct-dudect --smoke` is a diagnostic shortcut outside this workflow.
- Full CT evidence does not establish the complete secret-lifecycle claim by itself.

The CT workflow keeps preparation and measurement evidence for seven days and runs without caches.
Fuzzing caches only its corpora and retains evidence for 30 days.
The CT, benchmark, and profile selection jobs validate requests
and emit only the requested runner rows.
They do not install Rust, build code, or call Cargo Rail.

**`bench.yml`** runs only on manual request.

- Its form takes catalog names in `benchmarks`, an optional case `filter`,
  one checkbox per native CI platform, a quick checkbox, and optional sampling overrides.
  The planner reads the form as one `DISPATCH_INPUTS` JSON value and gives later jobs a one-line copy,
  because `Enter-VsDevShell` keeps only the first line of a multi-line variable.
- `bench/ci.py plan` groups the selection by the catalog's primitive `family` and starts one job per platform and family.
  Each job runs one bounded `just bench` per selected target, one after another.
  A target marked `"split": "algorithms"`, such as `slhdsa`, runs one per catalog algorithm,
  and the runner fails discovery unless each of its cases belongs to exactly one algorithm.
  The planner rejects targets with an `external` prerequisite before any runner starts.
- SLH-DSA selectors separate operations
  while keeping every implementation of each comparison together.
  Its existing parameter-set names expand to those selectors,
  and the default `auth` schedule runs SLH-DSA after the other targets.
  The 12 small-signature signing comparisons have a 30-minute catalog budget;
  all other invocations retain the ordinary ten-minute limit.
  The CI planner sums the selected measurement budgets.
  A preparation job allows 30 minutes for its first invocation and 10 for each further one.
  A failed invocation still ends its job.
- RSA key generation runs one key size per invocation.
  `rsa-4096-keygen` also has the 30-minute catalog budget.
- Job labels use platform names, never target triples:
  `Prepare PLATFORM / FAMILY` and `Measure RUNNER / FAMILY`.
- RunsOn starts a host for every queued job and ignores `max-parallel`, so the job count bounds the AWS hosts.
  Each RunsOn job has its own runner label, so no job takes a host started for another.
  `test/cross_workflow_test.py` caps the largest plan at 240 Spot vCPUs for preparation and 200 On-Demand
  vCPUs for measurement. Before a full run, check the applied Standard EC2 quotas in Ohio and allow for
  other jobs on both RunsOn stacks.
- The existing benchmark runner owns measurement and evidence.
- Quick mode keeps every selected row and its output check, records Criterion's quick sampling in the sealed
  settings, and reports coverage without performance rankings. It rejects sample-count and warmup overrides
  and cannot compare performance baselines. Quick mode keeps the ten-minute invocation budget.
- `--ci-bench` (Linux) and `-CiBench` (Windows) install the native benchmark build prerequisites and Just, without test,
  profiling, or cross-target tools.

See [Benchmarking](../docs/benchmarking.md#bench-workflow).

**`profile.yml`** runs only on manual request.
It accepts one native Linux architecture and one curated primitive.

- `.config/benchmark-matrix.json` maps each primitive to one benchmark target and one exact production case.
- The workflow records that case for five seconds.
- Preparation and native capture each have their own 20-minute cap.
- A newer request for the same architecture cancels the older request.
- It reuses the benchmark cross-build and sealed transfer path.
  The native runner verifies and discovers the transferred executable, then runs `perf record` and `perf report --stdio --no-inline`.
- The job summary shows the report.
  The artifact keeps the raw capture.
  The native runner never rebuilds production code.
- Native setup prefers the runner's `perf`, then a matching Ubuntu package.
  The pinned RISC-V kernel has no matching Ubuntu tools package,
  so setup builds `perf` from the matching pinned upstream stable source.
  Other donated runners fall back to the pinned Ubuntu generic userspace tool.
- Live probes decide whether the result is usable.
  When runner policy denies the unprivileged capture, native setup enables perf events.
- Setup, missing-package, denied-permission, and collector failures are kept as evidence.
  Preparation and native result artifacts are kept, also when collection fails.

### CI compatibility

The compatibility matrix row starts with every native row. No row cancels another.

- `x86_64-linux.sh --ci-compat` installs only the catalog-selected compatibility tools,
  Rust versions, and cross-target libraries. Nextest runs the `provider.py runtime` matrix.
  The row then adds Clippy and every catalog target, and runs `check.sh targets`.
- `compat.py` uses bounded workers with separate build directories and a shared CPU budget.
  A failed command stops the running siblings and stops queued work from starting.
  Logs stay under `target/compat/`.

The compatibility checks cover:

- each Cargo feature alone, on the development compiler and on the declared minimum Rust version;
- broad native and portable feature sets;
- allocation-free and allocation-enabled Thumb sentinels;
- for POWER, IBM Z, RV64, and RV32, each feature alone and all features together on the MSRV,
  and each feature with `nightly` on the development compiler;
- MSRV `portable-only` builds on these targets, including core-only,
  allocation-enabled, and release code generation;
- a release library build for every supported bare-metal target.
  Bare-metal evidence is compile-only, not device execution.

Bare WASM and WASI both compile and run the existing runtime vector harness in Wasmtime,
with scalar and SIMD artifacts tested separately.

- The scalar module must load with SIMD disabled.
- Bare WASM calls an explicit export with no arguments.
  WASI uses its command entry point.
- These are Wasmtime results, not browser-engine results.
- The library also gets broad feature builds for both WASM targets.

The x86-64 and ARM64 Linux rows install the native musl build prerequisites and run `just test-musl`.
Each host builds and runs the native and portable suites and their doctests for its musl target.
Apple ARM64 checks and tests run locally through `just check-macos`; `just qualify-macos` queues them in the background.
Windows ARM64 execution is deferred.
No compatibility lane enables persistent caches.

## Private kernel evidence

Library tests exercise private kernels directly. Both native and portable cross-test archives include the differential tests.
The ChaCha20 tests record each backend they execute.

DudeCT runs individual cases in the optimized library test executable.
BINSEC uses a portable-only public harness for public operations. Private proof entries live in their owning modules' library tests.
The campaign records the exact binary, flags, features, and target for each result.

## Release orchestration

[Release qualification](../.github/workflows/qualify.yml) tests one commit.
[Release](../.github/workflows/release.yml) verifies that evidence and publishes the crates.
Only Release uses the GitHub `release` environment and crates.io Trusted Publishing.

1. Push the reviewed candidate to `main`. Use a clean checkout at that commit.
2. Run `just qualify-release` and `just qualify-macos` on the physical Mac.
   Push CI, Mac qualification, full CT, fuzzing, and Miri can run concurrently.
   Repeating `just qualify-release` shows the existing run for this commit.
3. Wait for the checks to pass. Use `just macos-status` to inspect the Mac result.
4. Run `just release` for the automatic bump or specify a bump with `just release minor`.
   The command checks readiness before dispatch. It needs GitHub access and no local crates.io token.

`scripts/release/release.py` checks the requested commit against the current tip of `main` locally and again in Release.
The latest `rscrypto/macos` status must match the Git tree and compiler.
The compiler digest excludes only the host line of `rustc -vV`.
The latest push CI must pass, including the actual RISC-V test run for that CI run.
The latest qualification must pass every required job and retain its evidence.
A pending check stops publication immediately.
Cargo Rail keeps its own check gate. It commits the versions, pushes the commit and tags together,
publishes the crates in dependency order, and creates the GitHub releases.

### Recovery and previews

- For an infrastructure failure, run `gh run rerun RUN_ID --failed` on the qualification run.
  A failed verdict can read the retained reports again. A lost measurement archive requires its own job to run again.
  A failed test still blocks the release. Qualify the new commit after a fix.
- If push CI skipped native RISC-V, rerun its `riscv64-linux` job.
- If evidence expired, rerun the complete qualification for that commit.
- After a publication interruption, fetch the release commit and tags with `git pull --ff-only --tags`.
  Run `just release` again with the same bump. It never starts qualification.
  For a tagged release, the verifier checks the Cargo Rail trailer, tags, versions, and changes against the single parent.
  Only release metadata can change. The parent supplies the qualification.
- For an optional local preview, run `just release-check` before tagging. Cargo Rail requires a crates.io credential for this check.
  Both local and workflow previews reject tagged releases because Cargo Rail 0.32.0 can resume publication during a dry run.

### Publisher setup

Restrict the GitHub `release` environment to `main`.
Register a Trusted Publisher for each crate, `rscrypto` and `rscrypto-rustls`, on crates.io.
Use repository `loadingalias/rscrypto`, workflow `release.yml`, and environment `release`.
Trusted Publishing requires an existing crate. The owner publishes the first version of a new crate with a personal token.
Then register its Trusted Publisher and add the crate to the release configuration.
For an authorized local recovery, one crates.io token can cover both crates.
If Cargo rejects a new dependency because of its age, scope `CARGO_RESOLVER_INCOMPATIBLE_PUBLISH_AGE=allow` to that recovery command.

### Mac qualification

`scripts/check/macos.sh` owns `just check-macos`, which replaces hosted macOS checks and tests with local Apple Silicon validation.
Run `just qualify-macos` before a push or a release when the maintainer asks for it. A release needs its
passing status. macOS is still a supported release target.
Timing qualification on physical Apple Silicon is a separate local requirement before submission.

`scripts/check/macos_async.py` queues a detached worktree of the checked-out commit and returns immediately.
It runs the unchanged `check-macos` suite, reuses exact and inert-only ancestor passes through
`qualified.py`, and records a pass only if the source and compiler still match after testing.
Jobs share the repository's common Git directory at `rscrypto-macos/`:

- Each commit/compiler/destination job retains `state.json`, the runner from that commit, and an append-only `log`.
  `just macos-status` reports results, interrupted jobs, and log paths.
- An inherited file lock prevents duplicate jobs. A separate build lock serializes qualification.
  Jobs create their source worktrees after acquiring that lock, so source timestamps cannot make
  Cargo reuse an older checkout's executable. Cargo shares compatible artifacts in `rscrypto-macos/target/`;
  native, portable, internal, debug, and release configurations remain distinct.
- The worktree is removed after qualification. The log retains the RSA assembly gate's output.
  The tree/compiler pass remains in `rscrypto-macos-qualified/` for reuse.
- For a GitHub destination, `gh api` writes the `rscrypto/macos` status for the pushed SHA.
  It briefly retries a commit that is not visible yet because the push is still transferring it.
  Local destinations retain local evidence only. No evidence lane moves to CI.
- `just qualify-macos` retries the clean current commit against `origin`.
  Failed status publication retains the local pass, so retrying publication does not repeat testing.
  Missing authentication, failed checks, interrupted jobs, and failed publication leave release blocked.

The status uses the maintainer's existing repository write authority, not a separate signing or attestation service.
The [GitHub status API](https://docs.github.com/en/rest/commits/statuses) owns permission and response semantics.
