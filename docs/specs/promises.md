# User promises

Status: approved by the owner on 2026-11-29.

This document owns the promises that rscrypto makes to its users. Each design, task, and release keeps all of them.
Each promise is one measurable statement and names the check that measures it.
A promise changes only through this document. A release that misses a promise names each miss in its release notes.

## The promises

1. **One feature model.** Each primitive is one leaf feature. Each leaf compiles alone with
   `default-features = false`, and all leaves compile together on each target in the
   [catalog](../../.config/target-matrix.json). The default feature enables `std` and no primitive.
   A leaf that needs no allocation compiles without `alloc`.
   *Check:* the CI compatibility lane ([`compat.py`](../../scripts/check/compat.py)) builds each feature alone on
   the host and on the POWER, IBM Z, and RISC-V targets. It builds the complete set on each catalog target.

2. **Rust only.** No C or C++ code compiles into a shipped crate. The normal dependencies of `rscrypto` are only
   the optional `getrandom`, `rand_core`, `rayon`, and `serde`.
   *Check:* [`dependencies.sh`](../../scripts/check/dependencies.sh) and `provider.py no-c`.

3. **Stable Rust, except named nightly backends.** Stable Rust is the goal. Each build compiles on the stable
   toolchain that `rust-version` names, with one exception. On POWER, IBM Z, and RV64, the accelerated backends of
   the features that [the platform guide](../platforms.md#toolchain) lists need the pinned nightly. On stable
   Rust, these features build for these targets only with `portable-only`, which removes their acceleration.
   Thus these three targets need nightly Rust for the speed that rscrypto claims on them.
   *Check:* the MSRV lanes of `compat.py` build each feature on stable Rust, with `portable-only` where this
   promise needs it. The POWER, IBM Z, and RISC-V CI lanes test the accelerated backends on the pinned nightly.

4. **Correct against independent evidence.** Each primitive gives the published results: NIST and RFC vectors,
   and the Wycheproof and CCTV cases where they exist. It also agrees with at least one independent
   implementation where one exists.
   *Check:* the vector, oracle, and Wycheproof tests that the [coverage map](../test-vector-coverage.md) lists.

5. **One result on every backend.** Each SIMD and assembly backend gives the same bytes as the portable Rust for
   each input length, alignment, tail, state transition, and backend selection. Dispatch selects a backend only
   after its compile-time or runtime capability is established.
   *Check:* the differential tests, and the native and `--portable` test runs on each CI lane.

6. **Hostile input fails safely.** Hostile input returns a typed error. It causes no panic, no out-of-bounds
   access, and no resource use beyond the documented bounds. A failed verification or decryption gives no detail,
   and a rejected decryption clears the plaintext buffer.
   *Check:* the fuzz targets, the negative vectors, and Miri on the portable paths.

7. **Constant time where claimed.** An operation is constant time only on the targets where
   [`ct.toml`](../../ct.toml) claims it. Each claim needs a clean scan of the linked binary and passing native
   DudeCT cases on each required lane. A failed check removes the claim or changes the code. It never weakens
   the check.
   *Check:* the verdict of each lane in the Constant-Time workflow ([method](../constant-time.md)).

8. **Secrets have one owner.** Each secret type redacts its `Debug` output and clears its owned storage when it
   drops. Each copy and each export of a secret is explicit.
   [`secret-ownership.md`](../secret-ownership.md) lists each owner.
   *Check:* the redaction tests, the zeroization sentinel, and the stack and residue runs.

9. **The fastest, or a published loss.** On each family host, no operation that a family selects is more than 3%
   slower than the fastest external implementation in a qualified survey. Each release publishes its remaining
   losses, with their ratios.
   *Check:* the Bench scorecard and [`benchmark_results/OVERVIEW.md`](../../benchmark_results/OVERVIEW.md)
   ([method](../benchmarking.md)).

10. **No stable API before 1.0.** rscrypto promises no API stability until version 1.0 ships. Until then, each
    minor release (0.x) can break the public API. A patch release keeps the API of its minor release, as Cargo
    expects. Each change that a user can see has a release note.
    *Check:* the `cargo-semver-checks` release gate (`semver_check` in [`rail.toml`](../../.config/rail.toml)) and
    the `.changes` entries.

## Outside the promises

rscrypto supplies primitives. Protocol design, certificate path validation, key custody, and nonce policy belong
to the caller. The [threat model](../../THREAT_MODEL.md) states the security boundary and its limits.
