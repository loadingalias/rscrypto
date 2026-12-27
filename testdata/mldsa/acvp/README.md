# ML-DSA ACVP vectors

These six JSON files are unmodified NIST ACVP inputs
and expected outputs from [`usnistgov/ACVP-Server`](https://github.com/usnistgov/ACVP-Server/tree/975de31eb83d87039ec88934fdc47d8c312b892d/gen-val/json-files),
commit `975de31eb83d87039ec88934fdc47d8c312b892d`, retrieved 2026-09-21.
The source directories are `ML-DSA-keyGen-FIPS204`, `ML-DSA-sigGen-FIPS204`, and `ML-DSA-sigVer-FIPS204`.
Local filenames prefix the operation to the upstream `prompt.json` and `expectedResults.json` names.
No cases or payload bytes were changed.
`SHA256SUMS` records every retained payload.

The National Institute of Standards and Technology (NIST) supplies these vectors.
The upstream licensing notice is retained in `NIST-NOTICE.txt`;
trailing whitespace was removed on 2026-09-22 without changing its wording.
These files contain test data only; no upstream implementation source is included.

The production ML-DSA unit tests consume all 75 key-generation, 360 signing,
and 180 verification cases.
Signing covers pure and prehash external interfaces,
internal formatted-message and external-mu interfaces,
and both randomness modes for all three parameter sets.
The twelve prehash identifiers use independent hash oracles.
Official successful sigGen outputs also supply positive verification cases
for prehash combinations missing from the sigVer sample corpus.

The 2026-12-27 UTC check found all 36 parameter-set/prehash combinations
in sigGen, each with deterministic and hedged cases. The sigVer files alone cover
9 combinations with positive cases and 29 with negative cases.
[Upstream issue 469](https://github.com/usnistgov/ACVP-Server/issues/469) and its
[proposed fix 471](https://github.com/usnistgov/ACVP-Server/pull/471) were still open.
The existing sigGen-derived positives close that positive-coverage gap in these tests.

Independent sigVer negatives are absent for ML-DSA-44 with SHA2-224 or SHA3-256;
ML-DSA-65 with SHA3-224 or SHA3-256; and ML-DSA-87 with SHA3-224, SHAKE-128,
or SHAKE-256. The corpus also does not provide an exhaustive cross-product of
prehash identifiers and rejection reasons. The separate Wycheproof corpus and
public API regressions cover malformed signatures and contexts, but do not replace
those missing prehash-specific negative vectors. The
[qualification summary](https://github.com/loadingalias/rscrypto/blob/50c708b29905bb3221e7b22b9c7cce8fcc700818/benchmark_results/OVERVIEW.md#2026-10-16-ml-dsa-optimization-qualification)
names the local reconciliation record with its per-case coverage map and upstream snapshots.

The [December 2026 ACVP specification](https://pages.nist.gov/ACVP/draft-celi-acvp-ml-dsa.html) retains `FIPS204`.
It adds the `FIPS204-tr1` signing tests for seed and expanded key inputs. The pinned files cover the original revision.
The [December sigVer samples](https://github.com/usnistgov/ACVP-Server/tree/3adf0837732eab0f801b387692b2db2166687208/gen-val/json-files/ML-DSA-sigVer-FIPS204)
cover 28 negative combinations. They add six combinations and omit seven that the pinned files cover.
The two sets together still lack a negative ML-DSA-87 case with SHA3-224.
These counts compare the published inputs and expected results. The tests use only the pinned files above.

Vector success proves the covered contracts; timing, cleanup, resource bounds,
hostile-input coverage beyond these cases,
and independent ML-DSA differentials require separate evidence.

The [runtime subset](runtime/README.md) records field-level hexadecimal decoding for the WASM/WASI runner.
Its binary files have a separate hash manifest.
