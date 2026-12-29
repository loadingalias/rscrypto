#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Miri covers unsafe operations and shadow invariants. Nextest and fuzzing cover ordinary inputs.
RUSTUP_TOOLCHAIN=$("$SCRIPT_DIR/../lib/toolchain.sh")
export RUSTUP_TOOLCHAIN
export CARGO_RAIL_CACHE=off
export CARGO_PROFILE_TEST_OPT_LEVEL=0

MIRI_FEATURES="${RSCRYPTO_MIRI_FEATURES:-full}"
MIRI_SCOPE="${RSCRYPTO_MIRI_SCOPE:-focused}"

usage="Usage: $0 [--focused|--rsa|--aead-gather|--all]"
case "${1:-}" in
  --all | exhaustive) MIRI_SCOPE=exhaustive; shift ;;
  --aead-gather | aead-gather | --rsa | rsa | --focused | focused) MIRI_SCOPE="${1#--}"; shift ;;
  "") ;;
  *)
    echo "$usage"
    echo "Set RSCRYPTO_MIRI_FEATURES to override the default feature set: $MIRI_FEATURES"
    exit 2
    ;;
esac
if [[ $# -ne 0 ]]; then
  echo "Unexpected extra arguments: $*"
  echo "$usage"
  exit 2
fi

# Count completed tests in the same invocation. A missing or ignored test must fail the gate.
run_miri() {
  local label=$1 features=$2 expected=$3
  shift 3

  echo ""
  echo "━━━ $label ━━━"
  cargo miri test --locked --features "$features" "$@" --format pretty --color never |
    awk -v expected="$expected" '
      { print; fflush() }
      /^test result: ok\. / { passed = $4; ignored = $8 }
      END {
        if (passed > 0 && (expected == "all" || (passed == expected && ignored == 0))) exit 0
        print "Expected " expected " Miri tests to pass; found " passed + 0 > "/dev/stderr"
        exit 1
      }'
}

run_gather() {
  run_miri "AEAD gather output initialization and cleanup" "std,aes-gcm,chacha20poly1305" 3 \
    --lib -- aead::gather::
  run_miri "Initialized gather adapter against a deinitializing external implementation" aead 1 \
    --test aead_foundations -- --exact gather_initialized_adapter_reinitializes_after_an_external_implementation
}

echo "Testing: rscrypto"
echo "Mode: $MIRI_SCOPE"
echo "Features: $MIRI_FEATURES"
echo "Out of scope: integration proptests in tests/ (run via just test)"
echo ""

case "$MIRI_SCOPE" in
  focused)
    run_miri "X25519 portable public keys and key agreement (RFC 7748)" x25519 1 \
      --test x25519_vectors -- --exact rfc_7748_diffie_hellman_vector_matches
    run_miri "Portable dispatch, checksums, detection cache and ECDH" "$MIRI_FEATURES" 9 --lib -- --exact \
      miri_shadow_tests::miri_shadow_caps_boolean_algebra \
      miri_shadow_tests::miri_shadow_crc16_ccitt_invariants \
      miri_shadow_tests::miri_shadow_crc32c_invariants \
      miri_shadow_tests::miri_shadow_crc64_nvme_invariants \
      platform::detect::tests::test_miri_returns_portable \
      platform::detect::tests::cache_publishes_one_result_to_concurrent_first_callers \
      platform::detect::tests::cache_survives_a_panicking_probe \
      auth::p256_ecdh::tests::miri_uses_portable_p256_ecdh_path \
      auth::p384_ecdh::tests::miri_uses_portable_p384_ecdh_path
    run_miri "ML-KEM portable round trip and rejection" ml-kem 1 \
      --lib -- --exact auth::mlkem::operations::tests::miri_mlkem512_portable_round_trip_and_rejection
    run_miri "Argon2 MatrixView and portable kernel" argon2 3 --test argon2_miri --
    run_miri "scrypt caller work-memory byte view" scrypt 2 --lib -- auth::scrypt::tests::caller_memory
    run_miri "BLAKE3 reader initialized-prefix storage" blake3,std 2 --lib -- hashes::crypto::blake3::io::tests::miri_
    run_gather
    ;;
  aead-gather)
    run_gather
    ;;
  rsa)
    run_miri "RSA volatile reads, private scratch cleanup and Miller-Rabin" rsa 3 --lib -- rsa_miri_proof_
    ;;
  exhaustive)
    run_miri "All library tests" "$MIRI_FEATURES" all --lib --
    ;;
  *)
    echo "Invalid RSCRYPTO_MIRI_SCOPE: $MIRI_SCOPE"
    echo "Expected: focused, rsa, aead-gather, or exhaustive"
    exit 2
    ;;
esac

echo "All Miri tests passed"
