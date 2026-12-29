#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# shellcheck source=../lib/libtest.sh
source "$SCRIPT_DIR/../lib/libtest.sh"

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

run_miri() {
  local label=$1 features=$2 target=$3
  shift 3
  local args=(--lib)
  if [[ "$target" != --lib ]]; then args=(--test "$target"); fi
  echo ""
  echo "━━━ $label ━━━"
  run_libtest "$#" cargo miri test --locked --features "$features" "${args[@]}" -- --exact "$@"
}

run_gather() {
  run_miri "AEAD gather output initialization and cleanup" "std,aes-gcm,chacha20poly1305" --lib \
    aead::gather::driver_tests::batches_that_a_kernel_leaves_are_sealed_by_the_finish \
    aead::gather::tests::miri_gather_initialization_and_length_failure \
    aead::gather::tests::miri_gather_unwind_initializes_and_clears_output
  run_miri "AEAD output and secret allocation cleanup" aead aead_foundations \
    gather_initialized_adapter_reinitializes_after_an_external_implementation \
    gather_append_rejects_an_external_implementation_that_does_not_initialize_its_output \
    unwind_cleanup::allocating_helpers_clear_output_when_an_external_implementation_unwinds \
    unwind_cleanup::secret_vec_clears_partial_fills_before_free
}

echo "Testing: rscrypto"
echo "Mode: $MIRI_SCOPE"
echo "Features: $MIRI_FEATURES"
echo "Out of scope: integration proptests in tests/ (run via just test)"
echo ""

case "$MIRI_SCOPE" in
  focused)
    run_miri "X25519 portable public keys and key agreement (RFC 7748)" x25519 x25519_vectors \
      rfc_7748_diffie_hellman_vector_matches
    run_miri "Portable dispatch, checksums, detection cache and ECDH" "$MIRI_FEATURES" --lib \
      miri_shadow_tests::miri_shadow_caps_boolean_algebra \
      miri_shadow_tests::miri_shadow_crc16_ccitt_invariants \
      miri_shadow_tests::miri_shadow_crc32c_invariants \
      miri_shadow_tests::miri_shadow_crc64_nvme_invariants \
      platform::detect::tests::test_miri_returns_portable \
      platform::detect::tests::cache_publishes_one_result_to_concurrent_first_callers \
      platform::detect::tests::cache_survives_a_panicking_probe \
      auth::p256_ecdh::tests::miri_uses_portable_p256_ecdh_path \
      auth::p384_ecdh::tests::miri_uses_portable_p384_ecdh_path
    run_miri "ML-KEM portable round trip and rejection" ml-kem --lib \
      auth::mlkem::operations::tests::miri_mlkem512_portable_round_trip_and_rejection
    run_miri "Argon2 MatrixView and portable kernel" argon2 argon2_miri \
      argon2id_minimal_p1_no_ub argon2id_minimal_p2_no_ub argon2id_minimal_verify_no_ub
    run_miri "scrypt caller work-memory byte view" scrypt --lib \
      auth::scrypt::tests::caller_memory_ignores_initial_contents_and_is_cleared \
      auth::scrypt::tests::caller_memory_failures_and_verification
    run_miri "BLAKE3 parent levels and initialized reader storage" blake3,std --lib \
      hashes::crypto::blake3::kernel_test::oneshot_digest_matches_official_crate \
      hashes::crypto::blake3::io::tests::miri_reader_storage_preserves_input_and_buffer_boundaries \
      hashes::crypto::blake3::io::tests::miri_file_hint_storage_preserves_initialized_bytes_and_error_input
    run_gather
    ;;
  aead-gather)
    run_gather
    ;;
  rsa)
    run_miri "RSA volatile reads, private scratch cleanup and Miller-Rabin" rsa --lib \
      auth::rsa::keys::tests::rsa_miri_proof_miller_rabin_covers_small_prime_and_composite_paths \
      auth::rsa::private::tests::rsa_miri_proof_zeroizes_private_storage_at_every_word_alignment \
      auth::rsa::exponentiation::tests::rsa_miri_proof_selects_every_window_across_private_limb_and_scratch_layouts
    ;;
  exhaustive)
    run_libtest all cargo miri test --locked --features "$MIRI_FEATURES" --lib --
    ;;
  *)
    echo "Invalid RSCRYPTO_MIRI_SCOPE: $MIRI_SCOPE"
    echo "Expected: focused, rsa, aead-gather, or exhaustive"
    exit 2
    ;;
esac

echo "All Miri tests passed"
