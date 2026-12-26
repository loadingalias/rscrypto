#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=../lib/fuzz.sh
source "$(dirname "${BASH_SOURCE[0]}")/../lib/fuzz.sh"

# Configuration (can be overridden via environment)
DURATION_SECS=${RSCRYPTO_FUZZ_DURATION_SECS:-60}
TIMEOUT=${RSCRYPTO_FUZZ_TIMEOUT_SECS:-30}
RSS_LIMIT=${RSCRYPTO_FUZZ_RSS_LIMIT_MB:-2048}
MAX_LEN=${RSCRYPTO_FUZZ_MAX_LEN:-65536}
JOBS=${RSCRYPTO_FUZZ_JOBS:-1}

default_target_concurrency() {
  local processor_count=""

  if command -v getconf >/dev/null 2>&1; then
    processor_count=$(getconf _NPROCESSORS_ONLN 2>/dev/null || true)
  fi
  if [[ ! "$processor_count" =~ ^[1-9][0-9]*$ ]] && command -v sysctl >/dev/null 2>&1; then
    processor_count=$(sysctl -n hw.logicalcpu 2>/dev/null || true)
  fi
  if [[ ! "$processor_count" =~ ^[1-9][0-9]*$ ]]; then
    processor_count=${NUMBER_OF_PROCESSORS:-}
  fi

  if [[ "$processor_count" =~ ^[1-9][0-9]*$ ]] && ((processor_count >= 4)); then
    printf '2'
  else
    printf '1'
  fi
}

TARGET_CONCURRENCY=${RSCRYPTO_FUZZ_TARGET_CONCURRENCY:-$(default_target_concurrency)}

show_help() {
  echo "Fuzz testing for rscrypto"
  echo ""
  echo "Usage:"
  echo "  $0                        Run every target (${DURATION_SECS}s each)"
  echo "  $0 --targets A,B          Run the targets with these exact names"
  echo "  $0 <target> [seconds]     Run one target"
  echo "  $0 --build                Build every target"
  echo "  $0 --list                 List the targets"
  echo "  $0 --clean                Clean build artifacts; preserve corpora"
  echo ""
  echo "Environment variables:"
  echo "  RSCRYPTO_FUZZ_DURATION_SECS  Duration per target (default: 60)"
  echo "  RSCRYPTO_FUZZ_TIMEOUT_SECS   Timeout per test case (default: 30)"
  echo "  RSCRYPTO_FUZZ_RSS_LIMIT_MB   Memory limit in MB (default: 2048)"
  echo "  RSCRYPTO_FUZZ_MAX_LEN        Max input length (default: 65536)"
  echo "  RSCRYPTO_FUZZ_JOBS           LibFuzzer workers per target (default: 1)"
  echo "  RSCRYPTO_FUZZ_TARGET_CONCURRENCY  Independent targets to run concurrently (default: 1 below 4 CPUs, otherwise 2)"
  echo "  RSCRYPTO_FUZZ_TARGET_DIR     Shared cargo target dir (default: fuzz/target)"
}

check_requirements() {
  if ! cargo --version &>/dev/null; then
    echo "Error: Rust toolchain not found"
    exit 1
  fi
  if ! cargo fuzz --version &>/dev/null; then
    echo "Error: cargo-fuzz not found"
    echo "Install with: cargo install cargo-fuzz"
    exit 1
  fi
  if [ ! -d "$FUZZ_ROOT" ]; then
    echo "No fuzz/ directory found at repo root" >&2
    exit 1
  fi
}

list_targets() {
  local targets

  targets=$(fuzz_list_targets) || return 2
  echo "Available fuzz targets:"
  while IFS= read -r target; do
    [ -z "$target" ] && continue
    echo "  $target"
  done <<<"$targets"
}

build_targets() {
  echo "Building fuzz targets..."
  fuzz_cargo build --target "$(fuzz_host_target)"
  echo "Fuzz targets built successfully"
}

clean_artifacts() {
  echo "Cleaning fuzz artifacts..."

  fuzz_cargo clean 2>/dev/null || true
  rm -rf "$FUZZ_ROOT/artifacts" "$FUZZ_ROOT/coverage" "$FUZZ_SHARED_TARGET_DIR"

  echo "Fuzz artifacts cleaned"
}

# Map a fuzz target name to its dictionary file, if any.
#
# libFuzzer accepts `-dict=<file>` to seed mutation with high-value tokens.
# Targets opt in by name; absence of a mapping means no dictionary, which is
# the correct behaviour for purely numeric or property-only targets.
fuzz_dictionary_for_target() {
  local target="$1"
  local dict=""

  case "$target" in
    aead_aegis256|aead_aes128gcm|aead_aes128gcmsiv|aead_aes256gcm|aead_aes256gcmsiv|aead_aes_siv_cmac256|aead_ascon128|aead_chacha20poly1305|aead_xchacha20poly1305)
      dict="$REPO_ROOT/fuzz/dictionaries/aead_boundary.dict"
      ;;
    auth_composite_mldsa|auth_ecdsa_*|auth_ed25519*|auth_mldsa|auth_mlkem*|auth_rsa_*|auth_slhdsa|provider_certificates|provider_signatures)
      dict="$REPO_ROOT/fuzz/dictionaries/pkix.dict"
      ;;
    auth_phc)
      dict="$REPO_ROOT/fuzz/dictionaries/phc.dict"
      ;;
    hex_parse)
      dict="$REPO_ROOT/fuzz/dictionaries/hex_parse.dict"
      ;;
  esac

  if [ -n "$dict" ] && [ -f "$dict" ]; then
    printf '%s' "$dict"
  fi
}

run_target() {
  local target=$1 duration=$2 host=$3

  echo "  Running: ${target} (${duration}s)"

  mkdir -p "$FUZZ_ROOT/artifacts/$target"

  local fuzz_args=(
    "-max_total_time=$duration"
    "-timeout=$TIMEOUT"
    "-rss_limit_mb=$RSS_LIMIT"
    "-max_len=$MAX_LEN"
    "-artifact_prefix=$FUZZ_ROOT/artifacts/$target/"
  )

  local dict
  dict="$(fuzz_dictionary_for_target "$target")"
  if [ -n "$dict" ]; then
    fuzz_args+=( "-dict=$dict" )
  fi

  local fuzz_exit=0
  fuzz_cargo run "$target" \
      --jobs="$JOBS" \
      --target "$host" \
      -- "${fuzz_args[@]}" 2>&1 | { grep -v "^INFO:" || true; } || fuzz_exit=$?

  if [ "$fuzz_exit" -eq 0 ]; then
    echo "    Completed: ${target}"
    return 0
  fi

  echo "    Failed or found crash: ${target}"
  return 1
}

RUN_TARGETS=()

run_batch() {
  local duration=$1 host
  host=$(fuzz_host_target)
  local failed=0
  local crashed=""

  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  echo "Fuzz Testing"
  echo "Duration: ${duration}s per target"
  echo "Concurrent targets: $TARGET_CONCURRENCY"
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  echo ""

  local total=${#RUN_TARGETS[@]}
  if [ "$total" -eq 0 ]; then
    echo "No fuzz targets selected" >&2
    return 1
  fi

  if [[ -n "${RSCRYPTO_FUZZ_BUDGET_SECS:-}" ]]; then
    [[ "$RSCRYPTO_FUZZ_BUDGET_SECS" =~ ^[1-9][0-9]*$ && ${#RSCRYPTO_FUZZ_BUDGET_SECS} -le 6 && ${#duration} -le 5 ]] || {
      echo "Invalid fuzz campaign budget" >&2; return 2;
    }
    if (( ((total + TARGET_CONCURRENCY - 1) / TARGET_CONCURRENCY) * duration > RSCRYPTO_FUZZ_BUDGET_SECS )); then
      echo "Selected fuzz targets exceed the campaign runtime budget" >&2; return 2
    fi
  fi
  if [[ "${RSCRYPTO_FUZZ_VALIDATE_ONLY:-}" == 1 ]]; then return 0; fi
  local run_log_dir
  run_log_dir=${RSCRYPTO_FUZZ_LOG_DIR:-$(mktemp -d)}
  mkdir -p "$run_log_dir"
  local batch_start=0
  local batch_end
  local index
  while [ "$batch_start" -lt "$total" ]; do
    batch_end=$((batch_start + TARGET_CONCURRENCY))
    if [ "$batch_end" -gt "$total" ]; then
      batch_end=$total
    fi

    local pids=()
    local logs=()
    for ((index = batch_start; index < batch_end; index++)); do
      local log_path="$run_log_dir/$index.log"
      run_target "${RUN_TARGETS[$index]}" "$duration" "$host" >"$log_path" 2>&1 &
      pids+=("$!")
      logs+=("$log_path")
    done

    local batch_index
    local fuzz_status
    for batch_index in "${!pids[@]}"; do
      index=$((batch_start + batch_index))
      fuzz_status=0
      if wait "${pids[$batch_index]}"; then
        fuzz_status=0
      else
        fuzz_status=$?
      fi
      cat "${logs[$batch_index]}"
      if [[ -z "${RSCRYPTO_FUZZ_LOG_DIR:-}" ]]; then rm -f "${logs[$batch_index]}"; fi
      if [ "$fuzz_status" -ne 0 ]; then
        failed=$((failed + 1))
        crashed="${crashed}  ${RUN_TARGETS[$index]}\n"
      fi
    done

    if ((failed > 0)); then break; fi
    batch_start=$batch_end
  done
  if [[ -z "${RSCRYPTO_FUZZ_LOG_DIR:-}" ]]; then rm -rf "$run_log_dir"; fi

  echo ""
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  echo "Summary: $total targets, $failed failed"
  if [ $failed -gt 0 ]; then
    echo -e "Crashed:\n$crashed"
    return 1
  else
    echo "All fuzz targets passed"
  fi
}

run_targets() {
  local duration="$1"
  local filter="${2:-}"
  local target targets seen=, matched=,
  local -a requested=()
  if [[ -n "$filter" ]]; then
    [[ "$filter" != *, ]] || { echo "Invalid empty fuzz target" >&2; return 2; }
    IFS=',' read -r -a requested <<<"$filter"
    for target in "${requested[@]}"; do
      [[ "$target" =~ ^[a-z0-9_]+$ && "$seen" != *",$target,"* ]] || {
        echo "Invalid or duplicate fuzz target: ${target:-<empty>}" >&2
        return 2
      }
      seen+="$target,"
    done
  fi

  RUN_TARGETS=()
  targets=$(fuzz_list_targets) || return 2
  while IFS= read -r target; do
    [[ -n "$target" ]] || continue
    [[ -z "$filter" || "$seen" == *",$target,"* ]] || continue
    RUN_TARGETS+=("$target")
    matched+="$target,"
  done <<<"$targets"
  for target in "${requested[@]:+${requested[@]}}"; do
    [[ "$matched" == *",$target,"* ]] || {
      echo "Unknown fuzz target: $target" >&2
      return 1
    }
  done
  run_batch "$duration"
}

ACTION="run"
TARGET=""
TARGETS_CSV=""
TARGET_DURATION="$DURATION_SECS"
duration_selected=false

select_action() {
  [[ "$ACTION" == run || "$ACTION" == "$1" ]] || {
    echo "Conflicting fuzz actions: $ACTION and $1" >&2
    exit 2
  }
  ACTION=$1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) show_help; exit 0 ;;
    --list|--build|--clean) select_action "${1#--}" ;;
    --targets)
      select_action selected
      shift
      [[ $# -gt 0 && -n "$1" && "$1" != -* && -z "$TARGETS_CSV" ]] || {
        echo "--targets requires one comma-separated target set" >&2
        exit 2
      }
      TARGETS_CSV=$1
      ;;
    -*) echo "Unknown fuzz option: $1" >&2; exit 2 ;;
    *)
      if [[ -z "$TARGET" ]]; then
        TARGET=$1
      elif [[ "$duration_selected" == false ]]; then
        TARGET_DURATION=$1
        duration_selected=true
      else
        echo "Unexpected fuzz argument: $1" >&2
        exit 2
      fi
      ;;
  esac
  shift
done

if [[ -n "$TARGET" && "$ACTION" != run ]]; then
  echo "Positional targets cannot be combined with --$ACTION" >&2
  exit 2
fi
[[ "$TARGET_DURATION" =~ ^[1-9][0-9]*$ ]] || {
  echo "Fuzz duration must be a positive integer" >&2
  exit 2
}

case "$TARGET_CONCURRENCY" in
  ''|*[!0-9]*|0)
    echo "RSCRYPTO_FUZZ_TARGET_CONCURRENCY must be a positive integer" >&2
    exit 2
    ;;
esac

check_requirements

case "$ACTION" in
  list) list_targets ;;
  build) build_targets ;;
  clean) clean_artifacts ;;
  selected) run_targets "$TARGET_DURATION" "$TARGETS_CSV" ;;
  run) run_targets "$TARGET_DURATION" "$TARGET" ;;
esac
