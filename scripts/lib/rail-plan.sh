#!/usr/bin/env bash
# One fail-closed Cargo Rail v9 plan consumer for repository scripts.
# shellcheck disable=SC2034
# CARGO_ARGS and SCOPE_DESC are outputs for test.sh.

_rail_load_plan() {
  if [[ "${RAIL_PLAN_LOADED:-false}" == true ]]; then
    return 0
  fi
  if [[ "${RAIL_PLAN_LOAD_ATTEMPTED:-false}" == true ]]; then
    echo "Cargo Rail plan loading already failed" >&2
    return 2
  fi
  RAIL_PLAN_LOAD_ATTEMPTED=true

  local plan_args=(rail plan --quiet --json)
  if [[ -n "${RAIL_SINCE:-}" ]]; then
    plan_args+=(--since "$RAIL_SINCE")
  fi
  if [[ "${RAIL_ALL:-false}" == true ]]; then
    plan_args+=(--all)
  fi
  RAIL_PLAN_JSON_CACHE=$(cargo "${plan_args[@]}") || return 2

  if ! cargo rail plan --verify - <<<"$RAIL_PLAN_JSON_CACHE"; then
    return 2
  fi

  jq -e '
    .plan_contract_version == 9
    and (.identity | type == "string" and startswith("plan-v9:sha256:"))
    and (.required | type == "array")
    and (.work | type == "object")
  ' <<<"$RAIL_PLAN_JSON_CACHE" >/dev/null || {
    echo "Cargo Rail emitted an incompatible plan" >&2
    return 2
  }

  RAIL_PLAN_LOADED=true
}

# Return 1 for skipped work and 2 for a missing or invalid decision.
select_cargo_scope() {
  local work_id=$1 scope arg args_file
  CARGO_ARGS=()
  if [[ "${2:-false}" == true ]]; then
    CARGO_ARGS=(--workspace)
    SCOPE_DESC=workspace
    return 0
  fi

  # Load once in this shell so tests and doctests use the same verified plan.
  _rail_load_plan || return 2
  scope=$(jq -cer --arg work_id "$work_id" '
    .work[$work_id] as $decision
    | $decision.scope.selection as $selection
    | if $decision == null then error("unknown work ID")
      elif $decision.state == "skipped" then "empty"
      elif $decision.state == "required" and $decision.scope.kind == "cargo"
        and ($selection.cargo_args | type == "array") then
        if $selection.kind == "workspace" then "workspace"
        elif $selection.kind == "packages" and ($selection.cargo_args | length > 0)
          and all($selection.cargo_args[]; type == "string" and (index("\u0000") == null))
        then $selection.cargo_args
        else error("invalid Cargo selection") end
      else error("work item does not carry Cargo scope") end
  ' <<<"$RAIL_PLAN_JSON_CACHE") || return 2

  case "$scope" in
    empty) return 1 ;;
    workspace)
      CARGO_ARGS=(--workspace)
      SCOPE_DESC="workspace (Cargo Rail)"
      ;;
    *)
      # Bash 3 cannot use mapfile. Check jq before consuming the NUL-delimited arguments.
      args_file=$(mktemp "${TMPDIR:-/tmp}/rscrypto-cargo-args.XXXXXX") || return 2
      if ! jq -j '.[] | ., "\u0000"' <<<"$scope" >"$args_file"; then
        rm -f "$args_file"
        return 2
      fi
      while IFS= read -r -d '' arg; do CARGO_ARGS+=("$arg"); done <"$args_file"
      rm -f "$args_file"
      SCOPE_DESC="affected packages (Cargo Rail)"
      ;;
  esac
}
