#!/usr/bin/env bash
# Both CT builds use Cargo's target-specific settings and the Rust toolchain's LLVM tools.
target_env_name() {
  local upper="${1^^}"
  printf 'CARGO_TARGET_%s_%s\n' "${upper//-/_}" "$2"
}

llvm_tool() {
  local tool=$1
  if [[ ! -x "$tool" && -x "$tool.exe" ]]; then tool+=.exe; fi
  if [[ ! -x "$tool" ]]; then
    echo "missing LLVM tool: $tool" >&2
    return 1
  fi
  printf '%s\n' "$tool"
}
