#!/usr/bin/env -S uv run python
"""Validate rscrypto constant-time manifest and artifact structure."""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

# Embedded Windows Python omits the script directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

import evidence_bundle as bundle
from dudect_report import raw_csv_rows
from asm_heuristics import FINDINGS_EXIT, expanded_waivers, validate_public_inputs, validate_waivers
from provenance import ct_function_symbols, dudect_runner_sources, load_toml, sha256_file
from manifest import (
  binsec_kernel_targets, binsec_required_targets, is_diagnostic_dudect_case, primitive_supports_physical_timing,
  required_dudect_cases, dudect_confirmation_policy, dudect_min_median_ticks,
)


VALID_CLAIMS = {"ct-claimed", "ct-intended", "best-effort", "unsupported"}
VALID_HARNESS_STATUSES = {"covered", "partial", "missing", "not-applicable"}
VALID_BINSEC_TIERS = {"A", "B", "C"}
VALID_BINSEC_INPUT_KINDS = {"global", "const"}
VALID_BINSEC_POLICIES = {"required", "unsupported"}
VALID_PHYSICAL_TIMING_POLICIES = {"required", "unsupported"}
VALID_OPERATION_EVIDENCE_KINDS = {"primitive", "unit", "harness", "dudect", "binsec"}
CT_REQUIRED_PROFILE_NAMES = {"tier_a", "tier_b"}
PROVENANCE_REQUIRED_KEYS = {
  "schema_version",
  "kind",
  "crate",
  "crate_version",
  "manifest",
  "ct_manifest_sha256",
  "package_manifest_sha256",
  "harness_manifest",
  "harness_manifest_sha256",
  "harness_package",
  "harness_version",
  "harness_crate_type",
  "git_commit",
  "git_dirty",
  "git_status_entries",
  "git_status",
  "rustc",
  "rustc_verbose",
  "rustc_channel",
  "rustc_commit_hash",
  "rustc_commit_date",
  "rustc_host",
  "llvm_version",
  "tools",
  "backend",
  "target",
  "target_triple",
  "target_cfg",
  "target_cfg_features",
  "target_cpu",
  "target_features",
  "configured_rustflags",
  "environment_rustflags",
  "effective_rustflags",
  "rustflags_source",
  "linker",
  "linker_source",
  "linker_path",
  "linker_sha256",
  "linker_version",
  "linker_command",
  "linker_command_sha256",
  "link_args",
  "profile",
  "opt_level",
  "lto",
  "panic",
  "codegen_units",
  "overflow_checks",
  "debug",
  "strip",
  "features",
  "default_features",
  "dependency_lockfile",
  "dependency_lockfile_sha256",
  "workspace_lockfile",
  "workspace_lockfile_sha256",
  "component_lockfiles",
  "host_runner",
  "host_uname",
  "host_os",
  "build_target_dir",
  "artifact_dir",
  "artifacts",
  "reports",
}


def fail(errors: list[str], message: str) -> None:
  errors.append(message)


def warn(warnings: list[str], message: str) -> None:
  warnings.append(message)


def matrix_targets(matrix: dict) -> set[str]:
  return {str(target) for target in matrix.get("targets", []) if target}


def primitive_requires_evidence(ct: dict, primitive: dict, evidence: str) -> bool:
  if evidence == "binsec" and primitive.get("binsec") == "deferred":
    return False
  for profile_name in primitive.get("required", []):
    profile = ct.get("evidence", {}).get("profile", {}).get(profile_name, {})
    if evidence in profile.get("required", []) or evidence in profile.get("required_where_practical", []):
      return True
  return False


def ct_required_primitives(ct: dict) -> list[dict]:
  rows = []
  for primitive in ct.get("primitive", []):
    if primitive.get("claim") not in {"ct-intended", "ct-claimed"}:
      continue
    if not set(primitive.get("required", [])).intersection(CT_REQUIRED_PROFILE_NAMES):
      continue
    rows.append(primitive)
  return rows


def generated_symbols(artifact_dir: Path) -> set[str]:
  symbols: set[str] = set()
  for path in artifact_dir.glob("*.symbols.txt"):
    symbols.update(ct_function_symbols(path))
  return symbols


def symbol_counts(path: Path) -> dict[str, int]:
  counts: dict[str, int] = {}
  for symbol in ct_function_symbols(path):
    counts[symbol] = counts.get(symbol, 0) + 1
  return counts


def recorded_hashes(path: Path) -> dict[str, str]:
  recorded: dict[str, str] = {}
  for line in path.read_text().splitlines():
    parts = line.split()
    if len(parts) == 2:
      recorded[parts[1]] = parts[0]
  return recorded


def dudect_registered_benches(root: Path, errors: list[str]) -> set[str]:
  path = root / "src/ct_tests/dudect.rs"
  if not path.exists():
    fail(errors, f"DudeCT source missing: {path}")
    return set()
  text = path.read_text()
  start = text.find("timing_cases!(")
  if start < 0:
    fail(errors, "DudeCT source has no timing_cases! registry")
    return set()
  body = text[start:]
  return set(re.findall(r"\(\s*([A-Za-z0-9_]+),\s*Some\(", body))


def compiler_public_api_snapshot(
  root: Path,
  target: str,
  prefixes: tuple[str, ...],
  errors: list[str],
) -> tuple[int, str] | None:
  """Return the audited public security API count and digest from rustdoc JSON."""
  target_dir = root / "target" / "ct-api-inventory"
  command = [
    "cargo",
    "rustdoc",
    "--quiet",
    "--lib",
    "--all-features",
    "--target",
    target,
    "--target-dir",
    str(target_dir),
    "--",
    "-Z",
    "unstable-options",
    "--output-format",
    "json",
  ]
  rustdoc_env = os.environ.copy()
  # rustdoc JSON is unstable even when the selected release compiler supports it. Scope the escape hatch to
  # rscrypto so the inventory describes the exact compiler used by this CT evidence lane.
  rustdoc_env["RUSTC_BOOTSTRAP"] = "rscrypto"
  completed = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False, env=rustdoc_env)
  if completed.returncode != 0:
    detail = completed.stderr.strip().splitlines()
    suffix = f": {detail[-1]}" if detail else ""
    fail(errors, f"compiler public-API inventory failed{suffix}")
    return None

  rustdoc_path = target_dir / target / "doc" / "rscrypto.json"
  if not rustdoc_path.is_file():
    fail(errors, f"compiler public-API inventory missing {rustdoc_path}")
    return None
  try:
    rustdoc = json.loads(rustdoc_path.read_text())
  except json.JSONDecodeError as exc:
    fail(errors, f"invalid compiler public-API inventory JSON: {exc}")
    return None

  index = rustdoc.get("index", {})
  paths = rustdoc.get("paths", {})
  rows: set[str] = set()
  for item_id, summary in paths.items():
    if summary.get("crate_id") != 0:
      continue
    path = "::".join(summary.get("path", []))
    if not path.startswith(prefixes):
      continue
    item = index.get(item_id)
    if not isinstance(item, dict) or item.get("visibility") != "public":
      continue
    kind = summary.get("kind")
    if kind == "function":
      rows.add(path)
      continue

    inner = item.get("inner", {})
    if kind == "trait":
      for child_id in inner.get("trait", {}).get("items", []):
        child = index.get(str(child_id), {})
        if "function" in child.get("inner", {}):
          rows.add(f"{path}::{child.get('name')}")
      continue

    type_inner = inner.get(kind, {})
    if not isinstance(type_inner, dict):
      continue
    for impl_id in type_inner.get("impls", []):
      implementation = index.get(str(impl_id), {}).get("inner", {}).get("impl", {})
      trait = implementation.get("trait")
      trait_name = trait.get("path") if isinstance(trait, dict) else None
      for child_id in implementation.get("items", []):
        child = index.get(str(child_id), {})
        if "function" not in child.get("inner", {}):
          continue
        span = child.get("span") or {}
        if not str(span.get("filename", "")).replace("\\", "/").startswith("src/"):
          continue
        name = child.get("name")
        if trait_name:
          rows.add(f"<{path} as {trait_name}>::{name}")
        elif child.get("visibility") == "public":
          rows.add(f"{path}::{name}")

  encoded = ("\n".join(sorted(rows)) + "\n").encode()
  return len(rows), hashlib.sha256(encoded).hexdigest()


SOURCE_REFERENCE = re.compile(r"(?P<path>(?:src|tools)/[\w/.-]+\.rs)(?:\s+(?:[A-Z]\w*::)?(?P<function>[A-Za-z_]\w*))?")


def source_reference_errors(root: Path, source: object) -> list[str]:
  """Check a `source` that cites `path function` pairs; a function name, unlike a line, survives edits."""
  references = list(SOURCE_REFERENCE.finditer(str(source)))
  if not references:
    return ["source must cite a source file and a function in it"]
  errors = []
  for reference in references:
    path, function = reference.group("path"), reference.group("function")
    if not (root / path).is_file():
      errors.append(f"source cites missing file {path}")
    elif function is None or not re.search(rf"\bfn {re.escape(function)}\b", source_text(root / path)):
      errors.append(f"source cites {path} without a function that the file defines")
  return errors


@functools.cache
def source_text(path: Path) -> str:
  return path.read_text()


def validate_manifest(root: Path, selected_target: str, errors: list[str], warnings: list[str]) -> dict:
  ct_path = root / "ct.toml"
  matrix_path = root / ".config" / "target-matrix.json"
  if not ct_path.exists():
    fail(errors, "ct.toml is missing")
    return {}
  if not matrix_path.exists():
    fail(errors, ".config/target-matrix.json is missing")
    return {}

  ct = load_toml(ct_path)
  matrix = json.loads(matrix_path.read_text())

  target_rows = ct.get("target", [])
  target_by_name: dict[str, dict] = {}
  for target in target_rows:
    name = target.get("name", "")
    if name in target_by_name:
      fail(errors, f"duplicate target {name or '<unnamed>'}")
    else:
      target_by_name[name] = target

  expected_targets = matrix_targets(matrix)
  actual_targets = set(target_by_name)
  missing = sorted(expected_targets - actual_targets)
  extra = sorted(actual_targets - expected_targets)
  if missing:
    fail(errors, f"ct.toml missing target(s): {', '.join(missing)}")
  if extra:
    fail(errors, f"ct.toml has target(s) not in target matrix: {', '.join(extra)}")

  for target in target_rows:
    name = target.get("name", "<unnamed>")
    claim = target.get("claim")
    if claim not in VALID_CLAIMS:
      fail(errors, f"target {name} has invalid claim {claim!r}")
    if claim == "ct-claimed":
      fail(errors, f"target {name} is ct-claimed before release evidence gates exist")
    if target.get("backend") != "llvm":
      fail(errors, f"target {name} backend must be llvm during phase 1")
    for required in ("group", "linker", "physical_timing"):
      if not target.get(required):
        fail(errors, f"target {name} missing {required}")
    if target.get("physical_timing") not in VALID_PHYSICAL_TIMING_POLICIES:
      fail(errors, f"target {name} has invalid physical_timing policy {target.get('physical_timing')!r}")
    if target.get("physical_timing") == "unsupported" and not target.get("physical_timing_reason"):
      fail(errors, f"target {name} physical_timing unsupported requires physical_timing_reason")
    if target.get("binsec") not in VALID_BINSEC_POLICIES:
      fail(errors, f"target {name} has invalid binsec policy {target.get('binsec')!r}")
    if target.get("binsec") == "unsupported" and not target.get("binsec_reason"):
      fail(errors, f"target {name} binsec unsupported requires binsec_reason")
    if target.get("binsec") == "required" and "linux" not in name:
      fail(errors, f"target {name} requires BINSEC but is not a Linux target")
    compiler_api_item_count = target.get("compiler_api_item_count")
    compiler_api_sha256 = target.get("compiler_api_sha256")
    if (compiler_api_item_count is None) != (compiler_api_sha256 is None):
      fail(errors, f"target {name} compiler public-API snapshot must provide both count and digest")
    elif target.get("physical_timing") == "required" and compiler_api_item_count is None:
      fail(errors, f"target {name} requires a compiler public-API snapshot for release evidence")
    if compiler_api_item_count is not None and (
      isinstance(compiler_api_item_count, bool)
      or not isinstance(compiler_api_item_count, int)
      or compiler_api_item_count <= 0
    ):
      fail(errors, f"target {name} compiler_api_item_count must be a positive integer")
    if compiler_api_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", str(compiler_api_sha256)):
      fail(errors, f"target {name} compiler_api_sha256 must be a lowercase SHA-256 digest")

  harness_sections = ct.get("harness", [])
  all_harness_symbols = {symbol for harness in harness_sections for symbol in harness.get("symbols", [])}
  if not harness_sections:
    fail(errors, "ct.toml has no [[harness]] sections")

  release_binary = ct.get("equality_evidence", {}).get("release_binary", {})
  expected_release_binary = {
    "name": "rscrypto-ct-evidence",
    "kind": "library-test",
    "profile": "release",
    "backend": "llvm",
    "features": ["std", "full", "parallel", "os-entropy"],
    "default_features": False,
  }
  for field, expected in expected_release_binary.items():
    if release_binary.get(field) != expected:
      fail(errors, f"equality release binary {field} expected {expected!r}, got {release_binary.get(field)!r}")

  harness_manifest_path = root / "tools" / "ct-harness" / "Cargo.toml"
  with harness_manifest_path.open("rb") as source:
    harness_dependency = tomllib.load(source)["dependencies"]["rscrypto"]
  if harness_dependency.get("features") != release_binary.get("features"):
    fail(errors, "CT harness rscrypto features do not match the equality release binary")
  if harness_dependency.get("default-features") != release_binary.get("default_features"):
    fail(errors, "CT harness rscrypto default features do not match the equality release binary")
  with (root / "Cargo.toml").open("rb") as source:
    package = tomllib.load(source)
  runner = package.get("target", {}).get("cfg(any(unix, windows))", {}).get("dev-dependencies", {}).get("dudect-bencher", {})
  if runner != {"path": "tools/ct-dudect/vendor/dudect-bencher"}:
    fail(errors, "DudeCT must use the vendored runner in the library tests")
  owner_widths = release_binary.get("owner_widths", [])
  owner_symbols = release_binary.get("owner_symbols", [])
  public_len_symbols = release_binary.get("public_len_symbols", [])
  if (
    not isinstance(owner_widths, list)
    or not owner_widths
    or any(isinstance(width, bool) or not isinstance(width, int) or width <= 0 for width in owner_widths)
    or owner_widths != sorted(set(owner_widths))
  ):
    fail(errors, f"equality release binary owner_widths must be positive, unique, and ordered: {owner_widths!r}")
  required_owner_widths = {16, 32, 48, 64}
  if not required_owner_widths.issubset(owner_widths):
    fail(errors, "equality release binary must cover the required 16-, 32-, 48-, and 64-byte owners")
  expected_owner_symbols = [f"ct_entry_owner_eq_{width}" for width in owner_widths]
  if owner_symbols != expected_owner_symbols:
    fail(errors, "equality release binary owner symbols do not match owner widths")
  equality_symbols = owner_symbols + public_len_symbols
  if not equality_symbols or len(equality_symbols) != len(set(equality_symbols)):
    fail(errors, "equality release binary symbols must be non-empty and unique")
  unknown_equality_symbols = sorted(set(equality_symbols) - all_harness_symbols)
  if unknown_equality_symbols:
    fail(errors, f"equality release binary references unknown harness symbol(s): {', '.join(unknown_equality_symbols)}")
  if release_binary.get("formal_owner_widths") != [16, 32, 48, 64]:
    fail(errors, "equality release binary formal_owner_widths must cover 16, 32, 48, and 64 bytes")
  for field in ("formal_limitation", "downstream_limitation"):
    if not isinstance(release_binary.get(field), str) or not release_binary.get(field, "").strip():
      fail(errors, f"equality release binary requires {field}")

  owner_primitives = [row for row in ct.get("primitive", []) if row.get("id") == "owner_equality.fixed"]
  if len(owner_primitives) != 1:
    fail(errors, "ct.toml must contain exactly one owner_equality.fixed primitive")
  else:
    owner_primitive = owner_primitives[0]
    if owner_primitive.get("release_owner_widths") != owner_widths:
      fail(errors, "owner_equality.fixed release widths do not match the equality release binary")
    if owner_primitive.get("harness", {}).get("symbols") != owner_symbols:
      fail(errors, "owner_equality.fixed harness symbols do not match the equality release binary")

  evidence_main = root / "src/ct_tests/retention.rs"
  retain_match = re.search(r"retain!\((.*?)\n  \);", evidence_main.read_text(), re.DOTALL)
  if retain_match is None:
    fail(errors, "CT harness lacks the final equality root retention list")
  else:
    retained_symbols = re.findall(r"\bct_entry_[A-Za-z0-9_]+\b", retain_match.group(1))
    if retained_symbols != equality_symbols:
      fail(errors, "CT harness equality retention list does not exactly match ct.toml")

  primitive_ids: set[str] = set()
  primitive_by_id: dict[str, dict] = {}
  for primitive in ct.get("primitive", []):
    primitive_id = primitive.get("id", "<unnamed>")
    if primitive_id in primitive_ids:
      fail(errors, f"duplicate primitive id {primitive_id}")
    else:
      primitive_by_id[primitive_id] = primitive
    primitive_ids.add(primitive_id)

    claim = primitive.get("claim")
    if claim not in VALID_CLAIMS:
      fail(errors, f"primitive {primitive_id} has invalid claim {claim!r}")
    if claim == "ct-claimed":
      fail(errors, f"primitive {primitive_id} is ct-claimed before release evidence gates exist")

    variants = primitive.get("variants", [])
    if (
      not isinstance(variants, list)
      or any(not isinstance(variant, str) or not variant for variant in variants)
      or len(variants) != len(set(variants))
    ):
      fail(errors, f"primitive {primitive_id} variants must be a list of unique non-empty strings")

    unsupported_timing_targets = primitive.get("physical_timing_unsupported_targets", [])
    if unsupported_timing_targets and (
      not isinstance(unsupported_timing_targets, list)
      or any(not isinstance(target, str) or not target for target in unsupported_timing_targets)
    ):
      fail(errors, f"primitive {primitive_id} physical_timing_unsupported_targets must be a list of target triples")
      unsupported_timing_targets = []
    if unsupported_timing_targets and not primitive.get("physical_timing_unsupported_reason"):
      fail(errors, f"primitive {primitive_id} physical_timing_unsupported_targets requires physical_timing_unsupported_reason")
    for unsupported_target in unsupported_timing_targets:
      if unsupported_target not in actual_targets:
        fail(errors, f"primitive {primitive_id} references unknown physical timing unsupported target {unsupported_target!r}")

    harness = primitive.get("harness")
    if not isinstance(harness, dict):
      fail(errors, f"primitive {primitive_id} missing [primitive.harness]")
      continue

    status = harness.get("status")
    if status not in VALID_HARNESS_STATUSES:
      fail(errors, f"primitive {primitive_id} has invalid harness status {status!r}")
      continue

    symbols = harness.get("symbols", [])
    gap = harness.get("gap", "")
    if status == "covered" and not symbols:
      fail(errors, f"primitive {primitive_id} marked covered without symbols")
    if status in {"partial", "missing", "not-applicable"} and not gap:
      fail(errors, f"primitive {primitive_id} status {status} requires an explicit gap")
    if status == "missing" and symbols:
      fail(errors, f"primitive {primitive_id} marked missing but lists symbols")
    if status == "not-applicable" and claim == "ct-intended":
      warn(warnings, f"primitive {primitive_id} is ct-intended but harness is not-applicable")

    for symbol in symbols:
      if symbol not in all_harness_symbols:
        fail(errors, f"primitive {primitive_id} references unknown harness symbol {symbol}")

  for harness in harness_sections:
    for covered in harness.get("covers", []):
      if covered not in primitive_ids:
        fail(errors, f"harness {harness.get('name', '<unnamed>')} covers unknown primitive {covered}")

  target_names = {row.get("name") for row in ct.get("target", [])}
  configured_waivers = expanded_waivers(ct.get("asm_waiver", []))
  errors.extend(validate_waivers(configured_waivers))
  for index, waiver in enumerate(configured_waivers):
    if not (isinstance(waiver.get("target"), str) and waiver["target"] in target_names
            and isinstance(waiver.get("primitive"), str) and waiver["primitive"] in primitive_ids):
      fail(errors, f"asm_waiver[{index}] must name an existing target and primitive")
    if waiver.get("classification") in {"outside-claim", "allowed-disclosure"}:
      reference = str(waiver.get("contract", "")).split(":")
      primitive = next((row for row in ct.get("primitive", []) if len(reference) >= 2 and row["id"] == reference[1]), {})
      if waiver["classification"] == "outside-claim":
        valid = len(reference) == 3 and reference[0] == "primitive" and reference[2] == "notes" and primitive.get("notes")
      else:
        valid = (
          len(reference) == 4 and reference[0] == "primitive" and reference[2] == "may_leak"
          and reference[1] == waiver.get("primitive") and reference[3] in primitive.get("may_leak", [])
        )
      if not valid:
        fail(errors, f"asm_waiver[{index}] contract must reference existing primitive notes or an allowed disclosure")
  for index, waiver in enumerate(configured_waivers):
    for error in source_reference_errors(root, waiver.get("source", "")):
      fail(errors, f"asm_waiver[{index}] {error}")
  configured_public_inputs = ct.get("asm_public_input", [])
  errors.extend(validate_public_inputs(configured_public_inputs))
  for index, rule in enumerate(configured_public_inputs):
    if rule.get("target") not in target_names:
      fail(errors, f"asm_public_input[{index}] must name an existing target")
    source = rule.get("source")
    if not isinstance(source, str) or not source.startswith("src/") or not (root / source).is_file():
      fail(errors, f"asm_public_input[{index}] source must name an existing source file")
  for index, rule in enumerate(ct.get("asm_public_operand", [])):
    required_fields = {"primitives", "roots", "symbol", "kind", "max_count", "source", "rationale"}
    if not required_fields <= set(rule) <= required_fields | {"targets"}:
      fail(errors, f"asm_public_operand[{index}] has incomplete or unknown fields")
      continue
    rule_targets = rule.get("targets", [])
    if "targets" in rule and (
      not isinstance(rule_targets, list)
      or not rule_targets
      or any(not isinstance(value, str) or value not in target_names for value in rule_targets)
      or len(rule_targets) != len(set(rule_targets))
    ):
      fail(errors, f"asm_public_operand[{index}] targets must be a non-empty list of unique ct.toml targets")
    rule_primitives = rule.get("primitives")
    rule_roots = rule.get("roots")
    if (
      not isinstance(rule_primitives, list)
      or not rule_primitives
      or any(not isinstance(value, str) or not value for value in rule_primitives)
      or len(rule_primitives) != len(set(rule_primitives))
    ):
      fail(errors, f"asm_public_operand[{index}] primitives must be a non-empty list of unique strings")
      continue
    if (
      not isinstance(rule_roots, list)
      or not rule_roots
      or any(not isinstance(value, str) or not value for value in rule_roots)
      or len(rule_roots) != len(set(rule_roots))
    ):
      fail(errors, f"asm_public_operand[{index}] roots must be a non-empty list of unique strings")
      continue
    unknown_primitives = sorted(set(rule_primitives) - primitive_ids)
    if unknown_primitives:
      fail(errors, f"asm_public_operand[{index}] references unknown primitives: {', '.join(unknown_primitives)}")
      continue
    owned_roots = {
      symbol
      for primitive in ct.get("primitive", [])
      if primitive.get("id") in rule_primitives
      for symbol in primitive.get("harness", {}).get("symbols", [])
    }
    unknown_roots = sorted(set(rule_roots) - owned_roots)
    if unknown_roots:
      fail(errors, f"asm_public_operand[{index}] roots are not owned by its primitives: {', '.join(unknown_roots)}")
    for primitive_id in rule_primitives:
      primitive_roots = {
        symbol
        for primitive in ct.get("primitive", [])
        if primitive.get("id") == primitive_id
        for symbol in primitive.get("harness", {}).get("symbols", [])
      }
      if set(rule_roots).isdisjoint(primitive_roots):
        fail(errors, f"asm_public_operand[{index}] has no root owned by primitive {primitive_id}")
    if rule.get("kind") not in {"variable_latency_division", "variable_latency_multiply"}:
      fail(errors, f"asm_public_operand[{index}] kind is not a public-operand-classifiable instruction")
    max_count = rule.get("max_count")
    if isinstance(max_count, bool) or not isinstance(max_count, int) or max_count <= 0:
      fail(errors, f"asm_public_operand[{index}] max_count must be a positive integer")
    for error in source_reference_errors(root, rule.get("source", "")):
      fail(errors, f"asm_public_operand[{index}] {error}")
    if not isinstance(rule.get("rationale"), str) or not rule.get("rationale", "").strip():
      fail(errors, f"asm_public_operand[{index}] requires a rationale")

  select_branch = ct.get("asm_select_branch", {})
  if not isinstance(select_branch, dict):
    fail(errors, "asm_select_branch must be a table")
    select_branch = {}
  enforced = select_branch.get("enforced_primitives", [])
  unreachable = select_branch.get("unreachable_symbols", [])
  if set(select_branch) - {"enforced_primitives", "unreachable_symbols"}:
    fail(errors, "asm_select_branch has unknown fields")
  if (
    not isinstance(unreachable, list)
    or any(not isinstance(value, str) or not value.strip() for value in unreachable)
    or len(unreachable) != len(set(unreachable))
  ):
    fail(errors, "asm_select_branch unreachable_symbols must be a list of unique strings")
    unreachable = []
  if (
    not isinstance(enforced, list)
    or any(not isinstance(value, str) or not value for value in enforced)
    or len(enforced) != len(set(enforced))
  ):
    fail(errors, "asm_select_branch enforced_primitives must be a list of unique strings")
  else:
    claimed = {primitive.get("id") for primitive in ct.get("primitive", []) if primitive.get("claim") == "ct-intended"}
    for primitive_id in sorted(set(enforced) - claimed):
      fail(errors, f"asm_select_branch enforces {primitive_id}, which is not a ct-intended primitive")
    enforced_roots = {
      symbol for primitive_id in enforced
      for symbol in primitive_by_id.get(primitive_id, {}).get("harness", {}).get("symbols", [])
    }
    for symbol in sorted(enforced_roots.intersection(unreachable)):
      fail(errors, f"enforced CT root {symbol} cannot also be unreachable from the enforced roots")
  # The asm scan reads only the linked binary, so the evidence binary must retain every manifest root.
  retained = {
    symbol for block in re.findall(r"retain!\((.*?)\n  \);", evidence_main.read_text(), re.DOTALL)
    for symbol in re.findall(r"\bct_entry_[A-Za-z0-9_]+\b", block)
  }
  manifest_roots = {
    symbol for primitive in ct.get("primitive", []) for symbol in primitive.get("harness", {}).get("symbols", [])
  } | {symbol for harness in ct.get("harness", []) for symbol in harness.get("symbols", [])}
  for symbol in sorted(manifest_roots - retained):
    fail(errors, f"CT root {symbol} is not retained in the linked harness")

  for policy in (dudect_confirmation_policy, dudect_min_median_ticks):
    try:
      policy(ct)
    except ValueError as exc:
      fail(errors, str(exc))

  dudect_names: set[str] = set()
  dudect_by_name: dict[str, dict] = {}
  for case in ct.get("dudect_case", []):
    name = case.get("name", "<unnamed>")
    if name in dudect_names:
      fail(errors, f"duplicate DudeCT case name {name}")
    dudect_names.add(name)
    dudect_by_name[name] = case
    primitive = case.get("primitive")
    if primitive not in primitive_ids:
      fail(errors, f"DudeCT case {name} references unknown primitive {primitive!r}")
    if not case.get("filter"):
      fail(errors, f"DudeCT case {name} missing filter")
    if case.get("gate") == "diagnostic" and not (case.get("reason") or case.get("notes")):
      fail(errors, f"diagnostic DudeCT case {name} requires reason or notes")
    if "diagnostic_targets" in case:
      diagnostic_targets = case["diagnostic_targets"]
      if (
        not isinstance(diagnostic_targets, list)
        or not diagnostic_targets
        or any(not isinstance(target, str) for target in diagnostic_targets)
        or len(set(diagnostic_targets)) != len(diagnostic_targets)
      ):
        fail(errors, f"DudeCT case {name} diagnostic_targets must be a non-empty list of distinct target names")
      else:
        unknown_targets = sorted(set(diagnostic_targets) - set(target_by_name))
        if unknown_targets:
          fail(errors, f"DudeCT case {name} diagnostic_targets names unknown target(s): {', '.join(unknown_targets)}")
      if case.get("gate", "required") != "required":
        fail(errors, f"DudeCT case {name} diagnostic_targets applies only to a required case")
      reason = case.get("diagnostic_targets_reason")
      if not isinstance(reason, str) or not reason.strip():
        fail(errors, f"DudeCT case {name} diagnostic_targets requires diagnostic_targets_reason")
    elif case.get("diagnostic_targets_reason") is not None:
      fail(errors, f"DudeCT case {name} diagnostic_targets_reason requires diagnostic_targets")
    limit = case.get("threshold_abs_max_t")
    if limit is not None and (
      isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit) or limit <= 0
    ):
      fail(errors, f"DudeCT case {name} threshold_abs_max_t must be finite and positive")
    timeout_seconds = case.get("timeout_seconds")
    if timeout_seconds is not None:
      if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or timeout_seconds <= 0:
        fail(errors, f"DudeCT case {name} timeout_seconds must be a positive integer")
      timeout_reason = case.get("timeout_reason")
      if not isinstance(timeout_reason, str) or not timeout_reason.strip():
        fail(errors, f"DudeCT case {name} timeout_seconds requires timeout_reason")
    elif case.get("timeout_reason") is not None:
      fail(errors, f"DudeCT case {name} timeout_reason requires timeout_seconds")

  registered_dudect = dudect_registered_benches(root, errors)
  if registered_dudect:
    missing_from_manifest = sorted(registered_dudect - dudect_names)
    missing_from_runner = sorted(dudect_names - registered_dudect)
    if missing_from_manifest:
      fail(errors, f"DudeCT runner has unmanifested bench(es): {', '.join(missing_from_manifest)}")
    if missing_from_runner:
      fail(errors, f"ct.toml has DudeCT case(s) missing from runner: {', '.join(missing_from_runner)}")
    for case in ct.get("dudect_case", []):
      name = case.get("name", "<unnamed>")
      filter_value = str(case.get("filter", ""))
      matches = sorted(bench for bench in registered_dudect if filter_value in bench)
      if matches != [name]:
        matched = ", ".join(matches) if matches else "<none>"
        fail(errors, f"DudeCT case {name} filter {filter_value!r} must match exactly itself; matched: {matched}")

  unit_ids: set[str] = set()
  for unit in ct.get("evidence_unit", []):
    unit_id = unit.get("id", "<unnamed>")
    if unit_id in unit_ids:
      fail(errors, f"duplicate evidence unit id {unit_id}")
    unit_ids.add(unit_id)

    primitive_id = unit.get("primitive")
    primitive = primitive_by_id.get(primitive_id)
    if primitive is None:
      fail(errors, f"evidence unit {unit_id} references unknown primitive {primitive_id!r}")
    variant = unit.get("variant")
    if not variant:
      fail(errors, f"evidence unit {unit_id} missing variant")
    elif primitive is not None and variant not in primitive.get("variants", []):
      fail(errors, f"evidence unit {unit_id} variant {variant!r} is not declared by primitive {primitive_id}")

    dudect = unit.get("dudect", [])
    if not isinstance(dudect, list):
      fail(errors, f"evidence unit {unit_id} dudect must be a list")
      dudect = []
    for case_name in dudect:
      case = dudect_by_name.get(case_name)
      if case is None:
        fail(errors, f"evidence unit {unit_id} references unknown DudeCT case {case_name!r}")
        continue
      if case.get("primitive") != primitive_id:
        fail(errors, f"evidence unit {unit_id} references DudeCT case {case_name} for different primitive {case.get('primitive')!r}")
      if case.get("gate") == "diagnostic":
        fail(errors, f"evidence unit {unit_id} cannot rely on diagnostic DudeCT case {case_name}")
    binsec = unit.get("binsec", [])
    if binsec and not isinstance(binsec, list):
      fail(errors, f"evidence unit {unit_id} binsec must be a list")

  binsec_ids: set[str] = set()
  binsec_by_id: dict[str, dict] = {}
  for kernel in ct.get("binsec_kernel", []):
    kernel_id = kernel.get("id", "<unnamed>")
    if kernel_id in binsec_ids:
      fail(errors, f"duplicate BINSEC kernel id {kernel_id}")
    binsec_ids.add(kernel_id)
    binsec_by_id[kernel_id] = kernel

    primitive = kernel.get("primitive")
    if primitive not in primitive_ids:
      fail(errors, f"BINSEC kernel {kernel_id} references unknown primitive {primitive!r}")

    symbol = kernel.get("symbol")
    if not isinstance(symbol, str) or not symbol.startswith("ct_binsec_"):
      fail(errors, f"BINSEC kernel {kernel_id} has invalid symbol {symbol!r}")

    tier = kernel.get("tier")
    if tier not in VALID_BINSEC_TIERS:
      fail(errors, f"BINSEC kernel {kernel_id} has invalid tier {tier!r}")

    if not isinstance(kernel.get("required"), bool):
      fail(errors, f"BINSEC kernel {kernel_id} required must be boolean")

    claim = kernel.get("claim")
    if claim not in VALID_CLAIMS:
      fail(errors, f"BINSEC kernel {kernel_id} has invalid claim {claim!r}")
    if claim == "ct-claimed":
      fail(errors, f"BINSEC kernel {kernel_id} is ct-claimed before release evidence gates exist")

    targets = kernel.get("targets")
    if not isinstance(targets, list) or not targets:
      fail(errors, f"BINSEC kernel {kernel_id} targets must be a non-empty list")
    else:
      for target in targets:
        if target == "*":
          continue
        if target not in actual_targets:
          fail(errors, f"BINSEC kernel {kernel_id} references unknown target {target!r}")

    secrets = kernel.get("secrets")
    if not isinstance(secrets, list) or not secrets:
      fail(errors, f"BINSEC kernel {kernel_id} secrets must be a non-empty list")
    else:
      for secret in secrets:
        name = secret.get("name") if isinstance(secret, dict) else None
        kind = secret.get("kind") if isinstance(secret, dict) else None
        bytes_len = secret.get("bytes") if isinstance(secret, dict) else None
        if not isinstance(name, str) or not name:
          fail(errors, f"BINSEC kernel {kernel_id} has secret with invalid name")
        if kind not in VALID_BINSEC_INPUT_KINDS:
          fail(errors, f"BINSEC kernel {kernel_id} secret {name!r} has invalid kind {kind!r}")
        if kind == "global" and (not isinstance(bytes_len, int) or bytes_len <= 0):
          fail(errors, f"BINSEC kernel {kernel_id} secret {name!r} bytes must be positive")

    public = kernel.get("public", [])
    if not isinstance(public, list):
      fail(errors, f"BINSEC kernel {kernel_id} public must be a list")
    else:
      for item in public:
        is_table = isinstance(item, dict)
        name = item.get("name") if is_table else None
        kind = item.get("kind") if is_table else None
        if not isinstance(name, str) or not name:
          fail(errors, f"BINSEC kernel {kernel_id} has public input with invalid name")
        if kind not in VALID_BINSEC_INPUT_KINDS:
          fail(errors, f"BINSEC kernel {kernel_id} public input {name!r} has invalid kind {kind!r}")
        if kind == "const" and is_table and "value" not in item:
          fail(errors, f"BINSEC kernel {kernel_id} public const {name!r} missing value")

    assumptions = kernel.get("assumptions", [])
    if not isinstance(assumptions, list) or any(not isinstance(assumption, str) for assumption in assumptions):
      fail(errors, f"BINSEC kernel {kernel_id} assumptions must be a list of strings")

  for unit in ct.get("evidence_unit", []):
    unit_id = unit.get("id", "<unnamed>")
    primitive = unit.get("primitive")
    for kernel_id in unit.get("binsec", []):
      kernel = binsec_by_id.get(kernel_id)
      if kernel is None:
        fail(errors, f"evidence unit {unit_id} references unknown BINSEC kernel {kernel_id!r}")
        continue
      if kernel.get("primitive") != primitive:
        fail(errors, f"evidence unit {unit_id} references BINSEC kernel {kernel_id} for different primitive {kernel.get('primitive')!r}")
      if not kernel.get("required", False):
        fail(errors, f"evidence unit {unit_id} cannot rely on non-required BINSEC kernel {kernel_id}")

  inventory = ct.get("operation_inventory")
  if not isinstance(inventory, dict):
    fail(errors, "ct.toml missing [operation_inventory]")
  else:
    if inventory.get("schema_version") != 1:
      fail(errors, f"operation_inventory schema_version expected 1, got {inventory.get('schema_version')!r}")
    if inventory.get("authority") != "ct.toml":
      fail(errors, "operation_inventory authority must be ct.toml")
    required_scope = {"production", "feature-gated", "target-gated", "trait-defaults", "escape-hatches"}
    actual_scope = set(inventory.get("scope", []))
    if actual_scope != required_scope:
      fail(errors, f"operation_inventory scope must be exactly {', '.join(sorted(required_scope))}")
    prefixes = inventory.get("compiler_api_prefixes")
    if not isinstance(prefixes, list) or not prefixes or any(not isinstance(prefix, str) or not prefix for prefix in prefixes):
      fail(errors, "operation_inventory compiler_api_prefixes must be a non-empty list of strings")
    elif len(prefixes) != len(set(prefixes)):
      fail(errors, "operation_inventory compiler_api_prefixes must not contain duplicates")
    else:
      target_inventory = target_by_name.get(selected_target)
      if target_inventory is None:
        fail(errors, f"compiler public-API inventory target is not declared: {selected_target}")
      elif target_inventory.get("compiler_api_item_count") is None or target_inventory.get("compiler_api_sha256") is None:
        fail(errors, f"target {selected_target} has no compiler public-API snapshot; evidence remains unsupported")
      else:
        snapshot = compiler_public_api_snapshot(root, selected_target, tuple(prefixes), errors)
        if snapshot is not None:
          actual_count, actual_sha256 = snapshot
          expected_count = target_inventory.get("compiler_api_item_count")
          expected_sha256 = target_inventory.get("compiler_api_sha256")
          if actual_count != expected_count:
            fail(
              errors,
              f"compiler public-API inventory for {selected_target} expected {expected_count} items, got {actual_count}",
            )
          if actual_sha256 != expected_sha256:
            fail(
              errors,
              f"compiler public-API inventory digest changed for {selected_target}; audit and classify the public surface before updating ct.toml",
            )

  operation_ids: set[str] = set()
  operation_api: dict[str, str] = {}
  referenced_primitives: set[str] = set()
  known_evidence = {
    "primitive": primitive_ids,
    "unit": unit_ids,
    "harness": all_harness_symbols,
    "dudect": dudect_names,
    "binsec": binsec_ids,
  }
  for operation in ct.get("operation", []):
    operation_id = operation.get("id", "<unnamed>")
    if operation_id in operation_ids:
      fail(errors, f"duplicate operation id {operation_id}")
    operation_ids.add(operation_id)

    claim = operation.get("claim")
    if claim not in VALID_CLAIMS:
      fail(errors, f"operation {operation_id} has invalid claim {claim!r}")
    if claim == "ct-claimed":
      fail(errors, f"operation {operation_id} is ct-claimed before release evidence gates exist")

    for field in ("api", "features", "targets", "variable_time_components", "permitted_leakage"):
      values = operation.get(field)
      if not isinstance(values, list) or not values or any(not isinstance(value, str) or not value for value in values):
        fail(errors, f"operation {operation_id} {field} must be a non-empty list of strings")
    for field in ("secret_inputs", "public_inputs"):
      values = operation.get(field)
      if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
        fail(errors, f"operation {operation_id} {field} must be a list of strings")

    for api in operation.get("api", []):
      owner = operation_api.get(api)
      if owner is not None:
        fail(errors, f"operation API family {api!r} is listed by both {owner} and {operation_id}")
      operation_api[api] = operation_id

    evidence = operation.get("evidence", [])
    limitation = operation.get("limitation")
    if not evidence and not (isinstance(limitation, str) and limitation.strip()):
      fail(errors, f"operation {operation_id} requires linked evidence or an explicit limitation")
    if evidence and (not isinstance(evidence, list) or any(not isinstance(value, str) for value in evidence)):
      fail(errors, f"operation {operation_id} evidence must be a list of kind:id strings")
      evidence = []
    for reference in evidence:
      kind, separator, evidence_id = reference.partition(":")
      if not separator or kind not in VALID_OPERATION_EVIDENCE_KINDS or not evidence_id:
        fail(errors, f"operation {operation_id} has invalid evidence reference {reference!r}")
        continue
      if evidence_id not in known_evidence[kind]:
        fail(errors, f"operation {operation_id} references unknown {kind} evidence {evidence_id!r}")
      if kind == "primitive":
        referenced_primitives.add(evidence_id)

  if not operation_ids:
    fail(errors, "ct.toml has no [[operation]] security inventory")
  missing_operation_primitives = sorted(primitive_ids - referenced_primitives)
  if missing_operation_primitives:
    fail(errors, f"security operation inventory does not map primitive(s): {', '.join(missing_operation_primitives)}")

  comparison_ids: set[str] = set()
  expected_public_len_calls: dict[str, int] = {}
  for comparison in ct.get("public_len_comparison", []):
    comparison_id = comparison.get("id", "<unnamed>")
    if comparison_id in comparison_ids:
      fail(errors, f"duplicate public-length comparison id {comparison_id}")
    comparison_ids.add(comparison_id)

    call_count = comparison.get("call_count")
    if type(call_count) is not int or call_count <= 0:
      fail(errors, f"public-length comparison {comparison_id} call_count must be a positive integer")
      continue
    sources = comparison.get("sources", {comparison.get("source"): call_count})
    if not isinstance(sources, dict) or not sources or any(type(count) is not int or count <= 0 for count in sources.values()):
      fail(errors, f"public-length comparison {comparison_id} requires a positive count per source")
      continue
    if sum(sources.values()) != call_count:
      fail(errors, f"public-length comparison {comparison_id} source counts do not add up to call_count")
    for source, count in sources.items():
      if not isinstance(source, str) or not source.startswith("src/") or not (root / source).is_file():
        fail(errors, f"public-length comparison {comparison_id} has invalid source {source!r}")
        continue
      if source in expected_public_len_calls:
        fail(errors, f"public-length comparison source {source} is listed more than once")
      expected_public_len_calls[source] = count

    operations = comparison.get("operations")
    if not isinstance(operations, list) or not operations:
      fail(errors, f"public-length comparison {comparison_id} operations must be a non-empty list")
    else:
      for operation_id in operations:
        if operation_id not in operation_ids:
          fail(errors, f"public-length comparison {comparison_id} references unknown operation {operation_id!r}")
    for field in ("public_length", "secret_contents", "tests"):
      if not isinstance(comparison.get(field), str) or not comparison.get(field, "").strip():
        fail(errors, f"public-length comparison {comparison_id} requires {field}")
    evidence_symbols = comparison.get("evidence_symbols")
    if not isinstance(evidence_symbols, list) or not evidence_symbols:
      fail(errors, f"public-length comparison {comparison_id} requires release evidence symbols")
      evidence_symbols = []
    for symbol in evidence_symbols:
      if symbol not in public_len_symbols:
        fail(errors, f"public-length comparison {comparison_id} references unknown release symbol {symbol!r}")
    evidenced_call_count = comparison.get("evidenced_call_count")
    limited_call_count = comparison.get("limited_call_count")
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in (evidenced_call_count, limited_call_count)):
      fail(errors, f"public-length comparison {comparison_id} evidence counts must be non-negative integers")
    elif evidenced_call_count + limited_call_count != call_count:
      fail(errors, f"public-length comparison {comparison_id} evidence counts do not equal call_count")
    limitation = comparison.get("limitation")
    if isinstance(limited_call_count, int) and limited_call_count > 0 and (
      not isinstance(limitation, str) or not limitation.strip()
    ):
      fail(errors, f"public-length comparison {comparison_id} limited calls require an explicit limitation")

  mapped_public_len_symbols = {
    symbol for comparison in ct.get("public_len_comparison", []) for symbol in comparison.get("evidence_symbols", [])
  }
  if mapped_public_len_symbols != set(public_len_symbols):
    fail(errors, "public-length comparison evidence does not exactly cover the release binary public-length symbols")

  actual_public_len_calls: dict[str, int] = {}
  for source_path in (root / "src").rglob("*.rs"):
    count = source_path.read_text().count("ct::public_len_eq(")
    if count:
      actual_public_len_calls[source_path.relative_to(root).as_posix()] = count
  if actual_public_len_calls != expected_public_len_calls:
    missing_sources = sorted(set(actual_public_len_calls) - set(expected_public_len_calls))
    stale_sources = sorted(set(expected_public_len_calls) - set(actual_public_len_calls))
    wrong_counts = sorted(
      source
      for source in set(actual_public_len_calls).intersection(expected_public_len_calls)
      if actual_public_len_calls[source] != expected_public_len_calls[source]
    )
    if missing_sources:
      fail(errors, f"unclassified public_len_eq caller source(s): {', '.join(missing_sources)}")
    if stale_sources:
      fail(errors, f"stale public_len_eq inventory source(s): {', '.join(stale_sources)}")
    for source in wrong_counts:
      fail(
        errors,
        f"public_len_eq call count for {source} expected {expected_public_len_calls[source]}, got {actual_public_len_calls[source]}",
      )

  return ct


def validate_strict_coverage(ct: dict, errors: list[str], target: str | None = None) -> None:
  targets = binsec_required_targets(ct)
  dudect_primitives = {case.get("primitive") for case in required_dudect_cases(ct, target)}
  dudect_case_names = {case.get("name") for case in required_dudect_cases(ct, target)}
  dudect_cases_by_name = {case.get("name"): case for case in ct.get("dudect_case", [])}
  evidence_units_by_primitive: dict[str, list[dict]] = {}
  for unit in ct.get("evidence_unit", []):
    primitive = unit.get("primitive")
    if isinstance(primitive, str):
      evidence_units_by_primitive.setdefault(primitive, []).append(unit)

  required_binsec_targets: dict[str, set[str]] = {}
  for kernel in ct.get("binsec_kernel", []):
    if not kernel.get("required", False):
      continue
    primitive = kernel.get("primitive")
    if not isinstance(primitive, str):
      continue
    required_binsec_targets.setdefault(primitive, set()).update(binsec_kernel_targets(ct, kernel))

  for primitive in ct_required_primitives(ct):
    primitive_id = primitive.get("id", "<unnamed>")
    if not primitive_supports_physical_timing(primitive, target):
      continue
    if primitive_requires_evidence(ct, primitive, "dudect") and primitive_id not in dudect_primitives:
      fail(errors, f"primitive {primitive_id} requires at least one non-diagnostic DudeCT case")
    variants = primitive.get("variants", [])
    if primitive_requires_evidence(ct, primitive, "dudect") and variants:
      units = evidence_units_by_primitive.get(primitive_id, [])
      covered_variants = {unit.get("variant") for unit in units if unit.get("dudect")}
      missing_variants = sorted(set(variants) - covered_variants)
      if missing_variants:
        fail(errors, f"primitive {primitive_id} requires DudeCT evidence for variant(s): {', '.join(missing_variants)}")
      for unit in units:
        unit_id = unit.get("id", "<unnamed>")
        unit_cases = [
          case_name for case_name in unit.get("dudect", [])
          if not is_diagnostic_dudect_case(dudect_cases_by_name.get(case_name, {}), target)
        ]
        if unit.get("dudect") and not unit_cases:
          fail(errors, f"primitive {primitive_id} evidence unit {unit_id} has no DudeCT case required on {target}")
        for case_name in unit_cases:
          if case_name not in dudect_case_names:
            fail(errors, f"primitive {primitive_id} evidence unit {unit_id} lacks a non-diagnostic DudeCT case {case_name!r}")
    if primitive_requires_evidence(ct, primitive, "binsec"):
      covered_targets = required_binsec_targets.get(primitive_id, set())
      missing_targets = sorted(targets - covered_targets)
      if missing_targets:
        fail(
          errors,
          f"primitive {primitive_id} requires BINSEC but lacks required kernels for target(s): {', '.join(missing_targets)}",
        )
      variants = primitive.get("variants", [])
      if variants:
        units = evidence_units_by_primitive.get(primitive_id, [])
        units_by_variant = {unit.get("variant"): unit for unit in units}
        for variant in sorted(variants):
          unit = units_by_variant.get(variant)
          if unit is None:
            fail(errors, f"primitive {primitive_id} requires BINSEC evidence unit for variant {variant}")
            continue
          if not unit.get("binsec"):
            fail(errors, f"primitive {primitive_id} variant {variant} requires BINSEC kernel evidence")


def validate_artifacts(root: Path, target: str, profile: str, ct: dict, errors: list[str], warnings: list[str],
                       findings: list[str] | None = None) -> None:
  """Check the artifacts; `findings` collects verdict failures of complete evidence, `errors` the rest."""
  findings = errors if findings is None else findings
  out_dir = root / "target" / "ct" / target / profile
  artifact_dir = out_dir / "artifacts"
  provenance_path = out_dir / "provenance.json"
  evidence_path = out_dir / "evidence-index.json"
  heuristics_path = out_dir / "asm-heuristics.json"
  heuristics_summary_path = out_dir / "asm-heuristics.md"
  hashes_path = out_dir / "artifact-hashes.txt"

  if not out_dir.exists():
    fail(errors, f"artifact output directory missing: {out_dir}")
    return
  if not artifact_dir.exists():
    fail(errors, f"artifact directory missing: {artifact_dir}")
    return
  if not provenance_path.exists():
    fail(errors, f"provenance missing: {provenance_path}")
  if not evidence_path.exists():
    fail(errors, f"evidence index missing: {evidence_path}")
  if not heuristics_path.exists():
    fail(errors, f"asm heuristics report missing: {heuristics_path}")
  if not heuristics_summary_path.exists():
    fail(errors, f"asm heuristics summary missing: {heuristics_summary_path}")
  if not hashes_path.exists():
    fail(errors, f"artifact hashes missing: {hashes_path}")

  files = list(artifact_dir.iterdir())
  required_suffix_groups = [
    (".ll",),
    (".s",),
    (".o", ".obj"),
    (".o.symbols.txt", ".obj.symbols.txt"),
    (".o.size.txt", ".obj.size.txt"),
    (".binary.disasm.txt",),
    (".binary.symbols.txt",),
    (".binary.size.txt",),
  ]
  for suffixes in required_suffix_groups:
    if not any(path.name.endswith(suffixes) for path in files):
      fail(errors, f"artifact suffix {' or '.join(suffixes)} missing in {artifact_dir}")

  provenance = {}
  if provenance_path.exists():
    try:
      provenance = json.loads(provenance_path.read_text())
    except json.JSONDecodeError as exc:
      fail(errors, f"invalid provenance JSON: {exc}")
    else:
      expected = {
        "crate": "rscrypto",
        "manifest": "ct.toml",
        "backend": "llvm",
        "target": target,
        "profile": profile,
      }
      for key, value in expected.items():
        if provenance.get(key) != value:
          fail(errors, f"provenance {key} expected {value!r}, got {provenance.get(key)!r}")
      for key in sorted(PROVENANCE_REQUIRED_KEYS):
        if key not in provenance:
          fail(errors, f"provenance missing {key}")
      if provenance.get("schema_version") != 2:
        fail(errors, f"provenance schema_version expected 2, got {provenance.get('schema_version')!r}")
      if provenance.get("kind") != "rscrypto.ct.provenance":
        fail(errors, f"provenance kind expected 'rscrypto.ct.provenance', got {provenance.get('kind')!r}")
      if provenance.get("target_triple") != target:
        fail(errors, f"provenance target_triple expected {target!r}, got {provenance.get('target_triple')!r}")
      if provenance.get("rustc_channel") not in {"stable", "beta", "nightly", "unknown"}:
        fail(errors, f"provenance rustc_channel invalid: {provenance.get('rustc_channel')!r}")
      if not isinstance(provenance.get("features"), list) or not provenance.get("features"):
        fail(errors, "provenance features must be a non-empty list")
      if not isinstance(provenance.get("effective_rustflags"), list):
        fail(errors, "provenance effective_rustflags must be a list")
      if not isinstance(provenance.get("rustflags_source"), str) or not provenance.get("rustflags_source"):
        fail(errors, "provenance rustflags_source must be a non-empty string")
      if not isinstance(provenance.get("target_cfg_features"), list):
        fail(errors, "provenance target_cfg_features must be a list")
      if not isinstance(provenance.get("target_features"), list):
        fail(errors, "provenance target_features must be a list")
      if not isinstance(provenance.get("link_args"), list):
        fail(errors, "provenance link_args must be a list")
      for field in ("linker", "linker_source", "linker_path", "linker_sha256", "linker_version"):
        if not isinstance(provenance.get(field), str) or not provenance.get(field):
          fail(errors, f"provenance {field} must be a non-empty string")
      if provenance.get("linker_command") != "artifacts/linker-command.txt":
        fail(errors, "provenance linker_command must name the archived linker command")
      linker_log = artifact_dir / "linker-command.txt"
      if not linker_log.is_file() or provenance.get("linker_command_sha256") != sha256_file(linker_log):
        fail(errors, "provenance linker_command_sha256 mismatch")
      release_binary = ct.get("equality_evidence", {}).get("release_binary", {})
      if provenance.get("features") != release_binary.get("features"):
        fail(errors, "provenance features do not match the equality release binary feature set")
      for field in ("opt_level", "lto", "panic", "codegen_units", "overflow_checks", "debug", "strip"):
        if provenance.get(field) in (None, "unknown"):
          fail(errors, f"provenance {field} must identify the resolved harness profile")
      if not isinstance(provenance.get("artifacts"), list) or not provenance.get("artifacts"):
        fail(errors, "provenance artifacts must be a non-empty list")
      if not isinstance(provenance.get("reports"), list):
        fail(errors, "provenance reports must be a list")
      tools = provenance.get("tools", {})
      if not isinstance(tools, dict):
        fail(errors, "provenance tools must be an object")
      else:
        for tool in ("python", "cargo", "rustc", "llvm_objdump", "llvm_nm", "llvm_size"):
          if not isinstance(tools.get(tool), str) or not tools.get(tool):
            fail(errors, f"provenance tools.{tool} must be a non-empty version string")
      if (root / "ct.toml").exists() and provenance.get("ct_manifest_sha256") != sha256_file(root / "ct.toml"):
        fail(errors, "provenance ct_manifest_sha256 does not match ct.toml")
      dependency_lock = root / str(provenance.get("dependency_lockfile", ""))
      if dependency_lock.exists() and provenance.get("dependency_lockfile_sha256") != sha256_file(dependency_lock):
        fail(errors, "provenance dependency_lockfile_sha256 mismatch")
      workspace_lock = root / str(provenance.get("workspace_lockfile", ""))
      if workspace_lock.exists() and provenance.get("workspace_lockfile_sha256") != sha256_file(workspace_lock):
        fail(errors, "provenance workspace_lockfile_sha256 mismatch")
      component_locks = provenance.get("component_lockfiles", [])
      if not isinstance(component_locks, list) or not component_locks:
        fail(errors, "provenance component_lockfiles must be a non-empty list")
      else:
        expected_lock_paths = {"Cargo.lock", "tools/Cargo.lock"}
        actual_lock_paths = [record.get("path") for record in component_locks]
        if len(actual_lock_paths) != len(set(actual_lock_paths)) or set(actual_lock_paths) != expected_lock_paths:
          fail(errors, "provenance component_lockfiles does not match the required lockfile set")
        for record in component_locks:
          path = root / str(record.get("path", ""))
          if not path.is_file() or record.get("sha256") != sha256_file(path):
            fail(errors, f"provenance component lockfile mismatch: {record.get('path')!r}")

  if hashes_path.exists():
    recorded = recorded_hashes(hashes_path)
    for path in files:
      if path.is_file():
        actual = sha256_file(path)
        expected = recorded.get(path.name)
        if expected is None:
          fail(errors, f"artifact {path.name} missing from artifact-hashes.txt")
        elif expected != actual:
          fail(errors, f"artifact {path.name} hash mismatch")
    if provenance.get("artifacts"):
      provenance_hashes = {artifact.get("name"): artifact.get("sha256") for artifact in provenance.get("artifacts", [])}
      if recorded != provenance_hashes:
        fail(errors, "artifact-hashes.txt does not match provenance artifacts")

  actual_symbols = generated_symbols(artifact_dir)
  expected_symbols = {symbol for harness in ct.get("harness", []) for symbol in harness.get("symbols", [])}
  missing_symbols = sorted(expected_symbols - actual_symbols)
  if missing_symbols:
    fail(errors, f"generated artifacts missing harness symbol(s): {', '.join(missing_symbols)}")

  extra_symbols = sorted(symbol for symbol in actual_symbols if symbol not in expected_symbols)
  if extra_symbols:
    warn(warnings, f"generated artifacts include unmanifested ct_entry symbol(s): {', '.join(extra_symbols)}")

  equality_symbols = set(ct.get("equality_evidence", {}).get("release_binary", {}).get("owner_symbols", []))
  equality_symbols.update(ct.get("equality_evidence", {}).get("release_binary", {}).get("public_len_symbols", []))
  equality_object_maps = sorted(artifact_dir.glob("rscrypto_ct_evidence*.o.symbols.txt"))
  equality_object_maps.extend(sorted(artifact_dir.glob("rscrypto_ct_evidence*.obj.symbols.txt")))
  binary_maps = sorted(artifact_dir.glob("*.binary.symbols.txt"))
  binary_disassemblies = sorted(artifact_dir.glob("*.binary.disasm.txt"))
  binary_raw_disassemblies = sorted(artifact_dir.glob("*.binary.raw-disasm.txt"))
  binary_nm_maps = sorted(artifact_dir.glob("*.binary.nm-symbols.txt"))
  binary_indirect_maps = sorted(artifact_dir.glob("*.binary.indirect-symbols.txt"))
  binary_link_maps = sorted(artifact_dir.glob("rscrypto-ct-evidence.link-map.txt"))
  binary_ld64_maps = sorted(artifact_dir.glob("rscrypto-ct-evidence.ld64-map.txt"))
  linked_binaries = sorted(
    path for path in artifact_dir.iterdir() if path.name in {"rscrypto-ct-evidence", "rscrypto-ct-evidence.exe"}
  )
  for role, paths in (
    ("equality pre-link object symbol map", equality_object_maps),
    ("final linked equality binary symbol map", binary_maps),
    ("final linked equality binary disassembly", binary_disassemblies),
    ("final linked equality binary raw disassembly", binary_raw_disassemblies),
    ("final linked equality binary nm symbol map", binary_nm_maps),
    ("final linked equality binary", linked_binaries),
  ):
    if len(paths) != 1:
      fail(errors, f"expected exactly one {role}; found {len(paths)}")
  if ("linux" in target or "windows-msvc" in target) and len(binary_link_maps) != 1:
    fail(errors, f"expected exactly one final linked equality binary linker map; found {len(binary_link_maps)}")
  if "apple-darwin" in target and len(binary_indirect_maps) != 1:
    fail(errors, f"expected exactly one final linked equality binary indirect symbol map; found {len(binary_indirect_maps)}")
  if "apple-darwin" in target and len(binary_ld64_maps) != 1:
    fail(errors, f"expected exactly one final linked equality binary ld64 map; found {len(binary_ld64_maps)}")
  for role, paths in (("equality pre-link object", equality_object_maps), ("final linked equality binary", binary_maps)):
    if len(paths) != 1:
      continue
    counts = symbol_counts(paths[0])
    missing = sorted(symbol for symbol in equality_symbols if counts.get(symbol) != 1)
    if missing:
      fail(errors, f"{role} missing or duplicating equality symbol(s): {', '.join(missing)}")

  heuristics = {}
  if heuristics_path.exists():
    try:
      heuristics = json.loads(heuristics_path.read_text())
    except json.JSONDecodeError as exc:
      fail(errors, f"invalid asm-heuristics JSON: {exc}")
    else:
      expected = {
        "schema_version": 2,
        "kind": "rscrypto.ct.asm-heuristics",
        "target": target,
        "profile": profile,
      }
      for key, value in expected.items():
        if heuristics.get(key) != value:
          fail(errors, f"asm-heuristics {key} expected {value!r}, got {heuristics.get(key)!r}")
      missing = heuristics.get("missing_symbols", [])
      if missing:
        fail(findings, f"asm-heuristics missing symbol(s): {', '.join(missing)}")
      if heuristics.get("unwaived_fail_count", 0) != 0:
        fail(findings, f"asm-heuristics has {heuristics.get('unwaived_fail_count')} unwaived failure finding(s)")
      if heuristics.get("needs_fix_count", 0) != 0:
        fail(findings, f"asm-heuristics has {heuristics.get('needs_fix_count')} finding(s) that need fixes")
      if heuristics.get("stale_waivers"):
        fail(findings, f"asm-heuristics has {len(heuristics['stale_waivers'])} stale waiver(s)")
      if heuristics.get("unclassified_count", 0) != 0:
        fail(findings, f"asm-heuristics has {heuristics.get('unclassified_count')} unclassified finding(s)")
      if heuristics.get("finding_count", 0) != (
        heuristics.get("needs_fix_count", 0)
        + heuristics.get("needs_binsec_count", 0)
        + heuristics.get("accepted_count", 0)
      ):
        fail(errors, "asm-heuristics disposition counts do not equal finding_count")
      summary = heuristics.get("symbol_summary", {})
      for symbol in sorted(expected_symbols):
        row = summary.get(symbol)
        if row is None:
          fail(errors, f"asm-heuristics missing summary for {symbol}")
        elif not row.get("present"):
          fail(errors, f"asm-heuristics symbol {symbol} not present")

      if provenance.get("reports"):
        report_hashes = {report.get("name"): report.get("sha256") for report in provenance.get("reports", [])}
        if report_hashes.get("asm-heuristics.json") != sha256_file(heuristics_path):
          fail(errors, "provenance asm-heuristics.json hash mismatch")
        if heuristics_summary_path.exists() and report_hashes.get("asm-heuristics.md") != sha256_file(
          heuristics_summary_path
        ):
          fail(errors, "provenance asm-heuristics.md hash mismatch")
      elif provenance:
        fail(errors, "provenance reports missing asm-heuristics.json")

  if evidence_path.exists():
    try:
      evidence = json.loads(evidence_path.read_text())
    except json.JSONDecodeError as exc:
      fail(errors, f"invalid evidence-index JSON: {exc}")
    else:
      expected = {
        "schema_version": 2,
        "kind": "rscrypto.ct.evidence-index",
        "crate": "rscrypto",
        "backend": "llvm",
        "target": target,
        "target_triple": target,
        "profile": profile,
      }
      for key, value in expected.items():
        if evidence.get(key) != value:
          fail(errors, f"evidence-index {key} expected {value!r}, got {evidence.get(key)!r}")
      if evidence.get("provenance") != "provenance.json":
        fail(errors, "evidence-index provenance must be provenance.json")
      if provenance_path.exists() and evidence.get("provenance_sha256") != sha256_file(provenance_path):
        fail(errors, "evidence-index provenance_sha256 mismatch")
      evidence_artifacts = {artifact.get("name"): artifact.get("sha256") for artifact in evidence.get("artifacts", [])}
      if hashes_path.exists() and evidence_artifacts != recorded_hashes(hashes_path):
        fail(errors, "evidence-index artifacts do not match artifact-hashes.txt")
      evidence_reports = {report.get("name"): report.get("sha256") for report in evidence.get("reports", [])}
      if heuristics_path.exists() and evidence_reports.get("asm-heuristics.json") != sha256_file(heuristics_path):
        fail(errors, "evidence-index asm-heuristics.json hash mismatch")
      if heuristics_summary_path.exists() and evidence_reports.get("asm-heuristics.md") != sha256_file(
        heuristics_summary_path
      ):
        fail(errors, "evidence-index asm-heuristics.md hash mismatch")

      primitive_ids = {primitive.get("id") for primitive in ct.get("primitive", [])}
      evidence_primitives = {primitive.get("id"): primitive for primitive in evidence.get("primitives", [])}
      missing_primitives = sorted(primitive_id for primitive_id in primitive_ids if primitive_id not in evidence_primitives)
      if missing_primitives:
        fail(errors, f"evidence-index missing primitive(s): {', '.join(missing_primitives)}")
      extra_primitives = sorted(primitive_id for primitive_id in evidence_primitives if primitive_id not in primitive_ids)
      if extra_primitives:
        fail(errors, f"evidence-index has unknown primitive(s): {', '.join(extra_primitives)}")

      for primitive in ct.get("primitive", []):
        primitive_id = primitive.get("id")
        evidence_primitive = evidence_primitives.get(primitive_id, {})
        expected_primitive_symbols = primitive.get("harness", {}).get("symbols", [])
        symbol_rows = evidence_primitive.get("harness", {}).get("symbols", [])
        symbol_by_name = {symbol.get("name"): symbol for symbol in symbol_rows}
        for symbol in expected_primitive_symbols:
          row = symbol_by_name.get(symbol)
          if row is None:
            fail(errors, f"evidence-index primitive {primitive_id} missing symbol {symbol}")
          elif not row.get("present"):
            fail(errors, f"evidence-index primitive {primitive_id} symbol {symbol} not present")
          elif not row.get("locations"):
            fail(errors, f"evidence-index primitive {primitive_id} symbol {symbol} has no locations")

      equality = ct.get("equality_evidence", {}).get("release_binary", {})
      equality_symbols = set(equality.get("owner_symbols", [])) | set(equality.get("public_len_symbols", []))
      equality_locations: dict[str, list[dict]] = {}
      for primitive in evidence.get("primitives", []):
        for row in primitive.get("harness", {}).get("symbols", []):
          name = row.get("name")
          if isinstance(name, str):
            equality_locations.setdefault(name, []).extend(row.get("locations", []))
      for symbol in equality_symbols:
        object_names = [str(row.get("object", "")) for row in equality_locations.get(symbol, [])]
        if sum(name.startswith("rscrypto_ct_evidence") and name.endswith((".o", ".obj")) for name in object_names) != 1:
          fail(errors, f"evidence-index lacks one equality pre-link location for {symbol}")
        final_object = "rscrypto-ct-evidence.exe.binary" if "windows" in target else "rscrypto-ct-evidence.binary"
        if sum(name == final_object for name in object_names) != 1:
          fail(errors, f"evidence-index lacks one final linked location for {symbol}")

      final_closure = heuristics.get("final_equality_call_closure", {})
      if set(final_closure.get("root_symbols", [])) != equality_symbols:
        fail(errors, "final equality call closure roots do not match ct.toml")
      if final_closure.get("missing_root_symbols"):
        fail(errors, "final equality call closure has missing roots")
      if final_closure.get("unresolved_internal_calls"):
        fail(errors, "final equality call closure has unresolved internal calls")
      terminal_call_sites = final_closure.get("terminal_call_sites")
      if not isinstance(terminal_call_sites, list):
        fail(errors, "final equality call closure lacks terminal call sites")
      else:
        terminal_call_locators = [row.get("locator") for row in terminal_call_sites if isinstance(row, dict)]
        if len(terminal_call_locators) != len(terminal_call_sites) or any(
          not isinstance(locator, str) or not locator for locator in terminal_call_locators
        ):
          fail(errors, "final equality call closure has an invalid terminal call site")
        elif len(set(terminal_call_locators)) != len(terminal_call_locators):
          fail(errors, "final equality call closure has duplicate terminal call sites")
      final_disassemblies = [
        row for row in provenance.get("artifacts", []) if row.get("kind") == "linked_binary_disassembly"
      ]
      if len(final_disassemblies) != 1:
        fail(errors, "provenance lacks exactly one final linked binary disassembly")
      else:
        final_disassembly = final_disassemblies[0]
        if final_closure.get("artifact") != final_disassembly.get("path") or final_closure.get(
          "artifact_sha256"
        ) != final_disassembly.get("sha256"):
          fail(errors, "final equality call closure is not bound to the linked binary disassembly")

      unmanifested = evidence.get("unmanifested_ct_symbols", [])
      if unmanifested:
        warn(warnings, f"evidence-index includes unmanifested ct_entry symbol(s): {', '.join(unmanifested)}")


def validate_dudect_source(root: Path, report: dict, errors: list[str]) -> None:
  if report.get("source") != bundle.source_identity(root):
    fail(errors, "dudect source identity mismatch; rebuild and rerun timing evidence")


def validate_dudect(root: Path, target: str, profile: str, ct: dict, errors: list[str], warnings: list[str]) -> None:
  report_path = root / "target" / "ct" / target / profile / "dudect" / "dudect-report.json"
  if not report_path.exists():
    fail(errors, f"dudect report missing: {report_path}")
    return

  try:
    report = json.loads(report_path.read_text())
  except json.JSONDecodeError as exc:
    fail(errors, f"invalid dudect report JSON: {exc}")
    return

  if report.get("smoke") is True:
    fail(errors, "dudect smoke evidence is insufficient for --require-dudect; run without --smoke")
    return

  expected = {
    "schema_version": 4,
    "kind": "rscrypto.ct.dudect",
    "crate": "rscrypto",
    "target": target,
    "target_triple": target,
    "profile": profile,
  }
  for key, value in expected.items():
    if report.get(key) != value:
      fail(errors, f"dudect {key} expected {value!r}, got {report.get(key)!r}")
  validate_dudect_source(root, report, errors)

  release_binary = ct.get("equality_evidence", {}).get("release_binary", {})
  for key, value in {
    "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
    "features": release_binary.get("features"),
    "default_features": release_binary.get("default_features"),
    "backend": release_binary.get("backend"),
  }.items():
    if report.get(key) != value:
      fail(errors, f"dudect {key} expected {value!r}, got {report.get(key)!r}")
  for key in ("crate_version", "linker", "linker_path", "linker_sha256", "linker_version"):
    if not isinstance(report.get(key), str) or not report.get(key):
      fail(errors, f"dudect {key} must be a non-empty string")

  provenance_path = root / "target" / "ct" / target / profile / "provenance.json"
  try:
    provenance = json.loads(provenance_path.read_text())
  except (OSError, json.JSONDecodeError) as exc:
    fail(errors, f"dudect cannot load lane provenance: {exc}")
    provenance = {}
  for key in (
    "configured_rustflags",
    "environment_rustflags",
    "effective_rustflags",
    "rustflags_source",
    "target_cpu",
    "target_features",
    "target_cfg_features",
  ):
    if report.get(key) != provenance.get(key):
      fail(errors, f"dudect {key} does not match lane provenance")
  if report.get("rustc_verbose") != provenance.get("tools", {}).get("rustc"):
    fail(errors, "dudect rustc does not match lane provenance")
  if report.get("cargo") != provenance.get("tools", {}).get("cargo"):
    fail(errors, "dudect cargo does not match lane provenance")
  dudect_manifest = root / "Cargo.toml"
  harness_manifest = root / "tools" / "ct-harness" / "Cargo.toml"
  dudect_lockfile = root / "Cargo.lock"
  for key, path in (
    ("dudect_manifest_sha256", dudect_manifest),
    ("harness_manifest_sha256", harness_manifest),
    ("dudect_lockfile_sha256", dudect_lockfile),
  ):
    if report.get(key) != sha256_file(path):
      fail(errors, f"dudect {key} mismatch")
  with (root / "Cargo.toml").open("rb") as source:
    expected_profile_settings = tomllib.load(source).get("profile", {}).get(profile, {})
  if report.get("profile_settings") != expected_profile_settings:
    fail(errors, "dudect profile settings do not match the library release manifest")

  if report.get("dudect_runner_sources") != dudect_runner_sources(root):
    fail(errors, "dudect runner source identity mismatch")
  dudect_dir = report_path.parent
  csv_path = Path(report.get("raw_csv", ""))
  if not csv_path.resolve().is_relative_to(dudect_dir.resolve()):
    fail(errors, "dudect raw CSV is outside its evidence directory")
    return
  raw_rows = {}
  try:
    raw_rows = raw_csv_rows(csv_path)
    if report.get("raw_csv_sha256") != sha256_file(csv_path):
      fail(errors, "dudect raw CSV identity mismatch")
  except (OSError, ValueError) as exc:
    fail(errors, f"invalid dudect raw CSV: {exc}")
  timing_artifacts = {
    field: Path(report.get(field, {}).get("path", ""))
    for field in ("binary", "binary_disassembly", "binary_symbols", "linker_command_log")
  }
  if any(not path.resolve().is_relative_to(dudect_dir.resolve()) for path in timing_artifacts.values()):
    fail(errors, "dudect shared artifact is outside its evidence directory")
    return
  for field, path in timing_artifacts.items():
    record = report.get(field, {})
    if not path.is_file():
      fail(errors, f"dudect {field} artifact missing: {path}")
    elif record.get("sha256") != sha256_file(path) or record.get("bytes") != path.stat().st_size:
      fail(errors, f"dudect {field} artifact identity mismatch")
  expected_owner_symbols = {
    f"ct_entry_owner_eq_{width}"
    for width in release_binary.get("formal_owner_widths", [])
  }
  if set(report.get("binary", {}).get("owner_symbols", [])) != expected_owner_symbols:
    fail(errors, "dudect binary owner symbol set must cover 16, 32, 48, and 64 bytes")
  call_sites = report.get("binary", {}).get("owner_call_sites", {})
  if set(call_sites) != expected_owner_symbols or any(
    isinstance(count, bool) or not isinstance(count, int) or count < 1 for count in call_sites.values()
  ):
    fail(errors, "dudect binary must call every owner equality symbol")
  if timing_artifacts["binary_symbols"].is_file():
    counts = symbol_counts(timing_artifacts["binary_symbols"])
    wrong = sorted(symbol for symbol in expected_owner_symbols if counts.get(symbol) != 1)
    if wrong:
      fail(errors, f"dudect binary missing or duplicating owner symbol(s): {', '.join(wrong)}")

  cases = report.get("cases")
  if not isinstance(cases, list) or not cases:
    fail(errors, "dudect report cases must be a non-empty list")
    return

  if set(raw_rows) != {case.get("name") for case in cases}:
    fail(errors, "dudect raw CSV cases do not match report")
  failure_count = report.get("failure_count")
  actual_failures = sum(1 for case in cases if case.get("status") != "pass")
  if failure_count != actual_failures:
    fail(errors, f"dudect failure_count expected {actual_failures}, got {failure_count!r}")
  if actual_failures:
    failed = ", ".join(case.get("name", "<unnamed>") for case in cases if case.get("status") != "pass")
    fail(errors, f"dudect detected timing leakage candidate(s): {failed}")

  threshold = report.get("threshold_abs_max_t")
  if not isinstance(threshold, (int, float)) or threshold <= 0:
    fail(errors, "dudect threshold_abs_max_t must be a positive number")

  for case in cases:
    name = case.get("name", "<unnamed>")
    for key in ("primitive", "left_class", "right_class", "seed", "requested_samples", "max_t", "abs_max_t", "max_tau"):
      if key not in case:
        fail(errors, f"dudect case {name} missing {key}")
    if case.get("abs_max_t", 0) > threshold:
      fail(errors, f"dudect case {name} abs_max_t exceeds threshold {threshold}")
    raw_csv = case.get("raw_csv", {})
    if raw_csv != raw_rows.get(name):
      fail(errors, f"dudect case {name} raw CSV counts do not match artifact")
    if not isinstance(raw_csv, dict) or raw_csv.get("row_count", 0) != case.get("requested_samples"):
      fail(errors, f"dudect case {name} raw CSV must contain every requested sample")
    elif any(raw_csv.get("labels", {}).get(label, 0) <= 0 for label in ("0", "1")):
      fail(errors, f"dudect case {name} raw CSV must contain both classes")


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--target", default=None, help="target triple to validate artifacts for")
  parser.add_argument("--profile", default="release", help="profile to validate artifacts for")
  parser.add_argument("--manifest-only", action="store_true", help="validate ct.toml only")
  parser.add_argument("--require-dudect", action="store_true", help="require a passing dudect report")
  parser.add_argument("--strict-coverage", action="store_true", help="require DudeCT and BINSEC manifest coverage for every claimed primitive/target")
  args = parser.parse_args()

  root = Path(__file__).resolve().parents[2]
  errors: list[str] = []
  warnings: list[str] = []

  target = args.target
  if target is None:
    verbose = subprocess.check_output(["rustc", "-vV"], text=True)
    target = next(line.split(":", 1)[1].strip() for line in verbose.splitlines() if line.startswith("host:"))

  ct = validate_manifest(root, target, errors, warnings)
  # Coverage gaps and asm findings fail the verdict of complete evidence; they are not missing evidence.
  findings: list[str] = []
  if args.strict_coverage:
    validate_strict_coverage(ct, findings, target)
  if not args.manifest_only:
    validate_artifacts(root, target, args.profile, ct, errors, warnings, findings)
    if args.require_dudect:
      validate_dudect(root, target, args.profile, ct, errors, warnings)

  for message in warnings:
    print(f"warning: {message}", file=sys.stderr)
  for message in errors:
    print(f"error: {message}", file=sys.stderr)
  for message in findings:
    print(f"finding: {message}", file=sys.stderr)

  if errors:
    return 1
  if findings:
    return FINDINGS_EXIT

  print("ct validation ok")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
