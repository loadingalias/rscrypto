#!/usr/bin/env -S uv run python
"""Run BINSEC/Rel checks for rscrypto CT kernels."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tomllib
from functools import lru_cache
from pathlib import Path

# Embedded Windows Python omits the script directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from provenance import resolved_rustflags, sha256_file, zig_executable
from manifest import binsec_kernel_targets, target_record
from library_harness import build_library_test

ROOT = Path(__file__).resolve().parents[2]
HARNESS_MANIFEST = ROOT / "tools" / "ct-binsec-harness" / "Cargo.toml"
HARNESS_BIN = "rscrypto-ct-binsec-harness"


LEAF_FEATURES = ["std", "full", "os-entropy", "portable-only"]


@lru_cache(maxsize=2)
def candidate_identity(lib_test: bool = False) -> dict[str, object]:
  with (ROOT / "Cargo.toml").open("rb") as source:
    crate = tomllib.load(source)
  with HARNESS_MANIFEST.open("rb") as source:
    harness = tomllib.load(source)
  with (ROOT / "tools" / "Cargo.toml").open("rb") as source:
    profiles = tomllib.load(source)["profile"]
  dependency = harness["dependencies"]["rscrypto"]
  manifest = ROOT / "Cargo.toml" if lib_test else HARNESS_MANIFEST
  lockfile = ROOT / "Cargo.lock" if lib_test else ROOT / "tools" / "Cargo.lock"
  if lib_test:
    profiles = crate["profile"]
  settings = {**profiles["release"], **{k: v for k, v in profiles["binsec"].items() if k != "inherits"}}
  if lib_test:
    settings["panic"] = "unwind"  # Cargo links the library test harness with unwinding.
  rustc_verbose = run(["rustc", "-vV"]).stdout.strip()
  status = run(["git", "status", "--short", "--untracked-files=all"]).stdout.splitlines()
  return {
    "crate_version": crate["package"]["version"],
    "git_commit": run(["git", "rev-parse", "HEAD"]).stdout.strip(),
    "git_dirty": bool(status),
    "git_status": status,
    "ct_manifest_sha256": sha256_file(ROOT / "ct.toml"),
    "harness_manifest_sha256": sha256_file(manifest),
    "harness_lockfile_sha256": sha256_file(lockfile),
    "rustc_verbose": rustc_verbose,
    "cargo": run(["cargo", "-V"]).stdout.strip(),
    "harness": "lib-test" if lib_test else "public",
    "features": LEAF_FEATURES if lib_test else dependency["features"],
    "default_features": dependency.get("default-features", True),
    # The `binsec` Cargo profile: the release settings with its own overrides.
    "profile_settings": settings,
  }


def run(
  cmd: list[str],
  *,
  cwd: Path = ROOT,
  capture: bool = True,
  timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
  try:
    return subprocess.run(
      cmd,
      cwd=cwd,
      text=True,
      stdout=subprocess.PIPE if capture else None,
      stderr=subprocess.PIPE if capture else None,
      check=False,
      timeout=timeout,
    )
  except subprocess.TimeoutExpired as exc:
    stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode(errors="replace")
    stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode(errors="replace")
    stderr += f"\ncommand timed out after {timeout} seconds\n"
    return subprocess.CompletedProcess(cmd, 124, stdout, stderr)


def cargo_target_env_name(target: str, suffix: str) -> str:
  return f"CARGO_TARGET_{target.upper().replace('-', '_')}_{suffix}"


def rustc_host() -> str:
  result = run(["rustc", "-vV"])
  if result.returncode != 0:
    raise SystemExit(result.stderr)
  for line in result.stdout.splitlines():
    if line.startswith("host:"):
      return line.split(":", 1)[1].strip()
  raise SystemExit("could not determine rustc host target")


def load_manifest() -> dict:
  with (ROOT / "ct.toml").open("rb") as fh:
    return tomllib.load(fh)


def find_binsec() -> str | None:
  found = shutil.which("binsec")
  if found is not None:
    return found
  home = Path.home()
  for candidate in sorted((home / ".opam").glob("*/bin/binsec")):
    if candidate.is_file() and os.access(candidate, os.X_OK):
      return str(candidate)
  return None


def target_binsec_policy(ct: dict, target: str) -> str:
  row = target_record(ct, target)
  if row is None:
    return "unsupported"
  return str(row.get("binsec", "unsupported"))


def kernels(ct: dict, kernel_filter: str | None, target: str) -> list[dict]:
  rows = ct.get("binsec_kernel", [])
  rows = [row for row in rows if not row.get("targets") or target in binsec_kernel_targets(ct, row)]
  if kernel_filter is not None:
    rows = [row for row in rows if row.get("id") == kernel_filter or row.get("symbol") == kernel_filter]
  return rows


def target_is_claimed(ct: dict, target: str) -> bool:
  for row in ct.get("target", []):
    if row.get("name") == target:
      return row.get("claim") in {"ct-intended", "ct-claimed"}
  return False


def llvm_tool(name: str) -> str:
  env_name = name.upper().replace("-", "_")
  override = os.environ.get(env_name)
  if override:
    return override

  sysroot = run(["rustc", "--print", "sysroot"]).stdout.strip()
  host = rustc_host()
  candidate = Path(sysroot) / "lib" / "rustlib" / host / "bin" / name
  if candidate.exists():
    return str(candidate)
  if Path(str(candidate) + ".exe").exists():
    return str(candidate) + ".exe"
  return name


def configure_cross_linker(env: dict[str, str], target: str) -> None:
  host = rustc_host()
  if "linux" not in target:
    return

  linker_env = cargo_target_env_name(target, "LINKER")
  if env.get(linker_env):
    return

  host_arch = host.split("-", 1)[0]
  target_arch = target.split("-", 1)[0]
  if target.endswith("-linux-musl") and host_arch == target_arch:
    musl = shutil.which("musl-gcc")
    if musl is not None:
      env[linker_env] = musl
      return

  if "linux" in host:
    return

  wrapper = ROOT / "scripts" / "ct" / "zig-cc.sh"
  if not wrapper.exists() or zig_executable(ROOT) is None:
    return

  env[linker_env] = str(wrapper)
  env.setdefault("ZIG_CC_TARGET", target)


def default_target_rustflags(target: str) -> list[str]:
  if target.startswith("x86_64-"):
    return ["-C", "target-cpu=x86-64"]
  if target.startswith("aarch64-"):
    return ["-C", "target-cpu=generic"]
  if target.startswith("powerpc64le-"):
    return ["-C", "target-feature=+altivec,+vsx,+power8-vector"]
  if target.startswith("s390x-") or target.startswith("riscv"):
    return ["-C", "target-cpu=generic"]
  return []


def binsec_proof_rustflags(target: str) -> list[str]:
  if target.endswith("-unknown-linux-gnu"):
    return ["-C", "relocation-model=static", "-C", "link-arg=-no-pie"]
  return []


def elf_type(binary: Path) -> str | None:
  try:
    header = binary.read_bytes()[:18]
  except OSError:
    return None
  if len(header) < 18 or header[:4] != b"\x7fELF":
    return None
  byteorder = "little" if header[5] == 1 else "big" if header[5] == 2 else None
  if byteorder is None:
    return None
  value = int.from_bytes(header[16:18], byteorder)
  names = {
    1: "relocatable",
    2: "exec",
    3: "dyn",
    4: "core",
  }
  return names.get(value, f"unknown-{value}")


def build_harness(target: str, profile: str, rustflags: list[str]) -> tuple[Path, list[str]]:
  if profile != "release":
    raise SystemExit("only --profile release is supported for BINSEC today")

  target_dir = ROOT / "target" / "ct-binsec-build"
  cmd = [
    "cargo",
    "build",
    "--locked",
    "--manifest-path",
    str(HARNESS_MANIFEST),
    "--target-dir",
    str(target_dir),
    "--target",
    target,
    "--profile",
    "binsec",
  ]
  proof_flags = list(rustflags) if rustflags else default_target_rustflags(target)
  proof_flags.extend(binsec_proof_rustflags(target))
  effective_rustflags = [*resolved_rustflags(ROOT, target)[2], *proof_flags]
  env = {**os.environ, "CARGO_ENCODED_RUSTFLAGS": "\x1f".join(effective_rustflags)}
  configure_cross_linker(env, target)
  result = subprocess.run(cmd, cwd=ROOT, env=env, text=True, check=False)
  if result.returncode != 0:
    raise SystemExit(result.returncode)

  suffix = ".exe" if "windows" in target else ""
  binary = target_dir / target / "binsec" / f"{HARNESS_BIN}{suffix}"
  if not binary.exists():
    raise SystemExit(f"BINSEC harness binary missing: {binary}")
  return binary, effective_rustflags


@lru_cache(maxsize=None)
def build_library_tests(target: str, rustflags: tuple[str, ...]) -> tuple[Path, list[str]]:
  """Build the private proof roots in their owning modules and retain their C symbols."""
  target_dir = ROOT / "target" / "ct-binsec-build"
  target_dir.mkdir(parents=True, exist_ok=True)
  flags = [*resolved_rustflags(ROOT, target)[2], *(rustflags or default_target_rustflags(target))]
  proof_flags = binsec_proof_rustflags(target)
  memory = HARNESS_MANIFEST.parent / "src" / "memory.rs"
  inputs = (sha256_file(memory), target, flags + proof_flags, run(["rustc", "-vV"]).stdout)
  identity = hashlib.sha256(repr(inputs).encode()).hexdigest()
  obj = target_dir / f"memory-{identity}.o"
  if not obj.exists():
    result = run(["rustc", "--edition=2024", "--crate-type=lib", "--target", target, *flags, *proof_flags, "-C", "opt-level=3",
                  "--emit", f"obj={obj}", str(memory)])
    if result.returncode:
      raise SystemExit(result.stderr)
  proof_flags.extend(["-C", f"link-arg={obj}"])
  symbols = {row["symbol"] for row in kernels(load_manifest(), None, target) if row.get("harness") == "lib-test"}
  for symbol in sorted(symbols):
    proof_flags.extend(["-C", f"link-arg=-Wl,-u,{symbol}"])
  env = os.environ.copy()
  env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags)
  configure_cross_linker(env, target)
  binary = build_library_test(target, target_dir, "binsec", LEAF_FEATURES, proof_flags, env)
  return binary, flags + proof_flags


def symbol_names(binary: Path) -> set[str]:
  nm = llvm_tool("llvm-nm")
  result = run([nm, "--defined-only", str(binary)])
  if result.returncode != 0:
    return set()
  names: set[str] = set()
  for line in result.stdout.splitlines():
    parts = line.split()
    if parts:
      names.add(parts[-1])
  return names


def resolve_symbol(names: set[str], symbol: str) -> str | None:
  if symbol in names:
    return symbol
  prefixed = f"_{symbol}"
  if prefixed in names:
    return prefixed
  return None


def disassemble(binary: Path, out: Path) -> None:
  objdump = llvm_tool("llvm-objdump")
  result = run([objdump, "--disassemble", "--reloc", "--demangle", str(binary)])
  if result.returncode != 0:
    out.write_text(result.stdout + result.stderr)
    raise SystemExit(f"llvm-objdump failed for {binary}")
  out.write_text(result.stdout)


def elf_sections(binary: Path) -> set[str]:
  objdump = llvm_tool("llvm-objdump")
  result = run([objdump, "--section-headers", str(binary)])
  if result.returncode != 0:
    return set()
  names: set[str] = set()
  for line in result.stdout.splitlines():
    parts = line.split()
    if len(parts) >= 2 and parts[0].isdigit():
      names.add(parts[1])
  return names


def binsec_load_sections(binary: Path) -> list[str]:
  available = elf_sections(binary)
  preferred = [".text", ".rodata", ".data.rel.ro", ".got", ".got.plt", ".data", ".bss"]
  selected = [section for section in preferred if section in available]
  return selected or [".text", ".rodata", ".data", ".bss"]


# The byte that compiler-rt's AArch64 outline atomics read: 1 runs one LSE instruction, 0 an LL/SC loop.
# Before `main`, the `.init_array` constructor `init_have_lse_atomics` sets it from HWCAP_ATOMICS.
LSE_ATOMICS_FLAG = "__aarch64_have_lse_atomics"


def binsec_script(
  kernel: dict, *, start_symbol: str, done_symbol: str, load_sections: list[str], symbols: set[str]
) -> str:
  # BINSEC starts at the leaf, so it skips that constructor, and the file gives 0. unisim 0.0.14 has
  # no semantics for exclusive monitors, so it cannot run the LL/SC loop. Set the byte as on a FEAT_LSE
  # host, after the load of `.bss` (BINSEC runs declarations in order). Then each helper runs its real
  # LSE instruction. The two paths do the same read-modify-write on the same address. The LL/SC
  # compare-and-swap branches on the loaded value. unisim models the LSE `cas` with the same branch, so
  # checkct analyzes the compare. Only the `stxr` retry is not analyzed. It depends on the exclusive
  # monitor, not on data.
  startup = [f"@[<{LSE_ATOMICS_FLAG}>, 1] := 1"] if LSE_ATOMICS_FLAG in symbols else []

  secret_lines = []
  for secret in kernel.get("secrets", []):
    if secret.get("kind") == "global":
      secret_lines.append(f"secret global {secret['name']}")

  public_lines = []
  if "CT_BINSEC_LINUX_HWCAPS" in symbols:
    # The loader supplies the public capability words. The caller can enter with either PSTATE.DIT value.
    # UNISIM 0.0.14 cannot decode the three DIT instructions in DataIndependentTiming.
    # MRS returns PSTATE.DIT in bit 24 of X8. Each MSR immediate writes only the one-bit state.
    public_lines.extend([
      "public global CT_BINSEC_LINUX_HWCAPS",
      "pstate_dit<1> := nondet",
      "replace opcode a8 42 3b d5 by x8 := (uext64 pstate_dit) lsl 24; end",
      "replace opcode 5f 41 03 d5 by pstate_dit := 1; end",
      "replace opcode 5f 40 03 d5 by pstate_dit := 0; end",
    ])
  for public in kernel.get("public", []):
    if public.get("kind") == "global":
      public_lines.append(f"public global {public['name']}")

  assumptions = [f"assume {assumption}" for assumption in kernel.get("assumptions", [])]
  body = [
    f"load sections {', '.join(load_sections)} from file",
    *startup,
    f"starting from <{start_symbol}>",
    "with concrete stack pointer",
    *secret_lines,
    *public_lines,
    *assumptions,
    f"halt at <{done_symbol}>",
    "explore all",
    "",
  ]
  return "\n".join(body)


def parse_status(stdout: str, returncode: int) -> tuple[str, str]:
  lowered = stdout.lower()
  if returncode != 0:
    if "native bitwuzla binding is required" in lowered or "solver" in lowered:
      return "unknown", "binsec SMT solver unavailable"
    if "can not resolve decoder" in lowered:
      return "unknown", "binsec decoder unavailable for target"
    return "unknown", "binsec exited nonzero"
  if "[checkct:result] program status is : secure" in lowered:
    return "secure", "binsec reported secure"
  if "[checkct:result] program status is : insecure" in lowered:
    return "insecure", "binsec reported insecure"
  if "[checkct:result] program status is : unknown" in lowered:
    if "smt-timeout" in lowered or "solver timeout" in lowered:
      return "unknown", "binsec exploration incomplete: SMT solver timeout"
    if "exploration is incomplete" in lowered:
      return "unknown", "binsec exploration incomplete"
    return "unknown", "binsec reported unknown"
  return "unknown", "binsec did not emit a recognized checkct result"


def write_report(
  path: Path,
  *,
  kernel: dict,
  target: str,
  profile: str,
  status: str,
  reason: str,
  artifacts: dict[str, str],
  binsec_version: str | None,
  binsec_sha256: str | None,
  timeout_seconds: int | None,
  smt_timeout_seconds: int | None,
  smt_solver: str | None,
  rustflags: list[str] | None = None,
  harness_elf_type: str | None = None,
  load_sections: list[str] | None = None,
) -> None:
  report = {
    "schema_version": 1,
    "kind": "rscrypto.ct.binsec",
    "crate": "rscrypto",
    **candidate_identity(kernel.get("harness") == "lib-test"),
    "backend": "llvm",
    "target": target,
    "target_triple": target,
    "profile": profile,
    "kernel": kernel.get("id"),
    "primitive": kernel.get("primitive"),
    "symbol": kernel.get("symbol"),
    "required": bool(kernel.get("required", False)),
    "status": status,
    "reason": reason,
    "timeout_seconds": timeout_seconds,
    "smt_timeout_seconds": smt_timeout_seconds,
    "smt_solver": smt_solver,
    "rustflags": rustflags or [],
    "harness_elf_type": harness_elf_type,
    "load_sections": load_sections or [],
    "sse_depth": kernel.get("sse_depth"),
    "binsec_version": binsec_version,
    "binsec_sha256": binsec_sha256,
    "artifacts": artifacts,
  }
  path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--target", default=None, help="target triple")
  parser.add_argument("--profile", default="release", help="build profile")
  parser.add_argument("--kernel", default=None, help="kernel id or symbol to run")
  parser.add_argument("--timeout", default="120", help="BINSEC timeout in seconds")
  parser.add_argument("--smt-timeout", default=None, help="SMT solver timeout in seconds; defaults to --timeout")
  parser.add_argument(
    "--smt-solver",
    default=os.environ.get("BINSEC_SMT_SOLVER", "bitwuzla:builtin"),
    help="BINSEC SMT solver backend; default: BINSEC_SMT_SOLVER or bitwuzla:builtin",
  )
  parser.add_argument(
    "--allow-missing-binsec",
    action="store_true",
    help="write blocked reports instead of failing when binsec is absent",
  )
  args = parser.parse_args()

  target = args.target or rustc_host()
  profile = args.profile
  ct = load_manifest()
  selected = kernels(ct, args.kernel, target)
  if args.kernel is not None and not selected:
    parser.error(f"no BINSEC kernel matches {args.kernel!r} for target {target}")
  if target_binsec_policy(ct, target) != "required":
    print(f"BINSEC is not required for {target} by ct.toml policy")
    return 0

  out_root = ROOT / "target" / "ct" / target / profile / "binsec"
  if not selected:
    if args.kernel is None and target_is_claimed(ct, target):
      print(f"no BINSEC kernels selected for claimed target {target}", file=sys.stderr)
      return 1
    print(f"no BINSEC kernels selected for {target}")
    return 0

  binsec = find_binsec()
  binsec_version = None
  binsec_sha256 = None
  if binsec is not None:
    version = run([binsec, "-version"])
    binsec_version = (version.stdout or version.stderr).strip() or None
    binsec_sha256 = sha256_file(Path(binsec).resolve())

  if binsec is None and not args.allow_missing_binsec:
    print(
      "binsec not found; install BINSEC/Rel or pass --allow-missing-binsec to emit blocked reports",
      file=sys.stderr,
    )
    return 2

  if args.kernel is None and out_root.exists():
    shutil.rmtree(out_root)
  out_root.mkdir(parents=True, exist_ok=True)

  failures = 0
  for kernel in selected:
    kernel_id = kernel["id"]
    out_dir = out_root / kernel_id.replace("/", "_").replace(":", "_")
    if out_dir.exists():
      shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    report_path = out_dir / "binsec-report.json"
    artifacts: dict[str, str] = {}

    if binsec is None:
      write_report(
        report_path,
        kernel=kernel,
        target=target,
        profile=profile,
        status="blocked",
        reason="binsec not found",
        artifacts=artifacts,
        binsec_version=binsec_version,
        binsec_sha256=binsec_sha256,
        timeout_seconds=None,
        smt_timeout_seconds=None,
        smt_solver=args.smt_solver,
        rustflags=[],
        harness_elf_type=None,
        load_sections=[],
      )
      continue

    rustflags = [str(flag) for flag in kernel.get("rustflags", [])]
    kernel_timeout = int(kernel.get("timeout", args.timeout))
    kernel_smt_timeout = int(kernel.get("smt_timeout", args.smt_timeout if args.smt_timeout is not None else kernel_timeout))
    if kernel.get("harness") == "lib-test":
      binary, effective_rustflags = build_library_tests(target, tuple(rustflags))
    else:
      binary, effective_rustflags = build_harness(target, profile, rustflags)
    harness_elf_type = elf_type(binary)
    names = symbol_names(binary)

    assert binary is not None
    start_symbol = resolve_symbol(names, kernel["symbol"])
    done_symbol = resolve_symbol(names, "ct_binsec_done")
    if start_symbol is None:
      write_report(
        report_path,
        kernel=kernel,
        target=target,
        profile=profile,
        status="unknown",
        reason=f"missing symbol {kernel['symbol']}",
        artifacts=artifacts,
        binsec_version=binsec_version,
        binsec_sha256=binsec_sha256,
        timeout_seconds=kernel_timeout,
        smt_timeout_seconds=kernel_smt_timeout,
        smt_solver=args.smt_solver,
        rustflags=effective_rustflags,
        harness_elf_type=harness_elf_type,
        load_sections=[],
      )
      failures += 1
      continue
    if done_symbol is None:
      write_report(
        report_path,
        kernel=kernel,
        target=target,
        profile=profile,
        status="unknown",
        reason="missing symbol ct_binsec_done",
        artifacts=artifacts,
        binsec_version=binsec_version,
        binsec_sha256=binsec_sha256,
        timeout_seconds=kernel_timeout,
        smt_timeout_seconds=kernel_smt_timeout,
        smt_solver=args.smt_solver,
        rustflags=effective_rustflags,
        harness_elf_type=harness_elf_type,
        load_sections=[],
      )
      failures += 1
      continue
    if target.endswith("-unknown-linux-gnu") and harness_elf_type == "dyn":
      write_report(
        report_path,
        kernel=kernel,
        target=target,
        profile=profile,
        status="unknown",
        reason="BINSEC harness is PIE; static ELF proof binary required",
        artifacts=artifacts,
        binsec_version=binsec_version,
        binsec_sha256=binsec_sha256,
        timeout_seconds=kernel_timeout,
        smt_timeout_seconds=kernel_smt_timeout,
        smt_solver=args.smt_solver,
        rustflags=effective_rustflags,
        harness_elf_type=harness_elf_type,
        load_sections=[],
      )
      failures += 1
      continue

    driver = out_dir / "driver.elf"
    shutil.copy2(binary, driver)
    artifacts["driver.elf"] = sha256_file(driver)
    load_sections = binsec_load_sections(driver)

    disasm = out_dir / "driver.disasm"
    disassemble(driver, disasm)
    artifacts["driver.disasm"] = sha256_file(disasm)

    cfg = out_dir / "checkct.cfg"
    cfg.write_text(
      binsec_script(
        kernel, start_symbol=start_symbol, done_symbol=done_symbol, load_sections=load_sections, symbols=names
      )
    )
    artifacts["checkct.cfg"] = sha256_file(cfg)

    stats = out_dir / "binsec-stats.toml"
    log = out_dir / "binsec.log"
    binsec_cmd = [
      binsec,
      "-sse",
      "-checkct",
      "-sse-script",
      str(cfg),
      "-checkct-stats-file",
      str(stats),
      "-smt-solver",
      str(args.smt_solver),
      "-smt-timeout",
      str(kernel_smt_timeout),
      "-sse-timeout",
      str(kernel_timeout),
    ]
    if kernel.get("sse_depth") is not None:
      binsec_cmd.extend(["-sse-depth", str(kernel["sse_depth"])])
    binsec_cmd.append(str(driver))
    result = run(binsec_cmd, timeout=kernel_timeout + 60)
    log.write_text(result.stdout + result.stderr)
    artifacts["binsec.log"] = sha256_file(log)
    if stats.exists():
      artifacts["binsec-stats.toml"] = sha256_file(stats)

    status, reason = parse_status(result.stdout + result.stderr, result.returncode)
    write_report(
      report_path,
      kernel=kernel,
      target=target,
      profile=profile,
      status=status,
      reason=reason,
      artifacts=artifacts,
      binsec_version=binsec_version,
      binsec_sha256=binsec_sha256,
      timeout_seconds=kernel_timeout,
      smt_timeout_seconds=kernel_smt_timeout,
      smt_solver=args.smt_solver,
      rustflags=effective_rustflags,
      harness_elf_type=harness_elf_type,
      load_sections=load_sections,
    )
    if status != "secure" and kernel.get("required", False):
      failures += 1

  print(f"BINSEC artifacts written to {out_root}")
  return 1 if failures else 0


if __name__ == "__main__":
  raise SystemExit(main())
