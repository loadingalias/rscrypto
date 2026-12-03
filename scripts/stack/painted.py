#!/usr/bin/env -S uv run python
"""Measure native stack use on painted, guarded private stacks.

`edges` measures the declared libc edges of the whole-call stack review on the
running Linux GNU host and derives their allowances. `worker` measures the
provider TLS worker's high-water mark for every scenario of
`tools/stack-paint`, one fresh process each. Both build the tool with the
shipping release profile unless `--binary-dir` names prebuilt binaries; the
worker also builds in Cargo's default debug profile with `--debug`.
`judge` checks the saved reports of every target after all of them have
measured: each release worker against its committed budget, each debug worker
against the debug cap, and each expected report for presence. It writes the edge allowances of the same run for
`frames.py --allowances`, so no allowance is committed. `library` checks the frame of every function of a debug
build of the whole library against the debug frame cap, for each Linux target of `frames.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from frames import ARCHES, run

ROOT = Path(__file__).resolve().parents[2]
CRATE = ROOT / "tools" / "stack-paint"
EDGES_BINARY = "rscrypto-stack-edges"
WORKER_BINARY = "rscrypto-stack-worker"
# The libc imports at which `frames.py --whole-calls` stops its owned bounds.
DECLARED_EDGES = ("calloc", "malloc", "free", "memcpy", "memmove", "memset", "memcmp", "bcmp", "getauxval",
                  "getpid", "mmap", "madvise")
STACK_CAP = 8 * 1024 * 1024
# The most stack that a debug-build TLS worker scenario may use: a small part of the 2 MiB that a Tokio worker or a
# std thread has, so that an application's own frames fit beside it.
DEBUG_STACK_CAP = 256 * 1024
# The largest frame that one rscrypto or rscrypto-rustls function of a debug build may need. A function that inlines
# many helpers, or copies a large value by value, needs far more stack without optimization.
DEBUG_FRAME_CAP = 64 * 1024
# The functions whose debug frame may exceed the cap because they hold a stack buffer by design, by demangled path,
# with the largest frame that each may need: the BLAKE3 reader's 64 KiB window and 64-byte end-of-input probe, which
# keep inputs up to 64 KiB off the heap, plus 4 KiB for the rest of its frame. A second copy of the buffer fails.
DEBUG_FRAME_BUFFERS = {"rscrypto::hashes::crypto::blake3::io::read_into_with_hint": 64 * 1024 + 64 + 4 * 1024}
# Crate names as Rust v0 mangling writes them. A symbol of either crate, or a generic instantiated with one of their
# types, is code that the crates own.
OWNED_CRATES = (b"8rscrypto", b"15rscrypto_rustls")


def uleb128(data: bytes, offset: int) -> tuple[int, int]:
  value = shift = 0
  while True:
    byte = data[offset]
    offset += 1
    value |= (byte & 0x7f) << shift
    if byte < 0x80:
      return value, offset
    shift += 7


def elf_frames(binary: Path) -> dict[str, int] | None:
  """Frame sizes of the owned functions of a 64-bit ELF binary, from its `.stack_sizes` records.

  Returns None for any other format: only ELF has the records. An ELF binary without them raises, because the debug
  build always emits them.
  """
  data = binary.read_bytes()
  if data[:4] != b"\x7fELF" or data[4] != 2:
    return None
  endian = "<" if data[5] == 1 else ">"
  section_offset, = struct.unpack_from(endian + "Q", data, 0x28)
  entry_size, count, names_index = struct.unpack_from(endian + "HHH", data, 0x3a)
  sections = [struct.unpack_from(endian + "IIQQQQIIQQ", data, section_offset + index * entry_size)
              for index in range(count)]
  names = sections[names_index]

  def name(table: tuple, offset: int) -> bytes:
    start = table[4] + offset
    return data[start:data.index(b"\0", start)]

  by_name = {name(names, section[0]): section for section in sections}
  if b".stack_sizes" not in by_name:
    raise SystemExit(f"{binary} has no .stack_sizes records; build it with -Z emit-stack-sizes")
  symbol_table = by_name[b".symtab"]
  strings = sections[symbol_table[6]]
  functions = {}
  for offset in range(symbol_table[4], symbol_table[4] + symbol_table[5], symbol_table[9]):
    name_offset, info, _, _, value, _ = struct.unpack_from(endian + "IBBHQQ", data, offset)
    if info & 0xf == 2:  # STT_FUNC
      functions.setdefault(value, name(strings, name_offset))
  records = by_name[b".stack_sizes"]
  frames = {}
  offset, end = records[4], records[4] + records[5]
  while offset < end:
    address, = struct.unpack_from(endian + "Q", data, offset)
    size, offset = uleb128(data, offset + 8)
    symbol = functions.get(address)
    if symbol is not None and any(crate in symbol for crate in OWNED_CRATES):
      frames[symbol.decode()] = max(size, frames.get(symbol.decode(), 0))
  return frames
def library_frames(target: str, portable: bool) -> dict[str, int]:
  """Frame sizes of every function of a debug build of the library with all features, by demangled name.

  The records come from the library's own object code, so no link drops a function. Generic code that only a
  dependent crate instantiates is not in it.
  """
  environment = dict(os.environ)
  environment.pop("RUSTFLAGS", None)
  environment["CARGO_ENCODED_RUSTFLAGS"] = "-Zemit-stack-sizes"
  features = "full,os-entropy" + (",portable-only" if portable else "")
  command = ["cargo", "build", "--locked", "--profile", "dev", "--package", "rscrypto", "--lib", "--features", features,
             "--target", target, "--target-dir", str(ROOT / "target" / "stack-paint" / "library"),
             "--message-format", "json-render-diagnostics"]
  messages = subprocess.run(command, check=True, cwd=ROOT, env=environment, stdout=subprocess.PIPE, text=True).stdout
  library = next(name for line in messages.splitlines()
                 if (message := json.loads(line)).get("reason") == "compiler-artifact"
                 and message["target"]["name"] == "rscrypto"
                 for name in message["filenames"] if name.endswith(".rlib"))
  return parse_stack_sizes(run("llvm-readobj", "--stack-sizes", "--demangle", library))


def parse_stack_sizes(records: str) -> dict[str, int]:
  """The largest frame of each function in `llvm-readobj --stack-sizes --demangle` output."""
  frames: dict[str, int] = {}
  for function, size in re.findall(r"Functions: \[(.*)\]\n\s*Size: (\w+)", records):
    frames[function] = max(int(size, 0), frames.get(function, 0))
  return frames


def check_library(frames: dict[str, int]) -> list[str]:
  """Each function above the debug frame cap, or above its declared stack buffer."""
  problems = []
  for function, size in sorted(frames.items()):
    path = function.partition("::<")[0]
    cap = DEBUG_FRAME_BUFFERS.get(path, DEBUG_FRAME_CAP)
    if size > cap:
      problems.append(f"{function} needs a {size} B frame; debug frame cap {cap} B")
  return problems


EDGES_KIND = "rscrypto.stack.libc-edges"
WORKER_KIND = "rscrypto.stack.tls-worker"
DEFAULT_WORKER_BUDGETS = ROOT / ".config" / "stack-worker-budgets.json"


def host_target() -> str:
  return subprocess.run(["rustc", "--print", "host-tuple"], check=True, capture_output=True, text=True).stdout.strip()


def executable(name: str) -> str:
  return f"{name}.exe" if platform.system() == "Windows" else name


def configuration_name(portable: bool, debug: bool) -> str:
  """`native` or `portable`, with `-debug` for the debug build: the report and budget key."""
  return ("portable" if portable else "native") + ("-debug" if debug else "")


def build_command(target: str, portable: bool, debug: bool, directory: Path) -> list[str]:
  """Build the tool as shipped, or in Cargo's default `dev` profile, which a downstream debug build uses.

  The debug build keeps its full debug information in code generation, which can enlarge unoptimized frames, and
  strips it only from the linked binary, which changes no code. On ELF targets it also emits `.stack_sizes`, a
  non-allocated section of frame records.
  """
  profile = ["--profile", "dev", "--config", 'profile.dev.strip="debuginfo"'] if debug else ["--profile", "release-symbols"]
  if debug and "-linux-" in target:
    profile += ["--config", f'target.{target}.rustflags=["-Zemit-stack-sizes"]']
  command = ["cargo", "build", "--locked", *profile, "--manifest-path", str(CRATE / "Cargo.toml"), "--target", target,
             "--target-dir", str(directory)]
  return command + (["--features", "portable-only"] if portable else [])


def output_directory(directory: Path, target: str, debug: bool) -> Path:
  return directory / target / ("debug" if debug else "release-symbols")


def build(target: str, portable: bool, debug: bool) -> Path:
  directory = ROOT / "target" / "stack-paint" / configuration_name(portable, debug)
  environment = dict(os.environ)
  # The shipping configuration: no target CPU or other code generation flags.
  environment.pop("RUSTFLAGS", None)
  environment.pop("CARGO_ENCODED_RUSTFLAGS", None)
  subprocess.run(build_command(target, portable, debug, directory), check=True, cwd=ROOT, env=environment)
  return output_directory(directory, target, debug)


def sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: str) -> str:
  try:
    return Path(path).read_text(errors="replace")
  except OSError:
    return ""


def command_output(command: list[str], environment: dict[str, str] | None = None) -> str:
  try:
    return subprocess.run(command, capture_output=True, text=True, check=False, env=environment).stdout.strip()
  except OSError:
    return ""


def cpu_identity() -> str:
  """The processor as /proc/cpuinfo names it; IFUNC selection depends on it."""
  fields = {}
  for line in read("/proc/cpuinfo").splitlines():
    key, _, value = line.partition(":")
    key = key.strip()
    if key and key not in fields and value.strip():
      fields[key] = value.strip()
  for keys in (("model name",), ("cpu", "revision"), ("CPU implementer", "CPU part", "CPU variant"),
               ("uarch", "isa"), ("machine",), ("vendor_id",)):
    if all(key in fields for key in keys):
      return ", ".join(f"{key} {fields[key]}" for key in keys)
  if platform.system() == "Darwin":
    return command_output(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.machine()
  return platform.processor() or platform.machine()


def host_identity() -> dict[str, object]:
  release = {}
  for line in read("/etc/os-release").splitlines():
    key, _, value = line.partition("=")
    release[key] = value.strip().strip('"')
  auxv = command_output(["/bin/true"], {**os.environ, "LD_SHOW_AUXV": "1"}) if Path("/bin/true").exists() else ""
  hwcaps = [line for line in auxv.splitlines() if line.startswith(("AT_HWCAP", "AT_PLATFORM", "AT_BASE_PLATFORM"))]
  return {
    "os": release.get("PRETTY_NAME", platform.platform()),
    "kernel": platform.release(),
    "machine": platform.machine(),
    "cpu": cpu_identity(),
    "hwcaps": hwcaps,
    "libc6_package": command_output(["dpkg-query", "-W", "-f", "${Version}", "libc6"]) or None,
  }


ALLOWANCE_RULE = ("Measured depth below the entry stack pointer, rounded up to 16 bytes, plus the ABI red zone below "
                  "the deepest frame, then 12.5% more, rounded up to 64 bytes; paths the scenarios did not reach "
                  "are not covered.")


def allowance(measured: int, red_zone: int) -> int:
  """The committed allowance for a measured depth.

  The measured depth, rounded up to 16 bytes, plus the ABI red zone below the
  deepest frame, then 12.5% more, rounded up to 64 bytes. A path the scenarios
  did not reach is not covered.
  """
  rounded = -(-measured // 16) * 16 + red_zone
  return -(-rounded * 9 // (8 * 64)) * 64


def worker_budget(measured: int) -> int:
  """The committed worker budget: 12.5% above the deepest scenario, rounded up to 1 KiB."""
  return max(1024, -(-measured * 9 // (8 * 1024)) * 1024)


def libc_identity(report: dict[str, object]) -> str:
  host = report["host"]
  libc = report["libc"]
  package = f" ({host['libc6_package']})" if host.get("libc6_package") else ""
  return (f"glibc {report['measurement']['glibc_version']}{package}, {Path(str(libc['path'])).name} "
          f"sha256 {str(libc['sha256'])[:16]}; {host['os']}; Linux {host['kernel']}; {host['cpu']}")


def measure_edges(binaries: Path, target: str) -> dict[str, object]:
  binary = binaries / executable(EDGES_BINARY)
  result = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
  measurement = json.loads(result.stdout)
  objects = {edge["implementation"]["object"] for edge in measurement["edges"].values() if edge["implementation"]}
  libc_path = next((path for path in sorted(objects) if "libc.so" in path), None)
  if libc_path is None:
    raise SystemExit(f"no edge resolved into libc: {sorted(objects)}")
  resolved = Path(libc_path).resolve()
  red_zone = int(measurement["red_zone_bytes"])
  edges = {name: {**entry, "allowance_bytes": allowance(int(entry["max_below_entry_bytes"]), red_zone)}
           for name, entry in measurement["edges"].items()}
  if set(edges) != set(DECLARED_EDGES):
    raise SystemExit(f"measured edges {sorted(edges)} differ from the declared edges")
  report = {
    "kind": EDGES_KIND,
    "target": target,
    "binary": str(binary),
    "binary_sha256": sha256(binary),
    "libc": {"path": str(resolved), "sha256": sha256(resolved)},
    "host": host_identity(),
    "measurement": measurement,
    "edges": edges,
    "rule": ALLOWANCE_RULE,
    "generated_at": datetime.now(timezone.utc).isoformat(),
  }
  report["libc_identity"] = libc_identity(report)
  return report


def write_allowances(reports: list[dict[str, object]], path: Path) -> None:
  """Write the measured edge allowances of these reports in the `frames.py --allowances` form."""
  document = {str(report["target"]): {
    "libc": report["libc_identity"],
    "edges": {name: report["edges"][name]["allowance_bytes"] for name in DECLARED_EDGES},
  } for report in reports}
  path.write_text(json.dumps(dict(sorted(document.items())), indent=2) + "\n")


def run_scenario(binary: Path, scenario: str) -> dict[str, object]:
  result = subprocess.run([str(binary), scenario], capture_output=True, text=True, check=False)
  try:
    row = json.loads(result.stdout)
  except json.JSONDecodeError:
    row = {"scenario": scenario, "passed": False}
  row["exit_code"] = result.returncode
  if result.returncode:
    row["passed"] = False
    row["stderr"] = result.stderr[-4096:]
  return row


def measure_worker(binaries: Path, target: str, portable: bool, debug: bool, jobs: int) -> dict[str, object]:
  binary = binaries / executable(WORKER_BINARY)
  frames = elf_frames(binary) if debug else None
  scenarios = subprocess.run([str(binary), "--list"], check=True, capture_output=True, text=True).stdout.split()
  with ThreadPoolExecutor(max_workers=jobs) as pool:
    rows = list(pool.map(lambda scenario: run_scenario(binary, scenario), scenarios))
  measured = [row for row in rows if isinstance(row.get("cold_bytes"), int)]
  deepest = max(measured, key=lambda row: (row["cold_bytes"], row["scenario"]), default=None)
  warm = [row for row in measured if isinstance(row.get("warm_bytes"), int)]
  deepest_warm = max(warm, key=lambda row: (row["warm_bytes"], row["scenario"]), default=None)
  return {
    "kind": WORKER_KIND,
    "target": target,
    "configuration": "portable" if portable else "native",
    "profile": "debug" if debug else "release",
    "binary": str(binary),
    "binary_sha256": sha256(binary),
    "host": host_identity(),
    "scenarios": len(rows),
    "failed": [row["scenario"] for row in rows if not row.get("passed")],
    "max_cold_bytes": deepest["cold_bytes"] if deepest else None,
    "max_cold_scenario": deepest["scenario"] if deepest else None,
    "max_warm_bytes": deepest_warm["warm_bytes"] if deepest_warm else None,
    "max_warm_scenario": deepest_warm["scenario"] if deepest_warm else None,
    # The largest owned frames of an ELF debug build, mangled names.
    "frames": None if frames is None else dict(sorted(frames.items(), key=lambda item: (-item[1], item[0]))[:32]),
    "rows": rows,
    "generated_at": datetime.now(timezone.utc).isoformat(),
  }


def report_name(report: dict[str, object]) -> str:
  return configuration_name(report["configuration"] == "portable", report.get("profile") == "debug")


def check_worker(report: dict[str, object], path: Path) -> list[str]:
  """A release worker against its committed budget; a debug worker against the debug cap."""
  problems = [f"scenario failed: {name}" for name in report["failed"]]
  deepest = report["max_cold_bytes"]
  if report.get("profile") == "debug":
    if deepest is None or deepest > DEBUG_STACK_CAP:
      problems.append(f"deepest scenario {report['max_cold_scenario']} used {deepest} B; debug cap {DEBUG_STACK_CAP} B")
    problems += [f"{function} needs a {size} B frame; debug frame cap {DEBUG_FRAME_CAP} B"
                 for function, size in (report.get("frames") or {}).items() if size > DEBUG_FRAME_CAP]
    return problems
  budgets = json.loads(path.read_text())["targets"]
  budget = budgets.get(str(report["target"]), {}).get(str(report["configuration"]))
  if budget is None:
    problems.append(f"{path} has no {report['configuration']} budget for {report['target']}")
  elif deepest is None or deepest > budget:
    problems.append(f"deepest scenario {report['max_cold_scenario']} used {deepest} B; budget {budget} B")
  elif budget > STACK_CAP:
    problems.append(f"budget {budget} B exceeds the 8 MiB worker cap")
  return problems


def judge(reports: list[dict[str, object]], expected: list[str], budgets: Path) -> list[str]:
  """Check each saved worker report, and require every report of each expected target.

  An expected target needs a release and a debug worker report for native and portable builds, and on Linux GNU also
  an edge report.
  """
  problems = []
  found = set()
  for report in reports:
    target = str(report["target"])
    if report["kind"] == EDGES_KIND:
      name, report_problems = "edges", []
    else:
      name, report_problems = f"worker {report_name(report)}", check_worker(report, budgets)
    found.add((target, name))
    problems += [f"{target} {name}: {problem}" for problem in report_problems]
  for target in expected:
    needed = (["edges"] if "linux-gnu" in target else []) + [
      f"worker {configuration_name(portable, debug)}" for debug in (False, True) for portable in (False, True)]
    problems += [f"{target} {name}: no report" for name in needed if (target, name) not in found]
  return problems


def write_worker_budgets(reports: list[dict[str, object]], path: Path) -> None:
  document = json.loads(path.read_text()) if path.exists() else {"targets": {}}
  document["rule"] = ("Painted-stack high-water of the deepest `tools/stack-paint` TLS worker scenario, cold, "
                      "12.5% above the measurement and rounded up to 1 KiB, for release builds. Debug builds meet "
                      "the fixed debug cap of `scripts/stack/painted.py`. Regenerate with "
                      "`just stack-worker --write-budgets` on each target after a reviewed change.")
  for report in reports:
    if report.get("profile") == "debug":
      continue
    if report["failed"] or report["max_cold_bytes"] is None:
      raise SystemExit(f"{report['target']} {report['configuration']}: failed scenarios; no budget written")
    targets = document.setdefault("targets", {})
    targets.setdefault(str(report["target"]), {})[str(report["configuration"])] = worker_budget(
      int(report["max_cold_bytes"]))
  document["targets"] = {target: dict(sorted(value.items())) for target, value in sorted(document["targets"].items())}
  path.write_text(json.dumps({"rule": document["rule"], "targets": document["targets"]}, indent=2) + "\n")


def save(output: Path | None, name: str, report: dict[str, object], echo: bool) -> None:
  if echo:
    print(f"--- report {name}\n{json.dumps(report)}\n--- end {name}", flush=True)
  if output is None:
    return
  output.mkdir(parents=True, exist_ok=True)
  (output / name).write_text(json.dumps(report, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("measurement", choices=("edges", "worker", "record", "judge", "library"),
                      help="record writes worker budgets from saved reports. judge checks saved reports")
  parser.add_argument("reports", nargs="*", type=Path, help="record and judge: saved JSON reports")
  parser.add_argument("--target", help="target tuple of the binaries (default: the host; library: every Linux target)")
  parser.add_argument("--binary-dir", type=Path, help="directory of prebuilt binaries; skips the build")
  parser.add_argument("--portable", action="store_true", help="worker and library: build or label the portable-only configuration")
  parser.add_argument("--debug", action="store_true", help="worker: build or label the debug (Cargo dev profile) build")
  parser.add_argument("--all-configurations", action="store_true",
                      help="worker: measure native and portable builds, each in release and debug; library: native and portable")
  parser.add_argument("--output", type=Path, help="directory for the JSON reports")
  parser.add_argument("--check", nargs="?", const=None, default=argparse.SUPPRESS, type=Path,
                      help="worker: compare against the committed budgets (default file when omitted)")
  parser.add_argument("--allowances", type=Path,
                      help="judge: write the measured edge allowances of the reports to FILE for frames.py")
  parser.add_argument("--write-budgets", type=Path, nargs="?", const=DEFAULT_WORKER_BUDGETS, default=None,
                      help="worker: merge this target's budgets into FILE")
  parser.add_argument("--print-reports", action="store_true", help="also print each full JSON report")
  parser.add_argument("--expect", action="append", default=[], metavar="TARGET",
                      help="judge: a target whose reports must all be present; repeatable")
  parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="worker: concurrent scenario processes")
  args = parser.parse_args(argv)
  # Saved reports name their own targets.
  target = args.target or (host_target() if args.measurement in ("edges", "worker") else None)
  check = getattr(args, "check", False)
  if args.binary_dir is not None and args.all_configurations:
    parser.error("--binary-dir names one configuration; omit --all-configurations")

  problems: list[str] = []
  if args.measurement in ("record", "judge"):
    reports = [json.loads(path.read_text()) for path in args.reports]
    edges = [report for report in reports if report.get("kind") == EDGES_KIND]
    workers = [report for report in reports if report.get("kind") == WORKER_KIND]
    if len(edges) + len(workers) != len(reports):
      parser.error(f"{args.measurement} takes saved libc-edge or TLS-worker reports")
  if args.measurement == "judge":
    if not args.expect:
      parser.error("judge needs at least one --expect TARGET")
    problems = judge(reports, args.expect, DEFAULT_WORKER_BUDGETS)
    if args.allowances is not None:
      write_allowances(edges, args.allowances)
    if not problems:
      print(f"{len(reports)} report(s) are within their committed budgets, and none is absent.")
  elif args.measurement == "record":
    if not workers or edges:
      parser.error("record takes saved TLS-worker reports; edge allowances come from each CI run")
    write_worker_budgets(workers, args.write_budgets or DEFAULT_WORKER_BUDGETS)
    return 0
  elif args.measurement == "library":
    configurations = [False, True] if args.all_configurations else [args.portable]
    for library_target in [args.target] if args.target else list(ARCHES):
      for portable in configurations:
        frames = library_frames(library_target, portable)
        function, size = max(frames.items(), key=lambda item: (item[1], item[0]))
        print(f"{library_target} {configuration_name(portable, True)}: {len(frames)} functions; largest frame "
              f"{size} B ({function})", flush=True)
        problems += [f"{library_target} {configuration_name(portable, True)}: {problem}"
                     for problem in check_library(frames)]
  elif args.measurement == "edges":
    if "linux-gnu" not in target:
      parser.error("declared libc edges are measured on Linux GNU targets only")
    binaries = args.binary_dir or build(target, portable=False, debug=False)
    report = measure_edges(binaries, target)
    save(args.output, f"stack-allowances-{target}.json", report, args.print_reports)
    for name in DECLARED_EDGES:
      entry = report["edges"][name]
      print(f"{target} {name}: {entry['max_below_entry_bytes']} B below entry ({entry['deepest_case']}, "
            f"{entry['calls']} calls); allowance {entry['allowance_bytes']} B", flush=True)
    print(f"libc: {report['libc_identity']}", flush=True)
  else:
    configurations = ([(portable, debug) for debug in (False, True) for portable in (False, True)]
                      if args.all_configurations else [(args.portable, args.debug)])
    reports = []
    for portable, debug in configurations:
      binaries = args.binary_dir or build(target, portable, debug)
      report = measure_worker(binaries, target, portable, debug, max(1, args.jobs))
      name = report_name(report)
      save(args.output, f"stack-worker-{target}-{name}.json", report, args.print_reports)
      print(f"{target} {name}: {report['scenarios']} scenarios, {len(report['failed'])} failed; "
            f"deepest cold {report['max_cold_bytes']} B ({report['max_cold_scenario']}), "
            f"deepest warm {report['max_warm_bytes']} B ({report['max_warm_scenario']})", flush=True)
      if report["frames"]:
        function, size = next(iter(report["frames"].items()))
        print(f"{target} {name}: largest owned frame {size} B ({function})", flush=True)
      for name in report["failed"]:
        print(f"failed: {name}", flush=True)
      if check is not False:
        problems += check_worker(report, check or DEFAULT_WORKER_BUDGETS)
      reports.append(report)
    if args.write_budgets is not None:
      write_worker_budgets(reports, args.write_budgets)
  for problem in problems:
    print(f"stack check failure: {problem}", flush=True)
  if args.measurement == "worker" and any(report["failed"] for report in reports):
    return 1
  return 1 if problems else 0


if __name__ == "__main__":
  sys.exit(main())
