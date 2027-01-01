"""Measure moved-copy residue of secret owners under QEMU.

Boots `tools/residue-harness` on the RV32 `virt` and Cortex-M3 `mps2-an385`
boards, with native and portable backends. For each scenario the harness
prints the dead stack and allocator arenas left after the operation returns,
followed by the scenario's secret byte strings ("needles"). This script searches
the aligned 4-byte words of each region for each 4-byte word of each needle, in
both byte orders. So it also finds one spilled register, and the words of a hash.

Expectations come from the harness: `none` fails on any needle byte found, and
`stack` and `arena` are controls whose needle must be found in full in that region.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import selectors
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

from frames import PROFILES
from toolchain import select

ROOT = Path(__file__).resolve().parents[2]
CRATE = ROOT / "tools" / "residue-harness"
BINARY = "rscrypto-residue-harness"
WORD = 4


@dataclass(frozen=True)
class Board:
  target: str
  script: str
  command: tuple[str, ...]


BOARDS = {
  "riscv32-virt": Board(target="riscv32imac-unknown-none-elf", script="riscv32-virt.x", command=("qemu-system-riscv32", "-machine", "virt", "-bios", "none", "-m", "64M")),
  "thumb-mps2-an385": Board(target="thumbv6m-none-eabi", script="thumb-mps2-an385.x", command=("qemu-system-arm", "-machine", "mps2-an385", "-cpu", "cortex-m3")),
}
BACKENDS = ("native", "portable")
EXPECTATIONS = {"none", "stack", "arena"}


@dataclass
class Scenario:
  name: str
  expect: str
  regions: dict[str, tuple[int, bytes]] = field(default_factory=dict)
  needles: dict[str, bytes] = field(default_factory=dict)


@dataclass
class Run:
  board: str
  backend: str
  declared: int
  scenarios: list[Scenario]
  complete: bool
  panic: str | None


HEADER = re.compile(r"^residue 1 board=(\S+) backend=(\S+) scenarios=(\d+)$")
# The harness writes 32 bytes per hex row; only a block's last row is shorter.
ROW = re.compile(r"(?:[0-9a-f]{2}){1,32}")


def hex_rows(lines, length: int, *, until_endregion: bool) -> bytes:
  """Read one block of hex rows, rejecting a damaged UART line by its number and content."""
  data = bytearray()
  short: tuple[int, str] | None = None
  for number, raw in lines:
    row = raw.strip()
    if until_endregion and row == "endregion":
      return bytes(data)
    if short is not None:
      raise ValueError(f"damaged UART line {short[0]}: {short[1]!r} is short but not last")
    if not ROW.fullmatch(row):
      raise ValueError(f"damaged UART line {number}: {row!r}")
    data += bytes.fromhex(row)
    if len(row) < 64:
      short = (number, row)
    if not until_endregion and len(data) >= length:
      return bytes(data)
  return bytes(data)


def parse(text: str) -> Run:
  lines = iter(enumerate(text.splitlines(), 1))
  run: Run | None = None
  current: Scenario | None = None
  for _, line in lines:
    line = line.strip()
    if match := HEADER.match(line):
      run = Run(match.group(1), match.group(2), int(match.group(3)), [], False, None)
    elif run is None:
      continue  # QEMU or firmware noise before the harness starts
    elif line.startswith("panic "):
      run.panic = line.removeprefix("panic ")
    elif line == "done":
      run.complete = True
    elif line.startswith("scenario "):
      name, expect = line.removeprefix("scenario ").split(" expect=")
      if expect not in EXPECTATIONS:
        raise ValueError(f"unknown expectation {expect!r} for {name}")
      current = Scenario(name, expect)
      run.scenarios.append(current)
    elif line.startswith("region ") and current is not None:
      _, name, base, length = line.split()
      data = hex_rows(lines, int(length, 16), until_endregion=True)
      if len(data) != int(length, 16):
        raise ValueError(f"{current.name} {name}: expected {int(length, 16)} bytes, read {len(data)}")
      current.regions[name] = (int(base, 16), bytes(data))
    elif line.startswith("needle ") and current is not None:
      _, name, length = line.split()
      data = hex_rows(lines, int(length), until_endregion=False)
      if len(data) != int(length):
        raise ValueError(f"{current.name} needle {name}: expected {length} bytes, read {len(data)}")
      current.needles[name] = bytes(data)
    elif line == "end":
      current = None
  if run is None:
    raise ValueError("no harness header in the output")
  return run


def words(base: int, data: bytes) -> list[bytes]:
  """The words of `data` at aligned addresses."""
  return [data[index : index + WORD] for index in range(-base % WORD, len(data) - WORD + 1, WORD)]


def found_bytes(needle: bytes, region: set[bytes]) -> int:
  """Count the bytes of the needle's words that occur in `region`, in either byte order.

  One word of a needle occurs by chance in a region of 25,000 words with a probability of 1 in 90,000.
  """
  if not needle or len(needle) % WORD:
    raise ValueError(f"a needle must hold whole {WORD}-byte words")
  return sum(WORD for word in words(0, needle) if word in region or word[::-1] in region)


class ResidueReport(TypedDict):
  board: str
  backend: str
  scenarios: list[dict]
  problems: list[str]
  passed: bool


def judge(run: Run) -> ResidueReport:
  problems = []
  if run.panic is not None:
    problems.append(f"harness panicked: {run.panic}")
  if not run.complete:
    problems.append("harness did not finish")
  if len(run.scenarios) != run.declared:
    problems.append(f"expected {run.declared} scenarios, read {len(run.scenarios)}")
  rows = []
  for scenario in run.scenarios:
    if not scenario.needles:
      problems.append(f"{scenario.name}: no needles")
    if set(scenario.regions) != {"stack", "heap", "arena"}:
      problems.append(f"{scenario.name}: missing regions")
    results = {}
    regions = {region: set(words(base, data)) for region, (base, data) in scenario.regions.items()}
    for needle_name, needle in scenario.needles.items():
      found = {name: found_bytes(needle, region) for name, region in regions.items()}
      results[needle_name] = {"bytes": len(needle), "found": found}
      total = sum(found.values())
      if scenario.expect == "none" and total:
        problems.append(f"{scenario.name}: {total} bytes of {needle_name} remain")
      if scenario.expect in {"stack", "arena"} and found.get(scenario.expect) != len(needle):
        problems.append(f"{scenario.name}: control {needle_name} not found in full in {scenario.expect}")
    stack = scenario.regions.get("stack", (0, b""))[1]
    rows.append({"scenario": scenario.name, "expect": scenario.expect, "stack_used": len(stack), "needles": results})
  return {"board": run.board, "backend": run.backend, "scenarios": rows, "problems": problems, "passed": not problems}


def build(binary: str, target_dir: Path, backend: str, *features: str, board: Board | None = None, profile: str = "release-symbols") -> Path:
  """Build a binary of the harness for a board, or for this host."""
  environment = dict(os.environ)
  environment.pop("RUSTFLAGS", None)
  environment.pop("CARGO_ENCODED_RUSTFLAGS", None)
  target_dir /= backend
  command = ["cargo", "build", "--locked", "--profile", profile, "--manifest-path", str(CRATE / "Cargo.toml"), "--bin", binary, "--target-dir", str(target_dir)]
  if backend == "portable":
    features += ("portable-only",)
  command += ["--features", ",".join(features)]
  if board is not None:
    environment["CARGO_ENCODED_RUSTFLAGS"] = f"-Clink-arg=-T{CRATE / 'link' / board.script}"
    command += ["--target", board.target]
    target_dir /= board.target
  elif platform.system() == "Windows":
    binary += ".exe"
  subprocess.run(command, check=True, env=environment, cwd=ROOT)
  return target_dir / profile / binary


def boot(board: Board, binary: Path, timeout: float) -> str:
  """Run the harness until it reports `done` or a panic, then stop QEMU."""
  command = [*board.command, "-display", "none", "-monitor", "none", "-serial", "stdio", "-kernel", str(binary)]
  process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
  output = bytearray()
  selector = selectors.DefaultSelector()
  assert process.stdout is not None
  selector.register(process.stdout, selectors.EVENT_READ)
  deadline = time.monotonic() + timeout
  try:
    while time.monotonic() < deadline:
      if not selector.select(timeout=1.0):
        if process.poll() is not None:
          break
        continue
      chunk = os.read(process.stdout.fileno(), 1 << 16)
      if not chunk:
        break
      output += chunk
      tail = output[-4096:]
      finished = b"\ndone\n" in tail or b"\ndone\r\n" in tail
      if finished or (b"\npanic " in tail and tail.endswith(b"\n")):
        break
  finally:
    process.kill()
    process.wait()
  return output.decode(errors="replace")


def markdown(report: ResidueReport) -> str:
  lines = [f"## {report['board']} {report['backend']}: {'pass' if report['passed'] else 'FAIL'}", ""]
  lines.extend(f"- problem: {problem}" for problem in report["problems"])
  lines += ["", "| Scenario | Expect | Stack used | Needle | Bytes | Stack | Heap | Arena |", "|---|---|---:|---|---:|---:|---:|---:|"]
  for row in report["scenarios"]:
    for name, result in row["needles"].items():
      found = result["found"]
      lines.append(
        f"| {row['scenario']} | {row['expect']} | {row['stack_used']} | {name} | {result['bytes']} "
        f"| {found.get('stack', 0)} | {found.get('heap', 0)} | {found.get('arena', 0)} |"
      )
  return "\n".join(lines) + "\n"


# The arguments of each run of the native survey, by machine: the CPU capabilities to leave out.
SURVEY_RUNS = {
  "x86_64": [[], ["no-sha"], ["no-avx512"], ["no-avx512", "no-sha"], ["no-avx512", "no-avx2", "no-sha"]],
  "aarch64": [[], ["no-sha"], ["no-sve2"]],
  "arm64": [[], ["no-sha"]],
}
# Windows has its own name for x86-64.
SURVEY_RUNS["AMD64"] = SURVEY_RUNS["x86_64"]


def survey() -> int:
  """Run the survey of the calls with a secret on this host.

  It covers each profile of the frame review and each backend, also without some CPU capabilities.
  """

  def measure(pair: tuple[str, str]) -> bool:
    profile, backend = pair
    binary = build("rscrypto-secrets-residue-native", ROOT / "target/secrets-residue-native", backend, "native-secrets", profile=profile)
    passed = True
    for arguments in SURVEY_RUNS[platform.machine()] if backend == "native" else [[]]:
      run = subprocess.run([binary, *arguments], check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
      # One write, because the other pairs write at the same time.
      sys.stdout.write(" ".join(["##", profile, backend, *arguments]) + "\n" + run.stdout)
      sys.stdout.flush()
      passed &= run.returncode == 0
    return passed

  # Without this, each build can install the missing components of rust-toolchain.toml at the same time.
  select()
  # Cargo locks one profile of one target directory, so the builds can run at the same time.
  with ThreadPoolExecutor() as pool:
    passed = list(pool.map(measure, ((profile, backend) for profile in PROFILES for backend in BACKENDS)))
  return 0 if all(passed) else 1


def main(argv: list[str] | None = None) -> int:
  arguments = list(sys.argv[1:] if argv is None else argv)
  if "--native-slhdsa" in arguments:
    import slhdsa_residue

    arguments.remove("--native-slhdsa")
    return slhdsa_residue.main(arguments)
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--native-slhdsa", action="store_true", help="check native SLH-DSA-SHA2-128s residue and resources; combine with --help for its options")
  parser.add_argument("--native-secrets", action="store_true", help="check each call with a secret on this host")
  parser.add_argument("--board", action="append", choices=sorted(BOARDS), help="repeatable (default: all)")
  parser.add_argument("--backend", action="append", choices=BACKENDS, help="repeatable (default: both)")
  parser.add_argument("--timeout", type=float, default=900.0, help="seconds per boot")
  parser.add_argument("--output", type=Path, help="directory for raw UART logs and report.json")
  args = parser.parse_args(arguments)
  if args.native_secrets:
    return survey()

  reports = []
  for board_name in args.board or sorted(BOARDS):
    for backend in args.backend or BACKENDS:
      board = BOARDS[board_name]
      binary = build(BINARY, ROOT / "target/residue-harness", backend, board=board)
      text = boot(board, binary, args.timeout)
      if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f"{board_name}-{backend}.log").write_text(text)
      run = parse(text)
      if (run.board, run.backend) != (board_name, backend):
        raise SystemExit(f"booted {run.board}/{run.backend}, expected {board_name}/{backend}")
      report = judge(run)
      reports.append(report)
      print(markdown(report))
  if args.output is not None:
    (args.output / "report.json").write_text(json.dumps(reports, indent=2) + "\n")
  return 0 if all(report["passed"] for report in reports) else 1


if __name__ == "__main__":
  sys.exit(main())
