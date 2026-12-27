"""Run each constant-time root of the evidence binary under Valgrind Memcheck.

Each case marks its secret inputs undefined. Memcheck reports each branch, memory address, and
system-call argument that depends on them. A report passes only at a site that ct.toml declares
for that root. Each canary must produce its planted report, so a lane whose client requests do
nothing cannot pass.
"""

import argparse
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from provenance import sha256_file

FINDINGS_EXIT = 3
MARKER = "RSCRYPTO_CT_MEMCHECK="
TEST = ["--test-threads=1", "--ignored", "--exact", "ct_tests::memcheck::run", "--nocapture"]


def record(stdout: str) -> dict:
  rows = [json.loads(line.split(MARKER, 1)[1]) for line in stdout.splitlines() if MARKER in line]
  if len(rows) != 1:
    raise ValueError(f"expected one Memcheck record, found {len(rows)}")
  return rows[0]


def origin(error: ElementTree.Element) -> str:
  """Name the source of the undefined bits that Memcheck reports.

  A client request is a secret mark. A stack or heap allocation is memory that no code wrote, for
  example a speculative `ccmp` operand. Memcheck keeps one origin for each value, so a value that
  mixes both can show either; an unknown origin counts as a secret.
  """
  created = [node.text or "" for node in error.findall("auxwhat") if (node.text or "").startswith("Uninitialised value was created")]
  plain = created and created[0].endswith(("by a stack allocation", "by a heap allocation"))
  return "uninitialized" if plain else "secret"


def errors(path: Path) -> list[dict]:
  rows = []
  for error in ElementTree.parse(path).getroot().iter("error"):
    # Leaks say nothing about secret dependence.
    kind = error.findtext("kind")
    if not kind:
      raise ValueError(f"{path}: missing Memcheck error kind")
    if kind.startswith("Leak_"):
      continue
    stack = error.find("stack")
    if stack is None:
      raise ValueError(f"{path}: missing Memcheck error stack")
    frames = [{"ip": frame.findtext("ip"), "fn": frame.findtext("fn", ""), "obj": frame.findtext("obj")} for frame in stack.iter("frame")]
    rows.append({"kind": kind, "what": error.findtext("what") or error.findtext("xwhat/text"), "origin": origin(error), "frames": frames})
  return rows


def ip_deltas(ips: set[str]) -> list[int]:
  """Keep instruction spacing independent of the load address."""
  addresses = sorted(int(ip, 16) for ip in ips)
  return [address - addresses[0] for address in addresses]


def accepted(errors: list[dict], sites: list[dict]) -> tuple[list[dict], list[dict]]:
  """Split the reports into those at a declared site, within its count, and the rest.

  The evidence binary has no debug information, so a site is the linked function that holds the
  reported instruction, with the kind and origin of the report. The count is of distinct
  instructions, so a new secret branch in a declared function raises it above `max_count`; origin
  tracking can report one instruction more than once.
  """
  passed, failed = [], []
  for site in sites:
    rows = [
      error
      for error in errors
      if error["kind"] == site["kind"]
      and error["frames"][0]["fn"] == site["symbol"]
      and error["origin"] == site.get("origin", "secret")
      and ("what" not in site or error["what"] == site["what"])
      and ("operand" not in site or error["what"] == f"Syscall param {site['operand']} points to uninitialised byte(s)")
    ]
    if not rows:
      continue
    limit = site["max_count"]
    if "caller" in site:
      # Bind a shared operation to one call, or to the exact spacing of the reviewed calls.
      stacks = [row["frames"] for row in rows]
      if any(len(s) < 2 or s[1]["fn"] != site["caller"] or not s[1]["ip"] or not s[0]["obj"] for s in stacks):
        failed.extend(rows)
        continue
      objects = {s[0]["obj"] for s in stacks}
      if len(objects) != 1 or ip_deltas({s[1]["ip"] for s in stacks}) != site.get("caller_deltas", [0]):
        failed.extend(rows)
        continue
      (obj,) = objects
      limit = site.get("max_count_by_object", {}).get(Path(obj).name, limit)
    ips = {row["frames"][0]["ip"] for row in rows}
    matches = len(ips) <= limit and ("ip_deltas" not in site or ip_deltas(ips) == site["ip_deltas"])
    (passed if matches else failed).extend(rows)
  failed += [error for error in errors if error not in passed and error not in failed]
  return passed, failed


def run_root(valgrind: str, binary: str, root: str, out: Path, timeout: int) -> tuple[dict, list[dict]]:
  # A panic=abort test binary runs each test in a child process, so Memcheck follows children
  # and writes one report for each process.
  # Valgrind 3.28.1 fails a VEX spill assertion (genSpill_ARM64) on large AArch64 blocks with origin
  # tracking. Short unchased blocks avoid it on every target; block size changes no report.
  command = [
    valgrind,
    "--tool=memcheck",
    "--trace-children=yes",
    "--vex-guest-chase=no",
    "--vex-guest-max-insns=25",
    "--xml=yes",
    f"--xml-file={out / root}.%p.xml",
    "--track-origins=yes",
    "--error-limit=no",
    "--num-callers=50",
    "--leak-check=no",
    binary,
    *TEST,
  ]
  result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=timeout, env={**os.environ, "RSCRYPTO_CT_MEMCHECK_ROOT": root})
  (out / f"{root}.stdout.txt").write_text(result.stdout)
  (out / f"{root}.stderr.txt").write_text(result.stderr)
  if result.returncode != 0:
    raise ValueError(f"{root}: the evidence binary exited {result.returncode} under Memcheck")
  return record(result.stdout), [error for xml in sorted(out.glob(f"{root}.*.xml")) for error in errors(xml)]


def shard(rows: list, value: str | None) -> list:
  if value is None:
    return rows
  index, count = map(int, value.split("/"))
  return rows[index - 1 :: count]


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--prepared", required=True, type=Path)
  parser.add_argument("--manifest", required=True, type=Path)
  parser.add_argument("--target", required=True)
  parser.add_argument("--out", required=True, type=Path)
  parser.add_argument("--shard", help="K/N: run shard K of N disjoint root sets")
  parser.add_argument("--timeout", type=int, default=1800)
  args = parser.parse_args()
  valgrind = os.environ.get("RSCRYPTO_VALGRIND")
  if not valgrind:
    parser.error("RSCRYPTO_VALGRIND names no Valgrind; run the repository installer")
  ct = tomllib.loads(args.manifest.read_text())
  binary = json.loads(args.prepared.read_text())["metadata"]["binary"]["path"]
  args.out.mkdir(parents=True, exist_ok=True)

  native = subprocess.run([binary, *TEST], capture_output=True, text=True, check=True, timeout=args.timeout)
  native_caps = record(native.stdout)["caps"]
  report = {
    "schema_version": 1,
    "kind": "rscrypto.ct.memcheck-report",
    "target": args.target,
    "shard": args.shard,
    "valgrind": subprocess.check_output([valgrind, "--version"], text=True).strip(),
    "binary": {"path": binary, "sha256": sha256_file(Path(binary))},
    "native_caps": native_caps,
    "canaries": [],
    "roots": [],
    "unexecuted_roots": [],
    "findings": [],
    "failures": [],
  }
  claimed = {symbol for primitive in ct["primitive"] if primitive["claim"] in ("ct-intended", "ct-claimed") for symbol in primitive.get("harness", {}).get("symbols", [])}
  declared = {row["root"] for row in ct["memcheck_root"]}
  if claimed != declared:
    raise ValueError(f"Memcheck roots differ from the claimed roots: missing {sorted(claimed - declared)}, extra {sorted(declared - claimed)}")
  lanes = {row["name"] for row in ct["target"] if row.get("memcheck") == "required"}
  if stray := {target for row in ct["memcheck_root"] for target in row.get("unexecuted", {})} - lanes:
    raise ValueError(f"unexecuted names targets without a Memcheck lane: {sorted(stray)}")
  groups = ct["memcheck"]["declassified"]
  named = {name for row in ct["memcheck_root"] for name in row.get("declassified", [])}
  if named != set(groups):
    raise ValueError(f"declassified groups: unknown {sorted(named - set(groups))}, unused {sorted(set(groups) - named)}")
  canaries = shard(ct["memcheck_canary"], args.shard)
  roots = shard(ct["memcheck_root"], args.shard)
  # A root that cannot run, or that marks other names than ct.toml, is a tooling failure. The
  # other roots still run, so one lane shows each failure.
  for canary in canaries:
    print(f"memcheck: canary {canary['root']}", flush=True)
    try:
      _, reported = run_root(valgrind, binary, canary["root"], args.out, args.timeout)
    except (ValueError, subprocess.TimeoutExpired) as error:
      report["failures"].append(str(error))
      continue
    planted = [error for error in reported if error["kind"] == canary["kind"]]
    report["canaries"].append({"root": canary["root"], "kind": canary["kind"], "reported": len(planted)})
    if not planted:
      report["failures"].append(f"{canary['root']}: Memcheck reported no {canary['kind']}; the lane detects nothing")
  for root in roots:
    # Valgrind cannot decode every instruction of every target; ct.toml names each such root and why.
    if reason := root.get("unexecuted", {}).get(args.target):
      report["unexecuted_roots"].append({"root": root["root"], "reason": reason})
      continue
    print(f"memcheck: {root['root']}", flush=True)
    try:
      marked, reported = run_root(valgrind, binary, root["root"], args.out, args.timeout)
      if marked["secret"] != root["secret"] or marked["public"] != root["public"]:
        raise ValueError(f"{root['root']}: the case marks {marked['secret']} and {marked['public']}, not ct.toml's")
      if undeclared := set(marked["public"]) - set(ct["memcheck"]["public"]):
        raise ValueError(f"{root['root']}: no reason releases {sorted(undeclared)}")
    except (ValueError, subprocess.TimeoutExpired) as error:
      report["failures"].append(str(error))
      continue
    passed, rejected = accepted(reported, [site for name in root.get("declassified", []) for site in groups[name]["sites"]])
    report["roots"].append({"root": root["root"], "caps": marked["caps"], "secret": marked["secret"], "public": marked["public"], "accepted": passed, "rejected": rejected})
    report["findings"] += [{"root": root["root"], **error} for error in rejected]
  native_set, memcheck_set = set(native_caps), set().union(*(set(row["caps"]) for row in report["roots"]))
  # Valgrind's virtual CPU hides these features, so Memcheck runs no kernel that needs them.
  report["unexecuted_caps"] = sorted(native_set - memcheck_set) if report["roots"] else []
  report["status"] = "fail" if report["findings"] or report["failures"] else "pass"
  (args.out / "memcheck-report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
  for failure in report["failures"]:
    print(f"memcheck: tooling failure: {failure}")
  for finding in report["findings"]:
    frame = finding["frames"][0]
    print(f"memcheck: {finding['root']}: {finding['origin']} {finding['kind']} at {frame['fn']} ({frame['ip']})")
  if report["failures"]:
    return 1
  return FINDINGS_EXIT if report["findings"] else 0


if __name__ == "__main__":
  raise SystemExit(main())
