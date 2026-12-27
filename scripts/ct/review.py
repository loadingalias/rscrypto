"""Build the inputs to waiver review without running any measurements."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/lib"))
from ci_platforms import ct_target, platforms
from cross_build import TARGETS, environment


def plan(architectures, run_id, *, memcheck_only=False):
  matrix = platforms(architectures, run_id, runner_prefix="ct")
  for row in matrix["include"]:
    target = ct_target(row["platform"])
    row["target"] = target
    if memcheck_only:
      if not row["platform"].endswith("-linux"):
        raise ValueError("Memcheck needs a list of Linux platforms")
    elif target in TARGETS:
      row["runner"] = f"runs-on={run_id}-{target}/runner=ct-cross-build/env=production"
      row["platform"] = ""
  return matrix


def build(source, target):
  # Use the same GNU linker as ct-full --prepare-archive on the cross-build hosts.
  env = environment(target) if target in TARGETS else None
  # Windows can resolve a bare bash to the WSL launcher before it searches PATH.
  bash = os.environ.get("RSCRYPTO_BASH", "bash")
  result = subprocess.run([bash, "scripts/ct/artifacts.sh", "--target", target], cwd=source, env=env, check=False)
  # Exit 3 means the report has findings. Those are the input to review.
  if result.returncode not in (0, 3):
    result.check_returncode()
  release = source / "target/ct" / target / "release"
  for name in ("asm-heuristics.json", "provenance.json"):
    if not (release / name).is_file():
      raise SystemExit(f"Missing review input: {release / name}")
  return release / "artifacts"


def main():
  if sys.argv[1:] == ["plan"]:
    memcheck = os.environ.get("MEMCHECK_ONLY") == "true"
    if memcheck and os.environ.get("REBUILD_PREVIOUS") == "true":
      raise ValueError("Memcheck reviews only the candidate")
    matrix = plan(os.environ["INPUT_ARCHITECTURES"], os.environ["GITHUB_RUN_ID"], memcheck_only=memcheck)
    print("matrix=" + json.dumps(matrix, separators=(",", ":")))
    return
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("target")
  parser.add_argument("--previous", type=Path, help="build and compare this release checkout")
  args = parser.parse_args()
  targets = [args.target]
  if args.target == "aarch64-unknown-linux-gnu":
    targets.append("aarch64-unknown-linux-musl")
  for target in targets:
    old = build(args.previous.resolve(), target) if args.previous else None
    new = build(ROOT, target)
    if old:
      subprocess.run(
        [sys.executable, "-X", "utf8", ROOT / "scripts/ct/renew_waivers.py", "--target", target, "--reviewed-artifacts", old, "--artifacts", new, "--out", new.parent / "review"],
        check=True,
      )


if __name__ == "__main__":
  main()
