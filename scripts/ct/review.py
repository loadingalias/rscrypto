"""Build the inputs to waiver review without running any measurements."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/lib"))
from cross_build import TARGETS, environment


def build(source, target):
  # Use the same GNU linker as ct-full --prepare-archive on the cross-build hosts.
  env = environment(target) if target in TARGETS else None
  result = subprocess.run(["bash", "scripts/ct/artifacts.sh", "--target", target], cwd=source, env=env, check=False)
  # Exit 3 means the report has findings. Those are the input to review.
  if result.returncode not in (0, 3):
    result.check_returncode()
  release = source / "target/ct" / target / "release"
  for name in ("asm-heuristics.json", "provenance.json"):
    if not (release / name).is_file():
      raise SystemExit(f"Missing review input: {release / name}")
  return release / "artifacts"


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("target")
  parser.add_argument("--previous", type=Path, help="build and compare this release checkout")
  args = parser.parse_args()
  targets = [args.target]
  if args.target == "aarch64-unknown-linux-gnu":
    targets.append("aarch64-unknown-linux-musl")
  for target in targets:
    new = build(ROOT, target)
    if args.previous:
      old = build(args.previous.resolve(), target)
      subprocess.run(
        [sys.executable, "-X", "utf8", ROOT / "scripts/ct/renew_waivers.py", "--target", target, "--reviewed-artifacts", old, "--artifacts", new, "--out", new.parent / "review"],
        check=True,
      )


if __name__ == "__main__":
  main()
