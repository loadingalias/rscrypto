"""Record production ML-DSA signing latency for reproducible keys and messages."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from execution import build_identity, digest, evidence_directory, write_checksums, write_json

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "tools/mldsa-tail/Cargo.toml"
BINARY = "rscrypto-mldsa-tail"


def build(output, portable):
  target_dir = ROOT / "target" / "mldsa-tail" / "production"
  command = ["cargo", "build", "--locked", "--profile", "release-symbols", "--manifest-path", str(MANIFEST), "--target-dir", str(target_dir)]
  if portable:
    command += ["--features", "portable-only"]
  with (output / "build-production.log").open("wb") as log:
    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200)
  binary = target_dir / "release-symbols" / (BINARY + (".exe" if os.name == "nt" else ""))
  return command, binary


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--keys", type=int, default=16)
  parser.add_argument("--messages", type=int, default=64)
  parser.add_argument("--portable", action="store_true", help="select portable-only dispatch")
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  if not 1 <= args.keys <= 1024 or not 1 <= args.messages <= 4096:
    parser.error("keys must be 1..=1024 and messages 1..=4096")
  output = evidence_directory(args.output, "mldsa-tail")
  provenance = {"identity": build_identity(), "keys": args.keys, "messages": args.messages, "portable": args.portable, "runs": {}}
  command, binary = build(output, args.portable)
  run = [str(binary), str(args.keys), str(args.messages)]
  result = subprocess.run(run, capture_output=True, check=True, timeout=3600)
  (output / "production.txt").write_bytes(result.stdout)
  provenance["runs"]["production"] = {"build": command, "run": run, "executable_sha256": digest(binary)}
  print("Production signing latency")
  print(result.stdout.decode(), end="")
  write_json(output / "provenance.json", provenance)
  print("== provenance")
  print(json.dumps(provenance, indent=2))
  write_checksums(output)
  print(f"ML-DSA signing-tail evidence: {output}")


if __name__ == "__main__":
  main()
