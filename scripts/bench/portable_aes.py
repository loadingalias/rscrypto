#!/usr/bin/env -S uv run python
"""Record portable AES key setup, block latency, bulk throughput, and Wasm stack use."""

import argparse
import os
import subprocess
from pathlib import Path

from execution import build_identity, digest, evidence_directory, write_checksums, write_json

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "tools/portable-aes/Cargo.toml"
BINARY = "rscrypto-portable-aes"
WASM = "wasm32-wasip1"


def build(output, target, portable):
  target_dir = ROOT / "target" / "portable-aes"
  command = ["cargo", "build", "--locked", "--release", "--manifest-path", str(MANIFEST), "--target-dir", str(target_dir)]
  environment = dict(os.environ)
  if target == WASM:
    # The shipped Wasm build has no target CPU flags.
    command += ["--target", WASM]
    environment.pop("RUSTFLAGS", None)
  if portable:
    command += ["--features", "portable-only"]
  with (output / "build.log").open("wb") as log:
    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200, env=environment)
  if target == WASM:
    return command, target_dir / WASM / "release" / f"{BINARY}.wasm"
  return command, target_dir / "release" / (BINARY + (".exe" if os.name == "nt" else ""))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--target", choices=["host", WASM], default=WASM, help=f"run natively or under Wasmtime (default: {WASM})")
  parser.add_argument("--portable", action="store_true", help="select portable-only dispatch on the host")
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  output = evidence_directory(args.output, "portable-aes")
  provenance = {"identity": build_identity(), "target": args.target, "portable": args.portable}
  command, binary = build(output, args.target, args.portable)
  run = ["wasmtime", "run", str(binary)] if args.target == WASM else [str(binary)]
  if args.target == WASM:
    provenance["wasmtime"] = subprocess.check_output(["wasmtime", "--version"], text=True).strip()
  result = subprocess.run(run, capture_output=True, check=True, timeout=600)
  (output / "results.txt").write_bytes(result.stdout)
  provenance["build"] = command
  provenance["run"] = run
  provenance["executable_sha256"] = digest(binary)
  print("Portable AES")
  print(result.stdout.decode(), end="")
  write_json(output / "provenance.json", provenance)
  write_checksums(output)
  print(f"Portable AES evidence: {output}")


if __name__ == "__main__":
  main()
