"""Retain one bounded resource/latency observation of the catalog TLS workload."""

import argparse
from pathlib import Path

from execution import evidence_directory, run_provider


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("backend")
  parser.add_argument("credential")
  parser.add_argument("group")
  parser.add_argument("suite")
  parser.add_argument("mode", choices=("full", "resumed"))
  parser.add_argument("--iterations", type=int, default=256)
  parser.add_argument("--workers", type=int, default=1)
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  if not 1 <= args.iterations <= 10_000 or not 1 <= args.workers <= 16:
    parser.error("iterations must be 1..=10000 and workers 1..=16")
  output = evidence_directory(args.output, "provider-scorecard")
  run_provider(output, "scorecard", [args.backend, args.credential, args.group, args.suite, args.mode, str(args.iterations), str(args.workers)])
  print(f"Provider scorecard evidence: {output}")


if __name__ == "__main__":
  main()
