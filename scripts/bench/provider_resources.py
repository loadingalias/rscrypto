"""Retain live-heap observations against the selected provider resource caps."""

import argparse
from pathlib import Path

from execution import evidence_directory, run_provider


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("credential")
  parser.add_argument("group")
  parser.add_argument("suite")
  parser.add_argument("mode", choices=("full", "resumed"))
  parser.add_argument("--workload", choices=("mutual", "intermediate", "compact", "stateful"), default="mutual")
  parser.add_argument("--workers", type=int, default=64)
  parser.add_argument("--repetitions", type=int, default=8)
  parser.add_argument("--portable", action="store_true", help="disable accelerated rscrypto backends")
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  if not 1 <= args.workers <= 64 or not 1 <= args.repetitions <= 64:
    parser.error("workers and repetitions must be 1..=64")
  output = evidence_directory(args.output, "provider-resources")
  run_provider(
    output,
    "resources",
    [args.credential, args.group, args.suite, args.mode, args.workload, str(args.workers), str(args.repetitions)],
    features="ml-dsa,portable-only" if args.portable else "ml-dsa",
  )
  print(f"Provider resource evidence: {output}")


if __name__ == "__main__":
  main()
