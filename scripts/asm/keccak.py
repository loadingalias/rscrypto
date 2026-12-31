"""Keep the generated AArch64 Keccak-f[1600] assembly reproducible.

  keccak.py check      fail if a generated file differs from its generator (default)
  keccak.py write      write the generated files
  keccak.py simulate   run each kernel on random states against FIPS 202 (`--cases N` per kernel, default 8)

Generated: `src/hashes/crypto/keccak/aarch64_x*.S`.
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import keccak_aarch64
import keccak_simulate
from generated import check_or_write

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/hashes/crypto/keccak"


def sources():
  for name in keccak_aarch64.KERNELS:
    path = SOURCE / f"aarch64_{name}.S"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    new = keccak_aarch64.assembly(name)
    yield path, text, new, [name] if new != text else []


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("mode", nargs="?", choices=("check", "write", "simulate"), default="check")
  parser.add_argument("--cases", type=int, default=8)
  args = parser.parse_args()

  if args.mode == "simulate":
    kernels = {name: keccak_aarch64.kernel(name) for name in keccak_aarch64.KERNELS}
    failures = keccak_simulate.check_kernels(kernels, args.cases, random.Random(1))
    for failure in failures[:20]:
      print(f"mismatch: {failure}", file=sys.stderr)
    if failures:
      return 1
    print(f"Keccak kernels match FIPS 202 ({args.cases} cases each)")
    return 0

  return check_or_write(args.mode, ROOT, "scripts/asm/keccak.py", sources(), "Keccak assembly matches its generator")


if __name__ == "__main__":
  sys.exit(main())
