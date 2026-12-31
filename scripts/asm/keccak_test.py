"""Regression and negative controls for the Keccak assembly generator and simulator."""

import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import keccak
import keccak_aarch64
import keccak_simulate

KERNELS = {name: keccak_aarch64.kernel(name) for name in keccak_aarch64.KERNELS}
SCALAR = [name for name in KERNELS if name[1] != "2" and name != "x1_vector"]
VECTOR = [name for name in KERNELS if name[1] != "1" or name == "x1_vector"]


def check_committed_source_is_current():
  for path, _, _, stale in keccak.sources():
    assert not stale, f"{path}: {stale}"


def check_simulator_accepts_each_kernel():
  failures = keccak_simulate.check_kernels(KERNELS, 2, random.Random(2))
  assert not failures, failures[:5]


# The kernels that have the instruction, a pattern for the instruction, and its replacement.
MUTATIONS = {
  "rotation of a vector lane": (VECTOR, r"(xar .*)#\d+", r"\1#33"),
  "rotation of a scalar lane": (SCALAR, r"(eor x.*ror) #\d+", r"\1 #33"),
  "exchanged operands of χ": (VECTOR, r"(bcax|bic) v.*", None),
  "constant of another round": (list(KERNELS), r"(ldr [qx]\d+, \[x[12]), #(16|40)\]", r"\1, #48]"),
  "register of the caller not restored": (list(KERNELS), r"ldp (\w+), (\w+), \[sp, (.*)", r"ldp \2, \1, [sp, \3"),
  "lane left on the stack": (SCALAR, r"stp xzr, xzr, \[sp, #0\]", "ldp x0, x2, [sp, #0]"),
}


def check_simulator_detects_each_mutation():
  for label, (names, pattern, replacement) in MUTATIONS.items():
    for name in names:
      lines = list(KERNELS[name])
      at = next(at for at, line in enumerate(lines) if re.fullmatch(pattern, line))
      if replacement is None:
        *head, a, b = lines[at].split(", ")
        lines[at] = ", ".join([*head, b, a])
      else:
        lines[at] = re.sub(pattern, replacement, lines[at])
      assert keccak_simulate.check_kernels({name: lines}, 1, random.Random(3)), (label, name, KERNELS[name][at], lines[at])


def main():
  for check in (check_committed_source_is_current, check_simulator_accepts_each_kernel, check_simulator_detects_each_mutation):
    check()
  print("Keccak assembly checks passed")


if __name__ == "__main__":
  main()
