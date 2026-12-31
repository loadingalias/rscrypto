"""Generate the AArch64 Keccak-f[1600] kernels in `src/hashes/crypto/keccak/aarch64_x*.S`.

Two states share the vector registers: `v{i}` holds lane i of both. A third state fits in the general registers, and
the core runs it beside the pair. Lane i = x + 5y holds A[x, y] of FIPS 202.

Structure:

- The loop body holds two rounds. It starts with the values D of θ ready, so that the first instructions of a round do
  not wait for the last ones of the round before it.
- Each row of χ works in place, with two spare registers and no move. So round A leaves the lanes in other registers.
  Round B brings each lane home. In the last row of a round, the registers of D are free too.
- The `narrow` kernels are for a core that runs the SHA3 instructions on one of its vector pipes (Neoverse V1, V2, and
  N2). There, `EOR` and `BIC` for the parities and χ, and `SHL` with `SRI` for one rotation of four rows, move work to
  the other pipes. The `wide` kernels are for a core with SHA3 on each vector pipe: they need the fewest instructions.
- The scalar code never rotates a lane by itself. The register of a lane has a pending left rotation p: the lane is
  rol(register, p). `EOR` and `BIC` rotate their second operand at no cost, so a result takes the frame of its first
  operand. With the choices below, each lane has the same p after every round.

`ORDERS` holds the instruction orders that a search found by measurement: the `narrow` ones on Neoverse V2, and the
`wide` ones on Neoverse V3. The scalar kernels differ only in this order. On V3, a vector result that another pipe reads
costs one more cycle, so the published latencies do not predict a good order.
"""

import json
from pathlib import Path

ORDERS = json.loads(Path(__file__).with_name("keccak_aarch64_orders.json").read_text(encoding="utf-8"))

RHO = (0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14)
# π moves lane x + 5y to y + 5(2x + 3y). SOURCE is its inverse.
SOURCE = [None] * 25
for lane in range(25):
  SOURCE[lane // 5 + 5 * ((2 * (lane % 5) + 3 * (lane // 5)) % 5)] = lane
ROWS = [[SOURCE[5 * y + x] for x in range(5)] for y in range(5)]
# The home lane whose register holds each lane after round A: another source of the same row.
MIDDLE = [ROWS[j // 5][(2 * (j % 5) + 3 * (j // 5)) % 5] for j in range(25)]

# The constants of two rounds take 48 bytes: both constants twice for the pair, then both in the frame of scalar lane 0.
STRIDE = 48


def plan(state, registers, target, away=()):
  """Order the operations of one row, and choose their registers, so that A[x] ends in `target[x]` without a move.

  X: B[x] = rol(S[x] ^ D, r). N: T[x] = B[x + 2] & ~B[x + 1]. E: A[x] = B[x] ^ T[x].
  `state` maps each value that exists at the start, ("S", x) or ("B", x), to its register. `registers` holds every
  register of the row, the preferred ones first. An `away` lane takes another register for its B.
  """
  goal = 10 + sum(value[0] == "S" for value in state)
  seen = set()

  def search(state, done, path):
    if len(path) == goal:
      return path
    if (key := frozenset(state.items())) in seen:
      return None
    seen.add(key)
    unused = [register for register in registers if register not in state.values()]

    def dies(x, last):
      """No operation reads B[x] after `last`."""
      return all(use == last or use in done for use in (("N", (x + 3) % 5), ("N", (x + 4) % 5), ("E", x)))

    def steps():
      for x in range(5):
        if ("B", x) in state and ("T", x) in state:
          dead = [("T", x)] + [("B", x)] * dies(x, ("E", x))
          if target[x] in unused or target[x] in [state[value] for value in dead]:
            yield "E", ("A", x), target[x], [("B", x), ("T", x)], dead
      for x in range(5):
        read = [("B", (x + 2) % 5), ("B", (x + 1) % 5)]
        if ("N", x) not in done and all(value in state for value in read):
          dead = [value for value in read if dies(value[1], ("N", x))]
          for to in sorted(unused + [state[value] for value in dead], key=lambda register: register != target[x]):
            yield "N", ("T", x), to, read, dead
      for x in range(5):
        if ("S", x) in state:
          for to in unused if x in away else [state["S", x], *unused]:
            yield "X", ("B", x), to, [("S", x)], [("S", x)]

    for kind, result, to, read, dead in steps():
      left = {value: register for value, register in state.items() if value not in dead}
      operation = (kind, result[1], to, *(state[value] for value in read))
      if found := search({**left, result: to}, done | {(kind, result[1])}, [*path, operation]):
        return found
    return None

  return search(state, frozenset(), [])


def eor(d, a, b):
  return f"eor v{d}.16b, v{a}.16b, v{b}.16b"


def eor3(d, a, b, c):
  return f"eor3 v{d}.16b, v{a}.16b, v{b}.16b, v{c}.16b"


def bic(d, a, b):
  return f"bic v{d}.16b, v{a}.16b, v{b}.16b"


def bcax(d, a, b, c):
  return f"bcax v{d}.16b, v{a}.16b, v{b}.16b, v{c}.16b"


def rax1(d, a, b):
  return f"rax1 v{d}.2d, v{a}.2d, v{b}.2d"


def xar(d, a, b, left):
  return f"xar v{d}.2d, v{a}.2d, v{b}.2d, #{64 - left}"


def vector_theta(at, wide):
  """The parities, and D in v25, v26, v28, v29, and v31. v27 and v30 stay free."""
  parity = [27, 28, 29, 30, 31]
  column = [[at[x + 5 * y] for y in range(5)] for x in range(5)]
  if wide:
    code = [eor3(parity[x], *column[x][:3]) for x in range(5)] + [eor3(parity[x], parity[x], *column[x][3:]) for x in range(5)]
  else:
    code = [eor(parity[x], *column[x][:2]) for x in range(5)]
    code += [eor(parity[x], parity[x], column[x][y]) for y in (2, 3, 4) for x in range(5)]
  a, b, c, d, e = parity
  code += [rax1(25, e, b), rax1(26, a, c), rax1(b, b, d), rax1(c, c, e), rax1(e, d, a)]
  return code, (25, 26, b, c, e), (a, d)


def vector_rotate(to, at, lane, d, shift):
  """B = rol(S ^ D, ρ)."""
  if RHO[lane] == 0:
    return [eor(to, at, d)]
  if shift:
    left = RHO[lane]
    return [eor(at, at, d), f"shl v{to}.2d, v{at}.2d, #{left}", f"sri v{to}.2d, v{at}.2d, #{64 - left}"]
  return [xar(to, at, d, RHO[lane])]


def vector_round(at, to, constant, d, spare, wide):
  code = []
  for y, row in enumerate(ROWS):
    source, target = [at[lane] for lane in row], [to[5 * y + x] for x in range(5)]

    def rotate(x, register, shift=False):
      return vector_rotate(register, source[x], row[x], d[row[x] % 5], shift)

    def chi(b, results):
      return [bcax(results[x], b[x], b[(x + 2) % 5], b[(x + 1) % 5]) for x in range(5)]

    if wide and y == 4:
      # The registers of D take the values B.
      b = [d[lane % 5] for lane in row]
      code += [line for x in range(5) for line in rotate(x, b[x])] + chi(b, target)
    elif wide:
      # B[0] and B[1] go to the spare registers. Each later B goes to the register of its result.
      b = [*spare, *target[2:]]
      todo, taken = [0, 1, 2, 3, 4], set(source)
      while todo:
        x = next(x for x in todo if b[x] not in taken - {source[x]})
        code += rotate(x, b[x])
        taken = taken - {source[x]} | {b[x]}
        todo.remove(x)
      code += chi(b, target)
    else:
      # SHL and SRI rotate the first lane with a rotation in each of the first four rows.
      away = () if y == 4 else (int(y == 0),)
      for kind, x, register, *read in plan({("S", x): register for x, register in enumerate(source)}, [*source, *spare], target, away):
        if kind == "X":
          code += rotate(x, register, x in away)
        else:
          code.append((bic if kind == "N" else eor)(register, *read))
    if y == 0:
      code += [f"ldr q{spare[0]}, [TABLE, #{16 * constant}]", eor(to[0], to[0], spare[0])]
  return code


def vector_program(wide):
  """The code before the loop, and the loop body."""
  home = list(range(25))
  before, d, spare = vector_theta(home, wide)
  body = vector_round(home, MIDDLE, 0, d, spare, wide) + vector_theta(MIDDLE, wide)[0]
  body += vector_round(MIDDLE, home, 1, d, spare, wide) + before
  return before, body


# Pending rotation of each lane before and after every round.
PENDING = (52, 63, 52, 63, 15, 34, 26, 6, 34, 6, 0, 9, 31, 9, 15, 19, 46, 62, 42, 62, 40, 61, 40, 51, 61)
# The lane that gives the parity of each column its frame.
PARITY_LANE = (10, 11, 7, 3, 4)
# D[x] = C[x - 1] ^ rol(C[x + 1], 1) takes the frame of C[x - 1] for these x, and of the other operand for the rest.
D_LOW = (1, 2, 3)
# B takes the frame of its source lane for these source lanes, and of D for the rest.
B_LANE = (1, 4, 9, 11, 18, 20)
# A = B ^ T takes the frame of T for these result lanes, and of B for the rest.
A_T = (0, 1, 7, 8, 11, 14, 15, 17, 18, 20, 24)

PARITY = [PENDING[lane] for lane in PARITY_LANE]
D = [PARITY[(x + 4) % 5] if x in D_LOW else PARITY[(x + 1) % 5] + 1 for x in range(5)]
B = [(PENDING[lane] if lane in B_LANE else D[lane % 5]) + RHO[lane] for lane in SOURCE]
assert all((PENDING[j] - B[j - j % 5 + (j % 5 + 2) % 5 if j in A_T else j]) % 64 == 0 for j in range(25))

# Every general register except the table pointer x1, x18, and the stack pointer. The last four are temporaries.
GENERAL = [0, *range(2, 18), *range(19, 31)]
# These lanes of the last row wait in memory while D is alive.
WAITING = ROWS[4][:3]


def scalar(name, d, a, b, left):
  """d = a op rol(b, left)"""
  return f"{name} x{d}, x{a}, x{b}" + (f", ror #{-left % 64}" if left % 64 else "")


def scalar_theta(at):
  free = GENERAL[25:]
  code, parity, d = [], {}, {}
  for x in sorted(range(5), key=lambda x: x not in [lane % 5 for lane in WAITING]):
    parity[x] = c = free.pop(0)
    first, second = (x, x + 5) if PARITY_LANE[x] == x else (x + 5, x)
    register, frame = at[first], PENDING[first]
    for lane in (second, x + 10, x + 15, x + 20):
      if lane == PARITY_LANE[x]:
        code.append(scalar("eor", c, at[lane], register, frame - PENDING[lane]))
        frame = PENDING[lane]
      else:
        code.append(scalar("eor", c, register, at[lane], PENDING[lane] - frame))
      register = c
    if x in [lane % 5 for lane in WAITING]:
      slot = [lane % 5 for lane in WAITING].index(x)
      code.append(f"str x{at[WAITING[slot]]}, [sp, #{8 * slot}]")
      free.append(at[WAITING[slot]])
  for x in range(5):
    low, high = (x + 4) % 5, (x + 1) % 5
    dying = [parity[c] for c in (low, high) if (c + 1) % 5 in d or (c + 4) % 5 in d]
    d[x] = dying[0] if dying else free.pop(0)
    if x in D_LOW:
      code.append(scalar("eor", d[x], parity[low], parity[high], PARITY[high] + 1 - PARITY[low]))
    else:
      code.append(scalar("eor", d[x], parity[high], parity[low], PARITY[low] - PARITY[high] - 1))
    free += dying[1:]
  return code, d, free


def scalar_round(at, to, constant, d, spare):
  code = []
  for y, row in enumerate(ROWS):
    target = [to[5 * y + x] for x in range(5)]

    def rotate(x, register, source):
      lane = row[x]
      if lane in B_LANE:
        return scalar("eor", register, source, d[lane % 5], D[lane % 5] - PENDING[lane])
      return scalar("eor", register, d[lane % 5], source, PENDING[lane] - D[lane % 5])

    if y < 4:
      source = [at[lane] for lane in row]
      operations = plan({("S", x): register for x, register in enumerate(source)}, [*source, *spare], target)
    else:
      # Each D dies here. Its register takes a later value.
      free, state = list(spare), {}
      for x, lane in enumerate(row):
        state["B", x] = register = free.pop(0) if lane in WAITING else at[lane]
        if lane in WAITING:
          code.append(f"ldr x{register}, [sp, #{8 * WAITING.index(lane)}]")
        code.append(rotate(x, register, register))
        free.append(d[lane % 5])
      operations = plan(state, [*free, *state.values()], target)
    for kind, x, register, *read in operations:
      j = 5 * y + x
      t = 5 * y + (x + 2) % 5
      if kind == "X":
        code.append(rotate(x, register, *read))
      elif kind == "N":
        code.append(scalar("bic", register, *read, B[5 * y + (x + 1) % 5] - B[t]))
      elif j in A_T:
        code.append(scalar("eor", register, read[1], read[0], B[j] - B[t]))
      else:
        code.append(scalar("eor", register, *read, B[t] - B[j]))
    if y == 0:
      code += [f"ldr x{spare[0]}, [TABLE, #{32 + 8 * constant}]", f"eor x{to[0]}, x{to[0]}, x{spare[0]}"]
  return code


def scalar_program():
  """The code before the loop, the loop body, and a register that is free at the end of the body."""
  home = GENERAL[:25]
  middle = [home[lane] for lane in MIDDLE]
  before, d, spare = scalar_theta(home)
  theta, other, other_spare = scalar_theta(middle)
  body = scalar_round(home, middle, 0, d, spare) + theta
  body += scalar_round(middle, home, 1, other, other_spare) + before
  return before, body, spare[0]


def pairs(name, registers, base, offset=0):
  """Load or store consecutive registers. The number of registers can be odd."""
  size = 16 if registers[0][0] == "q" else 8
  code = [f"{name}p {a}, {b}, [{base}, #{offset + size * at}]" for at, (a, b) in zip(range(0, len(registers), 2), zip(registers[::2], registers[1::2]))]
  if len(registers) % 2:
    code.append(f"{name}r {registers[-1]}, [{base}, #{offset + size * (len(registers) - 1)}]")
  return code


def zipped(name, d, a, b):
  return f"{name} v{d}.2d, v{a}.2d, v{b}.2d"


def pair_enter():
  """Lane i of the states at x0 and x1 goes to v{i}."""
  code = []
  for i in range(0, 24, 4):
    code += [f"ldp q25, q26, [x0, #{8 * i}]", f"ldp q27, q28, [x1, #{8 * i}]"]
    code += [zipped("zip1", i, 25, 27), zipped("zip2", i + 1, 25, 27), zipped("zip1", i + 2, 26, 28), zipped("zip2", i + 3, 26, 28)]
  return code + ["ldr d24, [x0, #192]", "ldr d25, [x1, #192]", zipped("zip1", 24, 24, 25)]


def pair_leave():
  code = []
  for i in range(0, 24, 4):
    code += [zipped("zip1", 25, i, i + 1), zipped("zip1", 26, i + 2, i + 3), zipped("zip2", 27, i, i + 1), zipped("zip2", 28, i + 2, i + 3)]
    code += [f"stp q25, q26, [x0, #{8 * i}]", f"stp q27, q28, [x1, #{8 * i}]"]
  return code + [zipped("zip2", 25, 24, 24), "str d24, [x0, #192]", "str d25, [x1, #192]"]


def interleave(a, b):
  """Merge two programs, each evenly over the result."""
  code, i, j = [], 0, 0
  while i < len(a) or j < len(b):
    if j < len(b) and (i == len(a) or j * len(a) <= i * len(b)):
      code.append(b[j])
      j += 1
    else:
      code.append(a[i])
      i += 1
  return code


D_SAVED = [f"d{number}" for number in range(8, 16)]
X_SAVED = [f"x{number}" for number in range(19, 31)]
HOME = [f"x{number}" for number in GENERAL[:25]]


def kernel(name):
  """The body of `extern "C" fn(state, ..., table)` for one kernel."""
  states, form = int(name[1]), name[3:]
  has_pair, has_scalar = states > 1 or form == "vector", states % 2 == 1 and form != "vector"
  table, counter = f"x{states}", f"x{states + 1}"

  # The frame holds the waiting lanes, the state pointers, and the saved registers of the caller.
  pointers = 8 * len(WAITING)
  vectors = (pointers + 8 * states if has_scalar else 0) + 8 & -16
  generals = vectors + 8 * len(D_SAVED) * has_pair
  frame = generals + 8 * len(X_SAVED) * has_scalar

  enter, leave, before, body = [f"sub sp, sp, #{frame}"], [], [], []
  if has_pair:
    enter += pairs("st", D_SAVED, "sp", vectors)
    enter += pair_enter() if states > 1 else pairs("ld", [f"d{lane}" for lane in range(25)], "x0")
    vector_before, body = vector_program(form != "narrow")
    before += vector_before
  if has_scalar:
    enter += pairs("st", X_SAVED, "sp", generals) + pairs("st", [f"x{number}" for number in range(states)], "sp", pointers)
    enter += [f"mov x30, x{states - 1}"] + [f"mov x1, {table}"] * (table != "x1") + pairs("ld", HOME, "x30")
    enter += [f"ror {register}, {register}, #{left}" for register, left in zip(HOME, PENDING) if left]
    scalar_before, scalar_body, free = scalar_program()
    table, counter = "x1", f"x{free}"
    before += scalar_before
    body = interleave(body, scalar_body) if has_pair else scalar_body
    leave += [f"ldr {HOME[lane]}, [sp, #{8 * slot}]" for slot, lane in enumerate(WAITING)]
    leave += [f"ror {register}, {register}, #{64 - left}" for register, left in zip(HOME, PENDING) if left]
    leave += [f"ldr x30, [sp, #{pointers + 8 * (states - 1)}]"] + pairs("st", HOME, "x30")
    leave += pairs("st", ["xzr"] * len(WAITING), "sp")
    if has_pair:
      leave += pairs("ld", ["x0", "x1"], "sp", pointers)
    leave += pairs("ld", X_SAVED, "sp", generals)
  if has_pair:
    leave += pair_leave() if states > 1 else pairs("st", [f"d{lane}" for lane in range(25)], "x0")
    leave += pairs("ld", D_SAVED, "sp", vectors)
  # `x1_vector` has the loop of `x2_wide`.
  body = [body[at] for at in ORDERS["x2_wide" if form == "vector" else name]]
  loop = [".p2align 5", "2:", *body, f"ldr {counter}, [TABLE, #{STRIDE}]!", f"cbnz {counter}, 2b"]
  code = [*enter, *before, *loop, *leave, f"add sp, sp, #{frame}", "ret"]
  return [line.replace("TABLE", table) for line in code]


NARROW, WIDE = (f"for a core with SHA3 instructions on {pipes} vector pipe" for pipes in ("one", "each"))
TITLES = {
  "x1_narrow": f"one state, in general registers, {NARROW}",
  "x1_wide": f"one state, in general registers, {WIDE}",
  "x1_vector": f"one state, in vector registers, {WIDE}",
  "x2_narrow": f"two states, {NARROW}",
  "x2_wide": f"two states, {WIDE}",
  "x3_narrow": f"three states, {NARROW}",
  "x3_wide": f"three states, {WIDE}",
}
KERNELS = tuple(TITLES)


def assembly(name):
  """The text of `src/hashes/crypto/keccak/aarch64_{name}.S`."""
  header = [
    "// Copyright (c) 2026 rscrypto contributors",
    "// SPDX-License-Identifier: Apache-2.0",
    "//",
    f"// Keccak-f[1600] for {TITLES[name]}.",
    "// Generated by scripts/asm/keccak.py.",
  ]
  code = [line if line.endswith(":") else f"  {line}" for line in kernel(name)]
  if any("rax1" in line for line in code):
    # The extension stays on: a build can enable SHA3 for a later body, and `nosha3` would turn it off there.
    code = [".arch_extension sha3", *code]
  return "\n".join([*header, "", *code, ""])
