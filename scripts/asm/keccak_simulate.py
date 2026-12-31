"""Check the generated Keccak-f[1600] kernels against a plain Python permutation in a bit-exact AArch64 model.

The model covers exactly the instructions that the generator emits, and raises on anything else. Registers and the
stack start with random contents, so a kernel that reads state it never wrote cannot pass. A kernel must also restore
each callee-saved register and leave x18 alone.
"""

import re

from keccak_aarch64 import PENDING, STRIDE
from rsa_pair_simulate import M64, Cpu, Memory, _lanes, _pack

RC = []
lfsr = 1
for _ in range(24):
  constant = 0
  for j in range(7):
    if lfsr & 1:
      constant |= 1 << ((1 << j) - 1)
    lfsr = (lfsr << 1) ^ (0x171 if lfsr & 0x80 else 0)
  RC.append(constant)


def rol(value, count):
  return ((value << count) | (value >> (64 - count))) & M64 if count else value


def keccakf(lanes):
  """FIPS 202, section 3.2, with the rotation offsets and round constants from their definitions."""
  a = [[lanes[x + 5 * y] for y in range(5)] for x in range(5)]
  for constant in RC:
    c = [a[x][0] ^ a[x][1] ^ a[x][2] ^ a[x][3] ^ a[x][4] for x in range(5)]
    a = [[a[x][y] ^ c[x - 1] ^ rol(c[(x + 1) % 5], 1) for y in range(5)] for x in range(5)]
    x, y = 1, 0
    for t in range(24):
      a[x][y] = rol(a[x][y], (t + 1) * (t + 2) // 2 % 64)
      x, y = y, (2 * x + 3 * y) % 5
    a = [[a[(x + 3 * y) % 5][x] for y in range(5)] for x in range(5)]
    a = [[a[x][y] ^ (~a[(x + 1) % 5][y] & a[(x + 2) % 5][y] & M64) for y in range(5)] for x in range(5)]
    a[0][0] ^= constant
  return [a[x][y] for y in range(5) for x in range(5)]


class KeccakCpu(Cpu):
  def __init__(self, memory, rng):
    super().__init__(memory, rng)
    self.x["sp"] = 0

  @staticmethod
  def vector(token, arrangement):
    match = re.fullmatch(rf"v(\d+)\.{arrangement}", token)
    if not match:
      raise ValueError(f"expected v*.{arrangement}: {token}")
    return int(match[1])

  def sources(self, o, count, arrangement):
    return [self.v[self.vector(token, arrangement)] for token in o[1 : 1 + count]]

  def rotated(self, o):
    """The last operand of a scalar logic instruction, with its rotation."""
    if len(o) == 3:
      return self.get(o[2])
    kind, amount = o[3].split()
    if kind != "ror" or not 0 < self.imm(amount) < 64:
      raise ValueError(o)
    return rol(self.get(o[2]), 64 - self.imm(amount))

  def op_eor(self, o, *_):
    if o[0].startswith("x"):
      self.set(o[0], self.get(o[1]) ^ self.rotated(o))
    else:
      a, b = self.sources(o, 2, "16b")
      self.v[self.vector(o[0], "16b")] = a ^ b

  def op_bic(self, o, *_):
    if o[0].startswith("x"):
      self.set(o[0], self.get(o[1]) & ~self.rotated(o))
    else:
      a, b = self.sources(o, 2, "16b")
      self.v[self.vector(o[0], "16b")] = a & ~b

  def op_ror(self, o, *_):
    self.set(o[0], rol(self.get(o[1]), 64 - self.imm(o[2])))

  def op_eor3(self, o, *_):
    a, b, c = self.sources(o, 3, "16b")
    self.v[self.vector(o[0], "16b")] = a ^ b ^ c

  def op_bcax(self, o, *_):
    a, b, c = self.sources(o, 3, "16b")
    self.v[self.vector(o[0], "16b")] = a ^ (b & ~c)

  def lanewise(self, o, count, work):
    values = [_lanes(value, 64) for value in self.sources(o, count, "2d")]
    self.v[self.vector(o[0], "2d")] = _pack([work(*lane) for lane in zip(*values)], 64)

  def op_rax1(self, o, *_):
    self.lanewise(o, 2, lambda a, b: a ^ rol(b, 1))

  def op_xar(self, o, *_):
    self.lanewise(o, 2, lambda a, b: rol(a ^ b, -self.imm(o[3]) % 64))

  def op_shl(self, o, *_):
    self.lanewise(o, 1, lambda a: a << self.imm(o[2]))

  def op_sri(self, o, *_):
    old = iter(_lanes(self.v[self.vector(o[0], "2d")], 64))
    shift = self.imm(o[2])
    self.lanewise(o, 1, lambda a: next(old) & ~(M64 >> shift) | a >> shift)

  def op_zip1(self, o, *_):
    a, b = self.sources(o, 2, "2d")
    self.v[self.vector(o[0], "2d")] = _pack([a, b], 64)

  def op_zip2(self, o, *_):
    a, b = self.sources(o, 2, "2d")
    self.v[self.vector(o[0], "2d")] = _pack([a >> 64, b >> 64], 64)

  def op_ret(self, *_):
    return 1 << 60

  def access(self, o, count, load):
    """A load or store of `count` registers of one kind, with an offset, or with a write-back before the access."""
    token = o[count]
    writeback = token.endswith("!")
    parts = [part.strip() for part in token.rstrip("!")[1:-1].split(",")]
    address = self.get(parts[0]) + (self.imm(parts[1]) if len(parts) > 1 else 0)
    if writeback:
      self.set(parts[0], address)
    if len(o) != count + 1:
      raise NotImplementedError(o)
    size = {"q": 16, "d": 8, "x": 8}[o[0][0]]
    for index, register in enumerate(o[:count]):
      at = address + size * index
      if register[0] == "x":
        if load:
          self.set(register, self.memory.read(at, 8))
        else:
          self.memory.write(at, 8, self.get(register))
      elif load:
        self.v[int(register[1:])] = self.memory.read(at, size)  # a load of d clears the upper half
      else:
        self.memory.write(at, size, self.v[int(register[1:])])

  def op_ldr(self, o, *_):
    self.access(o, 1, True)

  def op_str(self, o, *_):
    self.access(o, 1, False)

  def op_ldp(self, o, *_):
    self.access(o, 2, True)

  def op_stp(self, o, *_):
    self.access(o, 2, False)


STACK = 512


def table():
  """The constants of each two rounds: both twice for the vector lanes, then both in the frame of scalar lane 0."""
  words = []
  for a, b in zip(RC[::2], RC[1::2]):
    words += [a, a, b, b, rol(a, 64 - PENDING[0]), rol(b, 64 - PENDING[0])]
  assert len(words) * 8 == STRIDE * 12
  return [*words, 0]


def words(values):
  return b"".join(value.to_bytes(8, "little") for value in values)


def run(lines, states, rng):
  """Run one kernel. Return the new states, or raise when it breaks the procedure call standard or leaves a lane behind."""
  memory = Memory()
  at = [memory.alloc(f"state {index}", words(state), True) for index, state in enumerate(states)]
  constants = memory.alloc("table", words(table()), False)
  stack = memory.alloc("stack", bytes(STACK), True)
  cpu = KeccakCpu(memory, rng)
  # The registers that a caller keeps get values that no lane has, so the search below finds only lanes.
  cpu.x.update({f"x{index}": value for index, value in enumerate([*at, constants])}, sp=stack + STACK)
  kept = [f"x{number}" for number in range(18, 31)] + ["sp"]
  before = [cpu.x[name] for name in kept] + [cpu.v[number] & M64 for number in range(8, 16)]
  cpu.run([line for line in lines if not line.startswith(".")])
  if before != [cpu.x[name] for name in kept] + [cpu.v[number] & M64 for number in range(8, 16)]:
    raise ValueError("a register of the caller changed")
  left = memory.region(stack)
  allowed = {0, *before, *at, constants}
  if any(int.from_bytes(left[offset : offset + 8], "little") not in allowed for offset in range(0, STACK, 8)):
    raise ValueError("a lane stays on the stack")
  return [[memory.read(base + 8 * lane, 8) for lane in range(25)] for base in at]


def check_kernels(kernels, cases, rng):
  failures = []
  for name, lines in kernels.items():
    for case in range(cases):
      states = [[rng.getrandbits(64) for _ in range(25)] for _ in range(int(name[1]))]
      try:
        if run(lines, states, rng) != [keccakf(state) for state in states]:
          failures.append(f"{name} case {case}: wrong state")
      except (ValueError, MemoryError, NotImplementedError, KeyError) as error:
        failures.append(f"{name} case {case}: {error}")
  return failures
