"""Regression tests for residue log parsing and judgement, on synthetic logs."""

from __future__ import annotations

from residue import found_bytes, judge, parse, words

NEEDLE = bytes(range(0x40, 0x40 + 40))


def region(name: str, data: bytes) -> list[str]:
  rows = [data[offset : offset + 32].hex() for offset in range(0, len(data), 32)]
  return [f"region {name} 0x80000000 {len(data):#x}", *rows, "endregion"]


def scenario(name: str, expect: str, stack: bytes, arena: bytes = b"", needle: bytes = NEEDLE) -> list[str]:
  return [
    f"scenario {name} expect={expect}",
    *region("stack", stack),
    *region("heap", b""),
    *region("arena", arena),
    f"needle secret {len(needle)}",
    needle[:32].hex(),
    needle[32:].hex(),
    "end",
  ]


def log(*scenarios: list[str], declared: int | None = None, done: bool = True) -> str:
  count = len(scenarios) if declared is None else declared
  lines = ["QEMU noise", f"residue 1 board=riscv32-virt backend=native scenarios={count}"]
  for item in scenarios:
    lines += item
  if done:
    lines.append("done")
  return "\n".join(lines) + "\n"


def found(data: bytes, base: int = 0x80000000) -> int:
  return found_bytes(NEEDLE, set(words(base, data)))


def test_scattered_words() -> None:
  # Three words remain, out of order and apart from each other.
  assert found(NEEDLE[36:] + b"\xa5" * 8 + NEEDLE[:4] + bytes(4) + NEEDLE[8:12]) == 12
  assert found(b"\xa5" * 64) == 0
  # A register is spilled to an aligned address, wherever the region starts.
  assert found(b"\xa5\xa5" + NEEDLE[4:8], base=0x80000002) == 4
  assert found(b"\xa5\xa5" + NEEDLE[4:8]) == 0
  for needle in (b"", NEEDLE[:15]):
    try:
      found_bytes(needle, set())
    except ValueError:
      pass
    else:
      raise AssertionError("a needle without whole words must be rejected")


def test_word_order_residue() -> None:
  # A hash keeps a secret in big-endian words, which little-endian memory
  # stores reversed within each aligned word.
  for size in (4, 8):
    assert found(b"".join(NEEDLE[index : index + size][::-1] for index in range(0, len(NEEDLE), size))) == 40


def test_expectations() -> None:
  clean = judge(parse(log(scenario("in", "none", b"\xa5" * 64), scenario("ctl", "stack", NEEDLE + bytes(24)))))
  assert clean["passed"], clean

  leaked = judge(parse(log(scenario("in", "none", b"\xa5" * 8 + NEEDLE[:4] + bytes(20)))))
  assert leaked["problems"] == ["in: 4 bytes of secret remain"], leaked

  missed = judge(parse(log(scenario("ctl", "arena", NEEDLE + bytes(24), arena=NEEDLE[:32]))))
  assert missed["problems"] == ["ctl: control secret not found in full in arena"], missed


def test_incomplete_runs_fail() -> None:
  truncated = judge(parse(log(scenario("a", "none", b"\xa5" * 32), declared=2, done=False)))
  assert truncated["problems"] == ["harness did not finish", "expected 2 scenarios, read 1"], truncated
  panicked = parse(log(scenario("a", "none", b"\xa5" * 32)).replace("done", "panic out of memory"))
  assert judge(panicked)["problems"][0] == "harness panicked: out of memory"
  try:
    parse(log(scenario("a", "none", b"\xa5" * 32)).replace("region stack 0x80000000 0x20", "region stack 0x80000000 0x40"))
  except ValueError:
    pass
  else:
    raise AssertionError("a short region must be rejected")
  try:
    parse(log(scenario("a", "sometimes", b"\xa5" * 32)))
  except ValueError:
    pass
  else:
    raise AssertionError("an unknown expectation must be rejected")


def test_damaged_uart_line_is_named() -> None:
  # A garbled serial row must fail at its line, not as a byte-count mismatch later.
  clean = log(scenario("a", "none", b"\xa5" * 64))
  row = (b"\xa5" * 32).hex()
  for damaged in (row + "00" * 9, row[:50], row[:63] + "g"):
    text = clean.replace(row, damaged, 1)
    number = text.splitlines().index(damaged) + 1
    try:
      parse(text)
    except ValueError as error:
      assert f"damaged UART line {number}" in str(error) and damaged in str(error), error
    else:
      raise AssertionError(f"accepted a damaged row: {damaged!r}")


def main() -> None:
  test_scattered_words()
  test_word_order_residue()
  test_expectations()
  test_incomplete_runs_fail()
  test_damaged_uart_line_is_named()
  print("residue tests passed")


if __name__ == "__main__":
  main()
