"""Regression tests for branch-condition slices used by waiver renewal."""

import re
from pathlib import Path

from asm_heuristics import FunctionBody, decode_lines, prepare_linked_image
from condition_slice import Access, Effects, condition_slice, isa_effects, x86_memory
from linked_image import LinkedImage, Section


def body(lines: list[str], address: int = 0x1000) -> FunctionBody:
  return FunctionBody("f", Path("fixture.binary.disasm.txt"), address, list(enumerate(lines, start=1)))


def slice_of(target: str, lines: list[str], branch_line: int, address: int = 0x1000):
  function = body(lines, address)
  return condition_slice(target, function, None, branch_line, {"f", "g"})


def x86_loop(limit: str = "0x34", start: str = "1000: 31 c0\txorl\t%eax, %eax", inserted: list[str] | None = None):
  prefix = inserted or []
  shift = 3 * len(prefix)
  return [
    *prefix,
    start.replace("1000", f"{0x1000 + shift:x}"),
    f"{0x1002 + shift:x}: 48 83 c0 01\taddq\t$0x1, %rax",
    f"{0x1006 + shift:x}: 48 83 f8 {limit[2:]}\tcmpq\t${limit}, %rax",
    f"{0x100A + shift:x}: 75 f6\tjne\t0x{0x1002 + shift:x} <f+0x{0x2 + shift:x}>",
    f"{0x100C + shift:x}: c3\tretq",
  ]


def main() -> None:
  target = "x86_64-unknown-linux-gnu"
  # The loop bound slice reaches the counter's initial value and its increment.
  original = slice_of(target, x86_loop(), 4)
  assert original.reasons == [], original.reasons
  assert len(original.nodes) == 4, original.canonical
  # Code that moves the loop but stays outside the slice keeps the canonical slice.
  moved = slice_of(target, x86_loop(inserted=["1000: 48 89 fe\tmovq\t%rdi, %rsi"]), 5)
  assert moved.canonical == original.canonical
  # A changed comparison is a changed slice.
  assert slice_of(target, x86_loop(limit="0x35"), 4).canonical != original.canonical
  # A counter loaded through an input pointer that nothing stores to reads entry memory: a closed leaf.
  loaded = slice_of(target, x86_loop(start="1000: 48 8b 47 08\tmovq\t0x8(%rdi), %rax"), 4)
  assert loaded.reasons == [], loaded.reasons
  assert loaded.nodes[-1]["inputs"] == {"rdi": ["entry"], "mem": ["entry"]}, loaded.canonical
  # A counter returned by a call needs manual review.
  called = slice_of(
    target, ["1000: e8 fb 0f 00 00\tcallq\t0x2000 <g>", "1005: 48 85 c0\ttestq\t%rax, %rax", "1008: 74 01\tje\t0x100b <f+0xb>", "100a: 90\tnop", "100b: c3\tretq"], 3
  )
  assert any(reason.startswith("call result") for reason in called.reasons), called.reasons
  # An 8-bit write keeps the upper bits, so the earlier definition stays in the slice.
  partial = slice_of(
    target,
    ["1000: 48 8b 07\tmovq\t(%rdi), %rax", "1003: 0f 94 c0\tsete\t%al", "1006: 48 85 c0\ttestq\t%rax, %rax", "1009: 74 01\tje\t0x100c <f+0xc>", "100b: 90\tnop", "100c: c3\tretq"],
    4,
  )
  assert partial.reasons == [] and len(partial.nodes) == 4, partial.canonical

  # A multi-byte NOP is assembler padding: it accesses no memory despite its operand, so neither its
  # presence nor its length changes a slice. The effect model already gave it no register uses, so once
  # the frame escapes to a call the memory model saw a possible writer of the saved slot; that bound
  # alignment into the identity (`ct_entry_p256_ecdh_agree` on x86-64 at 6926f298).
  def padded(between: str):
    return slice_of(
      target,
      [
        "1000: 48 81 ec 48 01 00 00\tsubq\t$0x148, %rsp",
        "1007: 48 89 bc 24 38 01 00 00\tmovq\t%rdi, 0x138(%rsp)",
        "100f: 31 c0\txorl\t%eax, %eax",
        "1011: 48 c7 84 c4 a0 00 00 00 00 00 00 00\tmovq\t$0x0, 0xa0(%rsp,%rax,8)",
        "101d: 48 ff c0\tincq\t%rax",
        "1020: 48 83 f8 04\tcmpq\t$0x4, %rax",
        "1024: 75 eb\tjne\t0x1011 <f+0x11>",
        "1026: 48 8d bc 24 00 01 00 00\tleaq\t0x100(%rsp), %rdi",
        "102e: e8 cd 0f 00 00\tcallq\t0x2000 <g>",
        between,
        "103f: 48 8b 84 24 38 01 00 00\tmovq\t0x138(%rsp), %rax",
        "1047: 48 85 c0\ttestq\t%rax, %rax",
        "104a: 74 01\tje\t0x104d <f+0x4d>",
        "104c: 90\tnop",
        "104d: c3\tretq",
      ],
      13,
    )

  short = padded("1033: 66 2e 0f 1f 84 00 00 00 00 00\tnopw\t%cs:(%rax,%rax)")
  long = padded("1033: 66 66 66 2e 0f 1f 84 00 00 00 00 00\tnopw\t%cs:(%rax,%rax)")
  assert "nopw" not in short.canonical and short.canonical == long.canonical, short.canonical
  # The real indexed frame store still reaches the reload; only the padding left the slice.
  assert "0xa0(%rsp,%rax,8)" in short.canonical, short.canonical

  # Implicit register operands. `cpuid` writes eax-edx without printing them; before they were modeled,
  # the slice of a CPUID feature test in `detect_uncached` reported `rdx<-entry`, a false provenance.
  def tested(*body: str, register: str = "%edx"):
    lines = [*body, f"1020: 85 d2\ttestl\t{register}, {register}", "1022: 74 01\tje\t0x1025 <f+0x25>", "1024: 90\tnop", "1025: c3\tretq"]
    return slice_of(target, lines, len(body) + 2)

  cpuid = tested("1000: b8 07 00 00 00\tmovl\t$0x7, %eax", "1005: 31 c9\txorl\t%ecx, %ecx", "1007: 0f a2\tcpuid")
  assert "entry" not in cpuid.canonical and "cpuid" in cpuid.canonical and cpuid.reasons == [], cpuid.canonical
  assert "rax<-" in cpuid.canonical and "rcx<-" in cpuid.canonical, cpuid.canonical
  # An operand-less instruction the model does not know may write any register: the slice stays open.
  unknown = tested("1000: d7\txlatb", register="%eax")
  assert any(reason.startswith("unknown register effects") for reason in unknown.reasons), unknown.reasons
  # A system call returns in rax like a call: the slice is open at its result.
  called = tested("1000: b8 9e 00 00 00\tmovl\t$0x9e, %eax", "1005: 0f 05\tsyscall", register="%eax")
  assert any(reason.startswith("call result") and "syscall" in reason for reason in called.reasons), called.reasons
  # `cmpxchg` loads the destination into rax on failure; one-operand `imul` writes rdx:rax.
  # objdump prints the lock prefix on its own line; the one-line form applies the inner instruction.
  for locked in (("1000: f0\tlock", "1001: 48 0f b1 0f\tcmpxchgq\t%rcx, (%rdi)"), ("1000: f0 48 0f b1 0f\tlock\t\tcmpxchgq\t%rcx, (%rdi)",)):
    exchanged = tested(*locked, register="%eax")
    assert "cmpxchgq" in exchanged.canonical and "rax<-entry" in exchanged.canonical, exchanged.canonical
  multiplied = tested("1000: 48 f7 e9\timulq\t%rcx")
  assert "imulq" in multiplied.canonical and "entry" in multiplied.canonical, multiplied.canonical

  # A definition before a return cannot reach code that only a branch enters.
  returned = slice_of(
    target,
    [
      "1000: 48 83 ff 01\tcmpq\t$0x1, %rdi",
      "1004: 74 06\tje\t0x100c <f+0xc>",
      "1006: b8 05 00 00 00\tmovl\t$0x5, %eax",
      "100b: c3\tretq",
      "100c: 48 85 c0\ttestq\t%rax, %rax",
      "100f: 74 01\tje\t0x1012 <f+0x12>",
      "1011: 90\tnop",
      "1012: c3\tretq",
    ],
    6,
  )
  assert returned.nodes[1]["inputs"] == {"rax": ["entry"]}, returned.canonical
  # Stack addresses are frame leaves; above the entry stack pointer, entry memory holds stack arguments.
  spilled = slice_of(
    target, ["1000: 48 8b 44 24 08\tmovq\t0x8(%rsp), %rax", "1005: 48 85 c0\ttestq\t%rax, %rax", "1008: 74 01\tje\t0x100b <f+0xb>", "100a: 90\tnop", "100b: c3\tretq"], 3
  )
  assert spilled.nodes[2]["inputs"] == {"rsp": ["frame"], "mem": ["entry"]}, spilled.canonical
  assert spilled.reasons == [], spilled.reasons
  # `jrcxz` tests rcx, not the flags: the slice reaches the count and skips the flag setter.
  counted = slice_of(target, ["1000: 48 89 f9\tmovq\t%rdi, %rcx", "1003: 48 85 c0\ttestq\t%rax, %rax", "1006: e3 01\tjrcxz\t0x1009 <f+0x9>", "1008: 90\tnop", "1009: c3\tretq"], 3)
  assert counted.reasons == [] and len(counted.nodes) == 2, counted.canonical
  assert counted.nodes[0]["inputs"] == {"rcx": ["+0x0"]}, counted.canonical
  # `loop` decrements rcx and tests it: the count's start and the loop itself reach the condition.
  looped = slice_of(target, ["1000: b9 04 00 00 00\tmovl\t$0x4, %ecx", "1005: 90\tnop", "1006: e2 fd\tloop\t0x1005 <f+0x5>", "1008: c3\tretq"], 3)
  assert looped.nodes[0]["inputs"] == {"rcx": ["+0x0", "+0x6"]}, looped.canonical
  memory_regressions()
  leaf_regressions()
  atomic_regressions()
  call_regressions()
  effect_rule_regressions()

  # Win64 callees preserve rsi, so its value crosses the call; System V callees may change it.
  kept = [
    "1000: be 05 00 00 00\tmovl\t$0x5, %esi",
    "1005: e8 f6 0f 00 00\tcallq\t0x2000 <g>",
    "100a: 48 85 f6\ttestq\t%rsi, %rsi",
    "100d: 74 01\tje\t0x1010 <f+0x10>",
    "100f: 90\tnop",
    "1010: c3\tretq",
  ]
  windows = slice_of("x86_64-pc-windows-msvc", kept, 4)
  assert windows.reasons == [] and windows.nodes[1]["inputs"] == {"rsi": ["+0x0"]}, windows.canonical
  assert any(reason.startswith("call result") for reason in slice_of(target, kept, 4).reasons)
  # Win64 callees may change the upper bits of xmm6, so a vector value never crosses a call.
  vector = slice_of(
    "x86_64-pc-windows-msvc",
    [
      "1000: 66 48 0f 6e f7\tmovq\t%rdi, %xmm6",
      "1005: e8 f6 0f 00 00\tcallq\t0x2000 <g>",
      "100a: 66 48 0f 7e f0\tmovq\t%xmm6, %rax",
      "100f: 48 85 c0\ttestq\t%rax, %rax",
      "1012: 74 01\tje\t0x1015 <f+0x15>",
      "1014: 90\tnop",
      "1015: c3\tretq",
    ],
    5,
  )
  assert any(reason.startswith("call result") for reason in vector.reasons), vector.reasons

  # AArch64 flags come from the last flag-setting instruction on every path.
  target = "aarch64-unknown-linux-gnu"
  merged = slice_of(
    target,
    [
      "1000: f100041f\tcmp\tx0, #0x1",
      "1004: 54000040\tb.eq\t0x100c <f+0xc>",
      "1008: f100081f\tcmp\tx0, #0x2",
      "100c: d2800001\tmov\tx1, #0x0",
      "1010: 54000041\tb.ne\t0x1018 <f+0x18>",
      "1014: d2800020\tmov\tx0, #0x1",
      "1018: d65f03c0\tret",
    ],
    5,
  )
  assert merged.reasons == [], merged.reasons
  assert sum("cmp" in node["identity"] for node in merged.nodes) == 2, merged.canonical
  assert merged.nodes[0]["inputs"] == {"nzcv": ["+0x0", "+0x8"]}, merged.nodes[0]

  # RISC-V compares two registers directly; function inputs are slice leaves.
  target = "riscv64gc-unknown-linux-gnu"
  riscv = slice_of(target, ["1000: 03200713\tli\ta4, 0x32", "1004: 00e5e463\tbltu\ta1, a4, 0x100c <f+0xc>", "1008: 00000513\tli\ta0, 0x0", "100c: 00008067\tret"], 2)
  assert riscv.reasons == [] and riscv.nodes[0]["inputs"] == {"a1": ["entry"], "a4": ["+0x0"]}, riscv.nodes

  # POWER branches read the named CR field; a compare into another field is not in the slice.
  target = "powerpc64le-unknown-linux-gnu"
  power = slice_of(
    target,
    ["1000: 40 20 23 7c\tcmpld 3, 4", "1004: 40 20 a3 7c\tcmpld 1, 3, 5", "1008: 08 00 86 40\tbne 1, 0x1010 <f+0x10>", "100c: 00 00 60 38\tli 3, 0", "1010: 20 00 80 4e\tblr"],
    3,
  )
  assert [node["offset"] for node in power.nodes] == [0x8, 0x4], power.canonical
  assert power.nodes[1]["inputs"] == {"r3": ["entry"], "r5": ["entry"]}, power.nodes

  # IBM Z conditions read CC; a load without CC effects does not end the search.
  target = "s390x-unknown-linux-gnu"
  s390x = slice_of(
    target, ["1000: b9 20 00 23\tcgr\t%r2, %r3", "1004: b9 04 00 42\tlgr\t%r4, %r2", "1008: a7 24 00 04\tjh\t0x1010", "100c: a7 49 00 00\tlghi\t%r4, 0", "1010: 07 fe\tbr\t%r14"], 3
  )
  assert [node["offset"] for node in s390x.nodes] == [0x8, 0x0], s390x.canonical


def memory_regressions() -> None:
  target = "x86_64-unknown-linux-gnu"
  # A spilled value reloaded after a call: the frame slot is private, so the reload reads the spill.
  spill = [
    "1000: 48 83 ec 18\tsubq\t$0x18, %rsp",
    "1004: 48 89 7c 24 08\tmovq\t%rdi, 0x8(%rsp)",
    "1009: e8 f2 0f 00 00\tcallq\t0x2000 <g>",
    "100e: 48 8b 44 24 08\tmovq\t0x8(%rsp), %rax",
    "1013: 48 85 c0\ttestq\t%rax, %rax",
    "1016: 74 01\tje\t0x1019 <f+0x19>",
    "1018: 90\tnop",
    "1019: c3\tretq",
  ]
  reloaded = slice_of(target, spill, 6)
  assert reloaded.reasons == [], reloaded.reasons
  load = next(node for node in reloaded.nodes if node["offset"] == 0xE)
  assert load["inputs"]["mem"] == ["+0x4"], reloaded.canonical
  store = next(node for node in reloaded.nodes if node["offset"] == 0x4)
  assert store["inputs"]["rdi"] == ["entry"], reloaded.canonical
  # Code outside the slice, even a store to another slot, keeps the canonical slice.
  moved = [spill[0], "1004: 48 89 74 24 10\tmovq\t%rsi, 0x10(%rsp)", *[shift(line, 5) for line in spill[1:]]]
  assert slice_of(target, moved, 7).canonical == reloaded.canonical
  # A store that may overwrite the slot joins the slice.
  overlapped = [spill[0], spill[1], "1009: 89 74 24 0c\tmovl\t%esi, 0xc(%rsp)", *[shift(line, 4) for line in spill[2:]]]
  overlap = slice_of(target, overlapped, 7)
  assert next(node for node in overlap.nodes if node["offset"] == 0x12)["inputs"]["mem"] == ["+0x4", "+0x9"]
  # A frame address passed to the callee lets the call write the slot.
  escaped = [spill[0], spill[1], "1009: 48 8d 7c 24 08\tleaq\t0x8(%rsp), %rdi", *[shift(line, 5) for line in spill[2:]]]
  assert any(reason.startswith("memory may be written by the call") for reason in slice_of(target, escaped, 7).reasons)

  # A field of an input pointer: a store through another pointer may alias it, a disjoint field cannot.
  def field_load(store: str) -> list[str]:
    return [store, "1004: 48 8b 47 08\tmovq\t0x8(%rdi), %rax", "1008: 48 85 c0\ttestq\t%rax, %rax", "100b: 74 01\tje\t0x100e <f+0xe>", "100d: 90\tnop", "100e: c3\tretq"]

  other = slice_of(target, field_load("1000: 48 89 16 90\tmovq\t%rdx, (%rsi)"), 4)
  assert other.reasons == [] and other.nodes[-2]["inputs"]["mem"] == ["entry", "+0x0"], other.canonical
  disjoint = slice_of(target, field_load("1000: 48 89 57 10\tmovq\t%rdx, 0x10(%rdi)"), 4)
  assert disjoint.nodes[-1]["inputs"]["mem"] == ["entry"] and len(disjoint.nodes) == 3, disjoint.canonical
  called = slice_of(target, field_load("1000: e8 fb 0f 00\tcallq\t0x2000 <g>"), 4)
  assert any(reason.startswith("memory may be written by the call") for reason in called.reasons), called.reasons

  # Each ISA: spill an argument, call, reload, and branch on it.
  cases = {
    "aarch64-unknown-linux-gnu": (
      [
        "1000: a9be7bfd\tstp\tx29, x30, [sp, #-0x20]!",
        "1004: 910003fd\tmov\tx29, sp",
        "1008: f9000be0\tstr\tx0, [sp, #0x10]",
        "100c: 94000000\tbl\t0x2000 <g>",
        "1010: f9400be8\tldr\tx8, [sp, #0x10]",
        "1014: b4000048\tcbz\tx8, 0x101c <f+0x1c>",
        "1018: d503201f\tnop",
        "101c: a8c27bfd\tldp\tx29, x30, [sp], #0x20",
        "1020: d65f03c0\tret",
      ],
      6,
      0x10,
      "+0x8",
    ),
    "riscv64gc-unknown-linux-gnu": (
      [
        "1000: 1141\taddi\tsp, sp, -0x10",
        "1002: e42a\tsd\ta0, 0x8(sp)",
        "1004: 00000097\tjal\t0x2000 <g>",
        "1008: 67a2\tld\ta5, 0x8(sp)",
        "100a: c391\tbeqz\ta5, 0x1010 <f+0x10>",
        "100c: 0001\tnop",
        "100e: 0141\taddi\tsp, sp, 0x10",
        "1010: 8082\tret",
      ],
      5,
      0x8,
      "+0x2",
    ),
    "powerpc64le-unknown-linux-gnu": (
      [
        "1000: d1 ff 21 f8\tstdu 1, -48(1)",
        "1004: 20 00 61 f8\tstd 3, 32(1)",
        "1008: 01 00 00 48\tbl 0x2000 <g>",
        "100c: 20 00 21 e9\tld 9, 32(1)",
        "1010: 00 00 29 2c\tcmpdi 9, 0",
        "1014: 08 00 82 41\tbeq 0x101c <f+0x1c>",
        "1018: 00 00 00 60\tnop",
        "101c: 20 00 80 4e\tblr",
      ],
      6,
      0xC,
      "+0x4",
    ),
    "s390x-unknown-linux-gnu": (
      [
        "1000: eb 6f f0 30 00 24\tstmg\t%r6, %r15, 48(%r15)",
        "1006: a7 fb ff 60\taghi\t%r15, -160",
        "100a: e3 20 f0 a8 00 24\tstg\t%r2, 168(%r15)",
        "1010: c0 e5 00 00 00 00\tbrasl\t%r14, 0x2000 <g>",
        "1016: e3 10 f0 a8 00 04\tlg\t%r1, 168(%r15)",
        "101c: b9 02 00 11\tltgr\t%r1, %r1",
        "1020: a7 84 00 04\tje\t0x1028",
        "1024: 07 07\tnopr\t%r7",
        "1028: 07 fe\tbr\t%r14",
      ],
      7,
      0x16,
      "+0xa",
    ),
  }
  for isa, (lines, branch, load_offset, store) in cases.items():
    result = slice_of(isa, lines, branch)
    assert result.reasons == [], (isa, result.reasons, result.canonical)
    load = next(node for node in result.nodes if node["offset"] == load_offset)
    assert load["inputs"]["mem"] == [store], (isa, result.canonical)


def branched(*body: str, condition: str) -> list[str]:
  """`body`, then an x86-64 select-shaped branch on `condition`, at the addresses that follow."""
  address = 0x1000 + sum(len(line.split("\t")[0].split(": ")[1].split()) for line in body)
  return [
    *body,
    f"{address:x}: {condition}",
    f"{address + 3:x}: 74 01\tje\t0x{address + 6:x} <f+0x{address + 6 - 0x1000:x}>",
    f"{address + 5:x}: 90\tnop",
    f"{address + 6:x}: c3\tretq",
  ]


def leaf_regressions() -> None:
  target = "x86_64-unknown-linux-gnu"

  # A Linux system call is a leaf named by the immediate in its number register.
  def system_call(number: str) -> list[str]:
    after = 0x1000 + len(number.split("\t")[0].split(": ")[1].split())
    return branched(number, f"{after:x}: 0f 05\tsyscall", condition="48 85 c0\ttestq\t%rax, %rax")

  assert slice_of(target, system_call("1000: b8 9e 00 00 00\tmovl\t$0x9e, %eax"), 4).leaves == ["syscall 158"]
  # Without an immediate number, the leaf names no system call, so no rule can allow it.
  assert slice_of(target, system_call("1000: 89 f8\tmovl\t%edi, %eax"), 4).leaves == ["syscall"]
  # A processor-state read that the rule does not name is a leaf, not an immediate.
  assert slice_of(target, branched("1000: 0f 31\trdtsc", condition="a8 01 90\ttestb\t$0x1, %al"), 3).leaves == ["rdtsc"]
  # The walk stops at a call. IBM Z passes arguments in r2-r6; getauxval reads only r2, so the
  # unset r3-r6 must not become entry leaves.
  queried = slice_of(
    "s390x-unknown-linux-gnu",
    [
      "1000: a7 29 00 10\tlghi\t%r2, 16",
      "1004: c0 e5 00 00 07 fe\tbrasl\t%r14, 0x2000 <g>",
      "100a: b9 02 00 22\tltgr\t%r2, %r2",
      "100e: a7 84 00 04\tje\t0x1016",
      "1012: 07 07\tnopr\t%r7",
      "1016: 07 fe\tbr\t%r14",
    ],
    4,
  )
  assert queried.leaves == ["call g"], queried.leaves
  # RISC-V riscv_hwprobe writes its key/value pairs on the stack. The `ecall` must reach the reload:
  # before it was modeled, the slice ended at the zero stored before the call.
  probed = slice_of(
    "riscv64gc-unknown-linux-gnu",
    [
      "1000: 1101\taddi\tsp, sp, -0x20",
      "1002: ec02\tsd\tzero, 0x18(sp)",
      "1004: 10200893\tli\ta7, 0x102",
      "1008: 850a\tmv\ta0, sp",
      "100a: 4589\tli\ta1, 0x2",
      "100c: 00000073\tecall",
      "1010: 6562\tld\ta0, 0x18(sp)",
      "1012: c111\tbeqz\ta0, 0x1016 <f+0x16>",
      "1014: 0001\tnop",
      "1016: 8082\tret",
    ],
    8,
  )
  assert probed.leaves == ["syscall 258"], probed.leaves
  assert "memory may be written by the call at +0xc" in probed.reasons, probed.reasons

  # A `set` with a memory operand stores one byte; it reads no memory, and the reload reads that byte.
  flag = slice_of(target, branched("1000: 48 83 ec 18\tsubq\t$0x18, %rsp", "1004: 0f 94 44 24 08\tsete\t0x8(%rsp)", condition="80 7c 24 08 00\tcmpb\t$0x0, 0x8(%rsp)"), 4)
  assert flag.reasons == [] and flag.nodes[1]["inputs"]["mem"] == ["+0x4"], flag.canonical
  # `movq` stores 8 bytes, also from a vector register: the spill above it survives, and the
  # immediate store replaces every byte of its own slot.
  moved = slice_of(
    target,
    branched(
      "1000: 48 83 ec 28\tsubq\t$0x28, %rsp",
      "1004: 48 89 7c 24 10\tmovq\t%rdi, 0x10(%rsp)",
      "1009: 66 0f d6 44 24 08\tmovq\t%xmm0, 0x8(%rsp)",
      "100f: 48 c7 44 24 18 00 00 00 00\tmovq\t$0x0, 0x18(%rsp)",
      "1018: 48 8b 44 24 10\tmovq\t0x10(%rsp), %rax",
      condition="48 0b 44 24 18\torq\t0x18(%rsp), %rax",
    ),
    7,
  )
  loads = {node["offset"]: node["inputs"]["mem"] for node in moved.nodes if "mem" in node["inputs"]}
  assert loads == {0x1D: ["+0xf"], 0x18: ["+0x4"]} and moved.reasons == [], moved.canonical

  # PCC reads its scalar from the block. The partial-completion branch also depends on processor state.
  pcc = slice_of(
    "s390x-unknown-linux-gnu",
    [
      "1000: a7 fb ff 40\taghi\t%r15, -192",
      "1004: e3 20 f0 a0 00 24\tstg\t%r2, 160(%r15)",
      "100a: 41 10 f0 a0\tla\t%r1, 160(%r15)",
      "100e: a7 09 00 40\tlghi\t%r0, 64",
      "1012: b9 2c 00 00\tpcc",
      "1016: a7 14 ff fe\tjo\t0x1012",
      "101a: 07 fe\tbr\t%r14",
    ],
    6,
  )
  assert pcc.leaves == ["entry memory", "entry r2", "pcc"], pcc.canonical
  issued = next(node for node in pcc.nodes if node["offset"] == 0x12)
  assert issued["inputs"] == {"r0": ["+0xe"], "r1": ["+0xa"], "mem": ["entry", "+0x4", "+0x12"]}, pcc.canonical

  # IBM Z `xc` of a location with itself stores zeros and keeps r15 the frame; STFLE stores the facility
  # list. The facility word therefore reads only those two stores.
  facilities = slice_of(
    "s390x-unknown-linux-gnu",
    [
      "1000: a7 fb ff 40\taghi\t%r15, -192",
      "1004: d7 1f f0 a0 f0 a0\txc\t160(32,%r15), 160(%r15)",
      "100a: 41 10 f0 a0\tla\t%r1, 160(%r15)",
      "100e: a7 09 00 03\tlghi\t%r0, 3",
      "1012: b2 b0 10 00\tstfle\t0(%r1)",
      "1016: e3 10 f0 a8 00 04\tlg\t%r1, 168(%r15)",
      "101c: a7 11 08 00\ttmll\t%r1, 2048",
      "1020: a7 84 00 04\tje\t0x1028",
      "1024: 07 07\tnopr\t%r7",
      "1028: 07 fe\tbr\t%r14",
    ],
    8,
  )
  assert facilities.reasons == [] and facilities.leaves == ["stfle"], (facilities.reasons, facilities.leaves)
  word = next(node for node in facilities.nodes if node["offset"] == 0x16)
  cleared = next(node for node in facilities.nodes if node["offset"] == 0x4)
  assert word["inputs"]["mem"] == ["+0x4", "+0x12"] and cleared["inputs"] == {"r15": ["frame"]}, facilities.canonical


def node_at(result, offset: int) -> dict:
  return next(node for node in result.nodes if node["offset"] == offset)


def atomic_regressions() -> None:
  """Atomic and exclusive accesses: the registers they read and write, and the bytes they can store."""
  # POWER `stdcx.` was hidden by the record-form dot, so a load after it read entry memory. A conditional
  # store writes nothing when the reservation is lost, so both the store and entry memory reach the load.
  conditional = slice_of(
    "powerpc64le-unknown-linux-gnu",
    [
      "1000: ad 21 a0 7c\tstdcx. 5, 0, 4",
      "1004: 00 00 c4 e8\tld 6, 0(4)",
      "1008: 00 00 26 2c\tcmpdi 6, 0",
      "100c: 08 00 82 41\tbeq 0x1014 <f+0x14>",
      "1010: 00 00 00 60\tnop",
      "1014: 20 00 80 4e\tblr",
    ],
    4,
  )
  assert node_at(conditional, 0x4)["inputs"]["mem"] == ["entry", "+0x0"], conditional.canonical
  # `lbarx` is a load: the reservation word is an input, not an unknown effect.
  reserved = slice_of(
    "powerpc64le-unknown-linux-gnu",
    ["1000: 68 28 e0 7c\tlbarx 7, 0, 5", "1004: 00 00 07 2c\tcmpwi 7, 0", "1008: 08 00 82 41\tbeq 0x1010 <f+0x10>", "100c: 00 00 00 60\tnop", "1010: 20 00 80 4e\tblr"],
    3,
  )
  assert reserved.reasons == [] and node_at(reserved, 0x0)["inputs"] == {"r5": ["entry"], "mem": ["entry"]}, reserved.canonical

  aarch64 = "aarch64-unknown-linux-gnu"
  # `ldaddal w1, w2, [x0]` reads w1 and returns the old value in w2; it does not write w1.
  added = slice_of(
    aarch64, ["1000: b8e10002\tldaddal\tw1, w2, [x0]", "1004: 7100003f\tcmp\tw1, #0x0", "1008: 54000040\tb.eq\t0x1010 <f+0x10>", "100c: d503201f\tnop", "1010: d65f03c0\tret"], 3
  )
  assert node_at(added, 0x4)["inputs"]["x1"] == ["entry"], added.canonical
  # `ldaddb` stores one byte, so a 4-byte store before it still reaches a 4-byte load.
  narrow = slice_of(
    aarch64,
    [
      "1000: b9000003\tstr\tw3, [x0]",
      "1004: 38e10002\tldaddb\tw1, w2, [x0]",
      "1008: b9400004\tldr\tw4, [x0]",
      "100c: 7100009f\tcmp\tw4, #0x0",
      "1010: 54000040\tb.eq\t0x1018 <f+0x18>",
      "1014: d503201f\tnop",
      "1018: d65f03c0\tret",
    ],
    5,
  )
  assert node_at(narrow, 0x8)["inputs"]["mem"] == ["+0x0", "+0x4"], narrow.canonical
  # `casal w1, w2, [x0]` returns the old value in w1, and a failed comparison stores nothing.
  swapped = slice_of(
    aarch64,
    [
      "1000: b9000003\tstr\tw3, [x0]",
      "1004: 88e1fc02\tcasal\tw1, w2, [x0]",
      "1008: b9400004\tldr\tw4, [x0]",
      "100c: 6b04003f\tcmp\tw1, w4",
      "1010: 54000040\tb.eq\t0x1018 <f+0x18>",
      "1014: d503201f\tnop",
      "1018: d65f03c0\tret",
    ],
    5,
  )
  assert swapped.reasons == [], swapped.reasons
  assert node_at(swapped, 0xC)["inputs"]["x1"] == ["+0x4"] and node_at(swapped, 0x8)["inputs"]["mem"] == ["+0x0", "+0x4"], swapped.canonical

  # x86 `xadd` returns the old destination in its source register.
  exchanged = slice_of("x86_64-unknown-linux-gnu", branched("1000: f0 48 0f c1 07\tlock xaddq\t%rax, (%rdi)", condition="48 85 c0\ttestq\t%rax, %rax"), 3)
  assert node_at(exchanged, 0x5)["inputs"]["rax"] == ["+0x0"], exchanged.canonical

  riscv = "riscv64gc-unknown-linux-gnu"
  # `amoadd.w a0, a1, (a2)` loads a0 and reads a1 and a2; `sc.w` writes its status. The first operand
  # can be `zero`, which names no register.
  for lines, register, expected in (
    (["1000: 00b6252f\tamoadd.w\ta0, a1, (a2)", "1004: c119\tbeqz\ta0, 0x100a <f+0xa>"], "a0", {"a1": ["entry"], "a2": ["entry"], "mem": ["entry"]}),
    (["1000: 18b626af\tsc.w\ta3, a1, (a2)", "1004: e299\tbnez\ta3, 0x100a <f+0xa>"], "a3", {"a1": ["entry"], "a2": ["entry"]}),
  ):
    result = slice_of(riscv, [*lines, "1006: 0001\tnop", "1008: 0001\tnop", "100a: 8082\tret"], 2)
    assert result.reasons == [] and node_at(result, 0x0)["inputs"] == expected, (register, result.canonical)


def call_regressions() -> None:
  """Every call clobbers the convention's registers and can write escaped memory."""
  # RISC-V prints `jalr ra, 0(a1)` as `jalr a1`, and IBM Z calls through a register with `basr`. Each result
  # comes from the call, not from the value that the register held before it.
  for target, lines, branch in (
    (
      "riscv64gc-unknown-linux-gnu",
      ["1000: 4505\tli\ta0, 0x1", "1002: 9582\tjalr\ta1", "1004: c119\tbeqz\ta0, 0x100a <f+0xa>", "1006: 0001\tnop", "1008: 0001\tnop", "100a: 8082\tret"],
      3,
    ),
    (
      "s390x-unknown-linux-gnu",
      [
        "1000: a7 29 00 01\tlghi\t%r2, 1",
        "1004: 0d e1\tbasr\t%r14, %r1",
        "1006: b9 02 00 22\tltgr\t%r2, %r2",
        "100a: a7 84 00 04\tje\t0x1012",
        "100e: 07 07\tnopr\t%r7",
        "1012: 07 fe\tbr\t%r14",
      ],
      4,
    ),
  ):
    result = slice_of(target, lines, branch)
    assert result.leaves == ["call"] and any(reason.startswith("call result") for reason in result.reasons), (target, result.reasons, result.canonical)
  # AArch64 passes the address of a returned aggregate in x8, so the callee can write that frame slot.
  returned = slice_of(
    "aarch64-unknown-linux-gnu",
    [
      "1000: d10083ff\tsub\tsp, sp, #0x20",
      "1004: b90013ff\tstr\twzr, [sp, #0x10]",
      "1008: 910043e8\tadd\tx8, sp, #0x10",
      "100c: 94000000\tbl\t0x2000 <g>",
      "1010: b94013e0\tldr\tw0, [sp, #0x10]",
      "1014: 34000040\tcbz\tw0, 0x101c <f+0x1c>",
      "1018: d503201f\tnop",
      "101c: d65f03c0\tret",
    ],
    6,
  )
  assert "memory may be written by the call at +0xc" in returned.reasons, returned.reasons

  # x8 escapes only to a callee that reads it. In `private_exponentiate_window_five_bit` (AArch64 Linux, ddf3a965),
  # x8 still holds a frame pointer at `bl memset@plt`, and memset reads x0-x2 (ISO C11 7.24.6.1).
  def framed(callee: str, callee_lines: list[str]):
    lines = [
      "1000: d10083ff\tsub\tsp, sp, #0x20",
      "1004: b90013ff\tstr\twzr, [sp, #0x10]",
      "1008: 910043e8\tadd\tx8, sp, #0x10",
      "100c: 2a1f03e1\tmov\tw1, wzr",
      f"1010: 94000400\tbl\t0x2000 <{callee}>",
      "1014: b94013e0\tldr\tw0, [sp, #0x10]",
      "1018: 34000040\tcbz\tw0, 0x1020 <f+0x20>",
      "101c: d503201f\tnop",
      "1020: d65f03c0\tret",
    ]
    functions = {"f": body(lines), callee: FunctionBody(callee, Path("fixture.binary.disasm.txt"), 0x2000, list(enumerate(callee_lines, start=20)))}
    image = LinkedImage(b"", [Section(".text", 0x1000, 0x2000, None, True, False)], True)
    prepare_linked_image("aarch64-unknown-linux-gnu", functions, image)
    return condition_slice("aarch64-unknown-linux-gnu", functions["f"], image, 7, set(functions))

  stub = ["2000: d00009d0\tadrp\tx16, 0x13f000", "2004: f9465a11\tldr\tx17, [x16, #0xcb0]", "2008: 9132c210\tadd\tx16, x16, #0xcb0", "200c: d61f0220\tbr\tx17"]
  kept = framed("memset@plt", stub)
  assert kept.reasons == [] and node_at(kept, 0x14)["inputs"]["mem"] == ["+0x4"], (kept.reasons, kept.canonical)
  written = framed("g", ["2000: f900011f\tstr\txzr, [x8]", "2004: d65f03c0\tret"])
  assert "memory may be written by the call at +0x10" in written.reasons, written.reasons
  # IBM Z `lax` stores the result of its exclusive or, so a load after it reads that store.
  interlocked = slice_of(
    "s390x-unknown-linux-gnu",
    [
      "1000: eb 23 40 00 00 f7\tlax\t%r2, %r3, 0(%r4)",
      "1006: e3 50 40 00 00 04\tlg\t%r5, 0(%r4)",
      "100c: b9 02 00 55\tltgr\t%r5, %r5",
      "1010: a7 84 00 04\tje\t0x1018",
      "1014: 07 07\tnopr\t%r7",
      "1018: 07 fe\tbr\t%r14",
    ],
    4,
  )
  assert node_at(interlocked, 0x6)["inputs"]["mem"] == ["entry", "+0x0"], interlocked.canonical
  # `csg %r2, %r3, 0(%r4)` returns the old storage in r2 and sets the condition code.
  compared = slice_of(
    "s390x-unknown-linux-gnu", ["1000: eb 23 40 00 00 30\tcsg\t%r2, %r3, 0(%r4)", "1006: a7 84 00 04\tje\t0x100e", "100a: 07 07\tnopr\t%r7", "100e: 07 fe\tbr\t%r14"], 2
  )
  assert compared.reasons == [] and node_at(compared, 0x0)["inputs"] == {"r2": ["entry"], "r3": ["entry"], "r4": ["entry"], "mem": ["entry"]}, compared.canonical


def effect_rule_regressions() -> None:
  """Instructions that the model did not know defined the wrong registers, so a slice stopped at them or passed them."""
  # The SHA-512 rounds read the old destination. An immediate lane permutation overwrites it.
  x86 = "x86_64-unknown-linux-gnu"
  for target, instruction, reads, writes in [
    (x86, "c4 e2 1f cb c8\tvsha512rnds2\t%xmm0, %ymm12, %ymm1", {"v0", "v12", "v1"}, {"v1"}),
    (x86, "c4 62 7f cc f4\tvsha512msg1\t%xmm4, %ymm14", {"v4", "v14"}, {"v14"}),
    (x86, "c4 42 7f cd f5\tvsha512msg2\t%ymm13, %ymm14", {"v13", "v14"}, {"v14"}),
    (x86, "62 f2 ed 48 7e c8\tvpermt2q\t%zmm0, %zmm2, %zmm1", {"v0", "v1", "v2"}, {"v1"}),
    (x86, "62 f1 b5 28 72 c0 13\tvprorq\t$0x13, %ymm0, %ymm9", {"v0"}, {"v9"}),
    (x86, "62 f3 fd 48 00 c1 4e\tvpermq\t$0x4e, %zmm1, %zmm0", {"v1"}, {"v0"}),
    (x86, "62 03 7d 28 39 c1 01\tvextracti32x4\t$0x1, %ymm24, %xmm25", {"v24"}, {"v25"}),
    (x86, "f3 0f 10 c8\tmovss\t%xmm0, %xmm1", {"v0", "v1"}, {"v1"}),
    (x86, "0f 14 d8\tunpcklps\t%xmm0, %xmm3", {"v0", "v3"}, {"v3"}),
    (x86, "0f 16 da\tmovlhps\t%xmm2, %xmm3", {"v2", "v3"}, {"v3"}),
    ("s390x-unknown-linux-gnu", "e7 23 00 00 30 d9\tveclg\t%v2, %v3", {"v2", "v3"}, {"cc"}),
    ("s390x-unknown-linux-gnu", "e7 13 20 10 30 f9\tvchlgs\t%v1, %v3, %v2", {"v3", "v2"}, {"v1", "cc"}),
    ("aarch64-unknown-linux-gnu", "ce7e83a3\tsha512h\tq3, q29, v30.2d", {"v3", "v29", "v30"}, {"v3"}),
    ("aarch64-unknown-linux-gnu", "cec08230\tsha512su0\tv16.2d, v17.2d", {"v16", "v17"}, {"v16"}),
  ]:
    (row,) = decode_lines(body(["1000: " + instruction]))
    assert isa_effects(target)(row, "") == Effects(frozenset(reads), frozenset(writes)), instruction
  # The cache hint leaves storage intact. The extract writes only its selected 16-byte lane.
  hint, extract = decode_lines(body(["1000: 0f 18 0e\tprefetcht0\t(%rsi)", "1003: c4 e3 7d 39 06 01\tvextracti128\t$1, %ymm0, (%rsi)"]))
  assert x86_memory(hint).accesses == (Access(False, "rsi"),)
  assert x86_memory(extract).accesses == (Access(True, "rsi", width=16),)
  store, broadcast = decode_lines(
    body(["1000: 62 f3 7d 48 39 43 04 02\tvextracti32x4\t$0x2, %zmm0, 0x40(%rbx)", "1008: 62 42 7d 28 5a 04 17\tvbroadcasti32x4\t(%r15,%rdx), %ymm24"])
  )
  assert x86_memory(store).accesses == (Access(True, "rbx", displacement=64, width=16),)
  assert x86_memory(broadcast).accesses == (Access(False, "r15", "rdx", width=16),)
  assert isa_effects(x86)(broadcast, "") == Effects(frozenset({"r15", "rdx"}), frozenset({"v24"}), load=True)
  (scalar,) = decode_lines(body(["1000: f3 0f 10 84 24 14 01 00 00\tmovss\t0x114(%rsp), %xmm0"]))
  assert x86_memory(scalar).accesses == (Access(False, "rsp", displacement=0x114, width=4),)
  assert isa_effects(x86)(scalar, "") == Effects(frozenset({"rsp", "v0"}), frozenset({"v0"}), load=True)

  # RV64 Zknh reads rs1 and writes rd. A write to x0 cannot change the branch input.
  for opcode, mnemonic in enumerate(("sha512sum0", "sha512sum1", "sha512sig0", "sha512sig1"), 0x104):
    result = slice_of(
      "riscv64gc-unknown-linux-gnu",
      [
        f"1000: {opcode:03x}59513\t{mnemonic}\ta0, a1",
        f"1004: {opcode:03x}51013\t{mnemonic}\tzero, a0",
        "1008: 00050463\tbeqz\ta0, 0x1010 <f+0x10>",
        "100c: 00000013\tnop",
        "1010: 00008067\tret",
      ],
      3,
    )
    assert result.reasons == [] and result.leaves == ["entry a1"], result.canonical
    assert [node["offset"] for node in result.nodes] == [8, 0], result.canonical

  # Intel SDM Vol. 2: PXOR changes no flag, so the branch tests the compare before it.
  compared = slice_of(x86, ["1000: 48 39 f7\tcmpq\t%rsi, %rdi", "1003: 66 0f ef c1\tpxor\t%xmm1, %xmm0", "1007: 74 01\tje\t0x100a <f+0xa>", "1009: 90\tnop", "100a: c3\tretq"], 3)
  assert compared.reasons == [] and compared.leaves == ["entry rdi", "entry rsi"], compared.canonical

  # An EVEX write mask is read, and without {z} the elements it clears keep the old destination. A compare into a
  # mask register reads neither its old value nor that of the write mask's elements.
  def masked(decoration: str):
    return slice_of(
      x86,
      [
        "1000: c5 f8 92 cf\tkmovw\t%edi, %k1",
        f"1004: 62 f1 dd 49 fb dd\tvpsubq\t%zmm5, %zmm4, %zmm3 {decoration}",
        "100a: 62 f2 e5 48 29 c0\tvpcmpeqq\t%zmm0, %zmm3, %k0",
        "1010: c5 f8 93 c0\tkmovw\t%k0, %eax",
        "1014: 85 c0\ttestl\t%eax, %eax",
        "1016: 74 01\tje\t0x1019 <f+0x19>",
        "1018: 90\tnop",
        "1019: c3\tretq",
      ],
      6,
    )

  merged, zeroed = masked("{%k1}"), masked("{%k1} {z}")
  assert merged.reasons == [] and merged.leaves == ["entry rdi", "entry v0", "entry v3", "entry v4", "entry v5"], merged.canonical
  assert zeroed.leaves == ["entry rdi", "entry v0", "entry v4", "entry v5"], zeroed.canonical

  # Power ISA 3.1 Book I, 7.2: VMX register 2 is VSX register 34, and a vector compare's record form sets CR6. This is
  # the curve-equation test of `ct_entry_p256_ecdh_agree` on POWER at f4f0d6b0: the branch reads the vcmpequb.
  # result, not a register that a call wrote.
  curve = slice_of(
    "powerpc64le-unknown-linux-gnu",
    [
      "1000: 99 1e 54 7c\tlxvd2x 34, 20, 3",
      "1004: 99 1e 64 7c\tlxvd2x 35, 4, 3",
      "1008: 06 14 43 10\tvcmpequb. 2, 3, 2",
      "100c: 08 00 98 41\tbt 24, 0x1014 <f+0x14>",
      "1010: 00 00 00 60\tnop",
      "1014: 20 00 80 4e\tblr",
    ],
    4,
  )
  assert curve.reasons == [] and curve.leaves == ["entry memory", "entry r20", "entry r3", "entry r4"], curve.canonical
  # The RSA HMAC path moves an integer word through an FPR. The branch must depend on the original load.
  word = slice_of(
    "powerpc64le-unknown-linux-gnu",
    [
      "1000: ee 2e 23 7c\tlfiwzx 1, 3, 5",
      "1004: ae 0f 20 7c\tstfiwx 1, 0, 1",
      "1008: 00 00 81 80\tlwz 4, 0(1)",
      "100c: 00 00 04 28\tcmplwi 4, 0",
      "1010: 08 00 82 41\tbeq 0x1018 <f+0x18>",
      "1014: 00 00 00 60\tnop",
      "1018: 20 00 80 4e\tblr",
    ],
    5,
  )
  assert word.reasons == [] and word.leaves == ["entry memory", "entry r3", "entry r5"], word.canonical
  assert node_at(word, 0x8)["inputs"]["mem"] == ["+0x4"], word.canonical
  # LBZUX also writes its base register with the effective address. The slice holds its load too.
  updated = slice_of(
    "powerpc64le-unknown-linux-gnu",
    ["1000: ee 18 86 7c\tlbzux 4, 6, 3", "1004: 40 28 26 7c\tcmpld\t6, 5", "1008: 08 00 82 41\tbeq 0x1010 <f+0x10>", "100c: 00 00 00 60\tnop", "1010: 20 00 80 4e\tblr"],
    3,
  )
  assert updated.leaves == ["entry memory", "entry r3", "entry r5", "entry r6"], updated.canonical

  s390x = "s390x-unknown-linux-gnu"
  # MOVE copies storage, so the reloaded word also depends on the bytes that MVC reads.
  copied = slice_of(
    s390x,
    [
      "1000: d2 07 f0 a0 20 00\tmvc\t160(8,%r15), 0(%r2)",
      "1006: e3 10 f0 a0 00 04\tlg\t%r1, 160(%r15)",
      "100c: b9 02 00 11\tltgr\t%r1, %r1",
      "1010: a7 84 00 04\tje\t0x1018",
      "1014: 07 07\tnopr\t%r7",
      "1018: 07 fe\tbr\t%r14",
    ],
    4,
  )
  assert copied.reasons == [] and copied.leaves == ["entry memory", "entry r2"], copied.canonical
  # Floating-point register 8 is the high doubleword of vector register 8.
  spilled = slice_of(
    s390x,
    [
      "1000: 68 80 20 00\tld\t%f8, 0(%r2)",
      "1004: e7 18 00 00 30 21\tvlgvg\t%r1, %v8, 0",
      "100a: b9 02 00 11\tltgr\t%r1, %r1",
      "100e: a7 84 00 04\tje\t0x1016",
      "1012: 07 07\tnopr\t%r7",
      "1016: 07 fe\tbr\t%r14",
    ],
    4,
  )
  assert spilled.reasons == [] and node_at(spilled, 0x4)["inputs"]["v8"] == ["+0x0"], spilled.canonical

  # EXECUTE RELATIVE LONG runs its template: here MVC 0(%r2), 0(%r3), whose length comes from r1. The reload reads
  # the bytes that it copies.
  text, island = 0x10000, 0x30000
  executed = FunctionBody(
    "f",
    Path("fixture.binary.disasm.txt"),
    text,
    list(
      enumerate(
        [
          f"{text:x}: c6 10 {((island - text) // 2).to_bytes(4, 'big').hex(' ')}\texrl\t%r1, 0x{island:x}",
          f"{text + 0x6:x}: e3 40 20 00 00 04\tlg\t%r4, 0(%r2)",
          f"{text + 0xC:x}: b9 02 00 44\tltgr\t%r4, %r4",
          f"{text + 0x10:x}: a7 84 00 04\tje\t0x{text + 0x18:x}",
          f"{text + 0x14:x}: 07 07\tnopr\t%r7",
          f"{text + 0x18:x}: 07 fe\tbr\t%r14",
        ],
        start=1,
      )
    ),
  )
  image = LinkedImage(bytes.fromhex("d20020003000"), [Section(".text", text, 0x100, None, True, False), Section(".rodata", island, 6, 0, False, False)], True)
  prepare_linked_image(s390x, {"f": executed}, image)
  run = condition_slice(s390x, executed, image, 4, {"f"})
  assert run.reasons == [] and run.leaves == ["entry memory", "entry r1", "entry r2", "entry r3"], run.canonical


def shift(line: str, by: int) -> str:
  """Move one fixture line, and a local branch target in it, `by` bytes later."""
  address, rest = line.split(":", 1)
  moved = f"{int(address, 16) + by:x}:{rest}"
  return re.sub(r"0x([0-9a-f]+) <f\+0x([0-9a-f]+)>", lambda match: f"0x{int(match.group(1), 16) + by:x} <f+0x{int(match.group(2), 16) + by:x}>", moved)


if __name__ == "__main__":
  main()
