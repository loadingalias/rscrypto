"""Regression tests for the linked-frame review, using synthetic disassembly."""

from __future__ import annotations

import dataclasses
import json
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path

from frames import (
  ARCHES,
  PREPARATION_ROOTS,
  WHOLE_CALL_GROUPS,
  Allowances,
  Boundary,
  Image,
  Report,
  apply_budgets,
  load_allowances,
  load_budgets,
  parse_disassembly,
  parse_dynamic_symbols,
  parse_frame_remarks,
  parse_import_slots,
  parse_indirect_symbols,
  parse_stack_sizes,
  parse_symbols,
  review,
  review_preparation,
  scrub_words,
  scrubbed_work,
  stack_budget,
  updated_budgets,
  whole_call_roots,
)

WORKER = "rscrypto::fixture::worker"
SCRUB = "rscrypto::fixture::scrub_dead_stack::<256>"
CALLER = "rscrypto::fixture::hash"


def boundary(directory: Path, words: int = 256) -> Boundary:
  source = directory / "fixture.rs"
  source.write_text(f"const STACK_SCRUB_WORDS: usize = {words};\n")
  return Boundary(name="fixture", workers=re.compile(rf"^{re.escape(WORKER)}$"), source=source, constant="STACK_SCRUB_WORDS", scrub="rscrypto::fixture::scrub_dead_stack")


def program(
  target: str, functions: Sequence[tuple[int, str, int | None, list[str]]], dynamic: str = "", imports: dict[int, str] | None = None, image: Image | None = None
):
  """Build a program from (address, name, frame, instruction lines) tuples.

  Names double as mangled and demangled symbols, which the review accepts. An ELF program names its imports in the
  `dynamic` relocations. The `image` holds its jump tables.
  """
  symbols = {address: (name, name) for address, name, _, _ in functions if not name.endswith("@plt")}
  sizes = {name: frame for _, name, frame, _ in functions if frame is not None}
  lines = []
  for address, name, _, body in functions:
    lines.append(f"{address:016x} <{name}>:")
    lines.extend(body)
    lines.append("")
  return parse_disassembly(target, "\n".join(lines), symbols, sizes, parse_dynamic_symbols(dynamic) if imports is None else imports, image)


def worker_report(report: Report) -> dict:
  return report["boundaries"][0]["workers"][0]


def test_s390x_detection_is_reported_not_dropped(directory: Path) -> None:
  functions = [
    (0x1000, CALLER, 160, ["    1000:      \tbrasl\t%r14, 0x2000", "    1006:      \tbrasl\t%r14, 0x3000", "    100c:      \tbr\t%r14"]),
    (0x2000, WORKER, 816, ["    2000:      \tbrasl\t%r14, 0x4000", "    2006:      \tbrasl\t%r14, 0x5000", "    200c:      \tbr\t%r14"]),
    (0x3000, SCRUB, 2208, ["    3000:      \tbr\t%r14"]),
    (0x4000, "rscrypto::keccak::keccakf_portable", 400, ["    4000:      \tbr\t%r14"]),
    (
      0x5000,
      "<rscrypto::platform::detect::atomic_cache::Cache>::initialize::<rscrypto::platform::detect::detect_with_override>",
      192,
      ["    5000:      \tbrasl\t%r14, 0x6000", "    5006:      \tbr\t%r14"],
    ),
    (0x6000, "<core::fmt::Formatter>::write_fmt", None, ["    6000:      \tbasr\t%r14, %r1"]),
  ]
  report = review(program("s390x-unknown-linux-gnu", functions), [boundary(directory)])
  worker = worker_report(report)
  assert not report["passed"]
  assert worker["depth"] == 816 + 400, worker
  assert len(worker["detection"]) == 1 and "platform::detect" in worker["detection"][0][-1]
  assert [item["reason"] for item in worker["unbounded"]] == ["no frame record", "indirect"], worker["unbounded"]
  assert worker["callers"] == [CALLER]


def test_detection_free_worker_passes(directory: Path) -> None:
  functions = [
    (0x1000, CALLER, 160, ["    1000:      \tbrasl\t%r14, 0x2000", "    1006:      \tbrasl\t%r14, 0x3000"]),
    # The compiler's trap is a jump into its own second half.
    (0x2000, WORKER, 816, ["    2000:      \tbrasl\t%r14, 0x4000", "    2006:      \tjne\t0x2008", "    200c:      \tjg\t0x2000"]),
    (0x3000, SCRUB, 2208, ["    3000:      \tbr\t%r14"]),
    (0x4000, "rscrypto::keccak::keccakf_portable", 400, ["    4000:      \tbr\t%r14"]),
  ]
  report = review(program("s390x-unknown-linux-gnu", functions), [boundary(directory)])
  assert report["passed"], report


def test_depth_beyond_scrub_fails(directory: Path) -> None:
  functions = [
    (0x1000, CALLER, 160, ["    1000:      \tbrasl\t%r14, 0x2000", "    1006:      \tbrasl\t%r14, 0x3000"]),
    (0x2000, WORKER, 1500, ["    2000:      \tbrasl\t%r14, 0x4000"]),
    (0x3000, SCRUB, 2208, ["    3000:      \tbr\t%r14"]),
    (0x4000, "rscrypto::keccak::keccakf_portable", 600, ["    4000:      \tbr\t%r14"]),
  ]
  report = review(program("s390x-unknown-linux-gnu", functions), [boundary(directory)])
  assert worker_report(report)["depth"] == 2100
  assert any("exceeds" in problem for problem in worker_report(report)["problems"])


def test_caller_without_scrub_and_recursion_fail(directory: Path) -> None:
  functions = [
    (0x1000, CALLER, 160, ["    1000:      \tbrasl\t%r14, 0x2000", "    1006:      \tbrasl\t%r14, 0x3000"]),
    (0x1800, "rscrypto::fixture::unscrubbed", 160, ["    1800:      \tbrasl\t%r14, 0x2000"]),
    (0x2000, WORKER, 100, ["    2000:      \tbrasl\t%r14, 0x2000"]),
    (0x3000, SCRUB, 2208, ["    3000:      \tbr\t%r14"]),
  ]
  worker = worker_report(review(program("s390x-unknown-linux-gnu", functions), [boundary(directory)]))
  assert any("rscrypto::fixture::unscrubbed" in problem for problem in worker["problems"]), worker
  assert [item["reason"] for item in worker["unbounded"]] == ["recursion"], worker


def test_power_local_entries_returns_and_red_zone(directory: Path) -> None:
  functions = [
    (0x1000, CALLER, 112, ["    1000:      \tbl 0x2008 <worker+0x8>", "    1004:      \tbl 0x3008 <scrub+0x8>", "    1008:      \tblr"]),
    (0x2000, WORKER, 496, ["    2008:      \tbl 0x4008 <leaf+0x8>", "    200c:      \tbl 0x9000 <__plt_memcpy>", "    2010:      \tbeqlr", "    2014:      \tblr"]),
    (0x3000, SCRUB, 2080, ["    3008:      \tblr"]),
    (0x4000, "rscrypto::keccak::keccakf_portable", 0, ["    4008:      \tblr"]),
    (0x9000, "__plt_memcpy", None, ["    9000:      \tb 0x9100"]),
  ]
  worker = worker_report(review(program("powerpc64le-unknown-linux-gnu", functions), [boundary(directory)]))
  # A frameless leaf may still use the 288-byte protected zone.
  assert worker["depth"] == 496 + 288, worker
  assert worker["assumptions"] == ["memcpy: external leaf, frame 0 + red zone"], worker
  assert not worker["problems"], worker

  indirect = [
    (0x1000, CALLER, 112, ["    1000:      \tbl 0x2008 <worker+0x8>", "    1004:      \tbl 0x3008 <scrub+0x8>"]),
    (0x2000, WORKER, 96, ["    2008:      \tbctrl"]),
    (0x3000, SCRUB, 2080, ["    3008:      \tblr"]),
  ]
  worker = worker_report(review(program("powerpc64le-unknown-linux-gnu", indirect), [boundary(directory)]))
  assert [item["reason"] for item in worker["unbounded"]] == ["indirect"], worker


def test_riscv_auipc_pairs_labels_and_returns(directory: Path) -> None:
  functions = [
    (0x10000, CALLER, 32, ["   10000:      \tauipc\tra, 0x1", "   10004:      \tjalr\t0x0(ra) <worker>", "   10008:      \tjal\t0x30000 <scrub>", "   1000c:      \tret"]),
    (
      0x11000,
      WORKER,
      464,
      [
        "   11000:      \tauipc\tra, 0xfffff",
        "0000000000011004 <.Lpcrel_hi1>:",
        "   11004:      \tjalr\t-0x4(ra) <memset@plt>",
        "   11008:      \tauipc\tt1, 0x1f",
        "   1100c:      \tjr\t-0xc(t1) <leaf>",
      ],
    ),
    (0x30000, SCRUB, 2064, ["   30000:      \tret"]),
    (0x0FFFC, "memset@plt", None, ["    fffc:      \tjr\tt3"]),
    (0x2FFFC, "rscrypto::keccak::keccakf_portable", 320, ["   2fffc:      \tret"]),
  ]
  report = review(program("riscv64gc-unknown-linux-gnu", functions), [boundary(directory)])
  worker = worker_report(report)
  # The negative auipc immediate reaches the PLT stub below the worker, and the
  # tail call through t1 replaces the worker's frame with the leaf's.
  assert worker["assumptions"] == ["memset: external leaf, frame 0 + red zone"], worker
  assert worker["deepest_path"] == [WORKER], worker
  assert worker["depth"] == 464, worker
  assert worker["callers"] == [CALLER], worker
  assert report["passed"], report

  stale = [
    (0x10000, CALLER, 32, ["   10000:      \tauipc\tra, 0x1", "   10004:      \tjalr\t0x0(ra)", "   10008:      \tjal\t0x30000"]),
    (0x11000, WORKER, 64, ["   11000:      \tauipc\ta5, 0x10", "   11004:      \tld\ta5, 0x8(a5)", "   11008:      \tjalr\ta5"]),
    (0x30000, SCRUB, 2064, ["   30000:      \tret"]),
  ]
  worker = worker_report(review(program("riscv64gc-unknown-linux-gnu", stale), [boundary(directory)]))
  assert [item["reason"] for item in worker["unbounded"]] == ["indirect"], worker


def test_x86_got_imports_call_slots_and_red_zone(directory: Path) -> None:
  dynamic = "OFFSET           TYPE                     VALUE\n0000000000009000 R_X86_64_GLOB_DAT        memcpy@GLIBC_2.14\n0000000000009008 R_X86_64_GLOB_DAT        getauxval\n0000000000009010 R_X86_64_RELATIVE        *ABS*+0x51d50"
  functions = [
    (0x1000, CALLER, 24, ["    1000:      \tcallq\t0x2000 <worker>", "    1005:      \tcallq\t0x3000 <scrub>", "    100a:      \tretq"]),
    (
      0x2000,
      WORKER,
      472,
      ["    2000:      \tcallq\t*0x7000(%rip)           # 0x9000 <write+0x9000>", "    2006:      \tjne\t0x2000 <worker>", "    2008:      \tcallq\t0x4000 <leaf>"],
    ),
    (0x3000, SCRUB, 1920, ["    3000:      \tretq"]),
    (0x4000, "rscrypto::keccak::keccakf_portable", 200, ["    4000:      \tretq"]),
  ]
  report = review(program("x86_64-unknown-linux-gnu", functions, dynamic), [boundary(directory)])
  worker = worker_report(report)
  # Caller's return slot, worker frame, leaf return slot, leaf frame, red zone.
  assert worker["depth"] == 8 + 472 + 8 + 200 + 128, worker
  assert worker["assumptions"] == ["memcpy: external leaf, frame 0 + red zone"], worker
  # The 1,920-byte scrub frame keeps 128 bytes of its buffer in the red zone.
  assert report["passed"], report

  functions[1] = (0x2000, WORKER, 64, ["    2000:      \tcallq\t*0x7008(%rip)           # 0x9008 <write+0x9008>"])
  worker = worker_report(review(program("x86_64-unknown-linux-gnu", functions, dynamic), [boundary(directory)]))
  assert worker["unbounded"] == [{"reason": "external", "path": [WORKER, "getauxval"], "address": "0x2000"}], worker
  assert worker["detection"] == [[WORKER, "getauxval"]], worker


def test_x86_register_held_imports(directory: Path) -> None:
  dynamic = "0000000000009000 R_X86_64_GLOB_DAT        memcpy\n0000000000009008 R_X86_64_GLOB_DAT        memset"
  caller = (0x1000, CALLER, 24, ["    1000:      \tcallq\t0x2000 <worker>", "    1005:      \tcallq\t0x3000 <scrub>"])
  scrub = (0x3000, SCRUB, 1920, ["    3000:      \tretq"])
  leaf = (0x4000, "rscrypto::keccak::keccakf_portable", 64, ["    4000:      \tretq"])
  panic = (0x5000, "core::slice::index::slice_index_fail", 8, ["    5000:      \tud2"])

  def worker(*body: str) -> dict:
    functions = [caller, (0x2000, WORKER, 128, list(body)), scrub, leaf, panic]
    return worker_report(review(program("x86_64-unknown-linux-gnu", functions, dynamic), [boundary(directory)]))

  load = "    2000:      \tmovq\t0x7000(%rip), {}     # 0x9000 <write+0x9000>"
  # A callee-saved register keeps the import across calls.
  held = worker(load.format("%r12"), "    2007:      \tcallq\t*%r12", "    200a:      \tcallq\t0x4000 <leaf>", "    200f:      \tcallq\t*%r12")
  assert not held["unbounded"] and held["assumptions"] == ["memcpy: external leaf, frame 0 + red zone"], held
  # Overwriting the register, or a call clobbering a caller-saved one, ends it.
  overwritten = worker(load.format("%r12"), "    2007:      \tmovq\t%rax, %r12", "    200a:      \tcallq\t*%r12")
  assert [item["reason"] for item in overwritten["unbounded"]] == ["indirect"], overwritten
  clobbered = worker(load.format("%rax"), "    2007:      \tcallq\t0x4000 <leaf>", "    200c:      \tcallq\t*%rax")
  assert [item["reason"] for item in clobbered["unbounded"]] == ["indirect"], clobbered
  partial = worker(load.format("%r12"), "2007: movl %eax, %r12d", "200a: callq *%r12")
  assert [item["reason"] for item in partial["unbounded"]] == ["indirect"], partial
  # A load dominating the entire loop remains proved at both calls. Clearing
  # every join would hide this real import behind an unnecessary unknown edge.
  loop = worker(load.format("%r12"), "2007: callq *%r12", "200a: jne 0x2007", "200c: callq *%r12")
  assert not loop["unbounded"] and loop["assumptions"] == ["memcpy: external leaf, frame 0 + red zone"], loop
  copied = worker(load.format("%r12"), "2007: movq %r12, %r13", "200a: movl %eax, %r12d", "200d: callq *%r13")
  assert not copied["unbounded"] and copied["assumptions"] == ["memcpy: external leaf, frame 0 + red zone"], copied
  # LLVM may copy the held import into a caller-saved register for the last call
  # (x86-64 ML-KEM key generation: `movq %rbx, %rax` ... `callq *%rax`), or load
  # the GOT slot into one directly. Explicit-destination instructions keep it.
  for body in (
    (load.format("%rbx"), "2007: callq *%rbx", "2009: movq %rbx, %rax", "200c: leaq 0x7c0(%rsp), %rbx", "2014: movl $0x300, %edx", "2019: xorl %esi, %esi", "201b: callq *%rax"),
    (load.format("%r8"), "2007: leaq 0x10(%rsp), %rdi", "200c: callq *%r8"),
    (load.format("%rax"), "2007: cmovbq %rcx, %rsi", "200b: setb %r11b", "200f: callq *%rax"),
  ):
    held = worker(*body)
    assert not held["unbounded"] and held["assumptions"] == ["memcpy: external leaf, frame 0 + red zone"], held
  # An implicit writer, a call, or a partial write between the copy and the call ends the proof.
  for between in ("200c: mulq %rcx", "200c: cqto", "200c: callq 0x4000 <leaf>", "200c: movl %ecx, %eax", "200c: movb $0x1, %ah", "200c: cmovbq %rcx, %rax", "200c: setb %al"):
    lost = worker(load.format("%rbx"), "2007: callq *%rbx", "2009: movq %rbx, %rax", between, "2011: callq *%rax")
    assert [item["reason"] for item in lost["unbounded"]] == ["indirect"], (between, lost)
  # LLVM places an unrelated block after the call of a panic, which does not return. A function that returns falls through.
  for callee, reasons in (("0x5000 <slice_index_fail>", []), ("0x4000 <leaf>", ["indirect"])):
    after = worker(load.format("%r12"), "2007: jne 0x2011", "2009: movq %rax, %r12", f"200c: callq {callee}", "2011: callq *%r12")
    assert [item["reason"] for item in after["unbounded"]] == reasons, (callee, after)
  # A 128-bit product writes only `%rax` and `%rdx`.
  multiplied = worker(load.format("%rcx"), "2007: mulq %rbp", "200a: callq *%rcx")
  assert not multiplied["unbounded"], multiplied
  # Two paths can load two imports. The call then reaches one of them.
  joined = worker("2000: jne 0x2009", "2002: movq 0x6ffe(%rip), %r12 # 0x9000", "2007: jmp 0x2010", "2009: movq 0x6fff(%rip), %r12 # 0x9008", "2010: callq *%r12")
  assert not joined["unbounded"] and [name.partition(":")[0] for name in joined["assumptions"]] == ["memcpy", "memset"], joined


def test_cleanup_that_only_the_unwinder_enters_does_not_count(directory: Path) -> None:
  def worker(*body: str) -> dict:
    functions = [
      (0x1000, CALLER, 32, ["1000: bl 0x2000", "1004: bl 0x3000"]),
      (0x2000, WORKER, 128, [*body, "2010: bl 0x5000 <drop>", "2014: bl 0x6000 <_Unwind_Resume@plt>"]),
      (0x3000, SCRUB, 2064, ["3000: ret"]),
      (0x4000, "core::panicking::panic_bounds_check", 32, ["4000: brk #0x1"]),
      (0x5000, "rscrypto::fixture::drop", 64, ["5000: ret"]),
      (0x6000, "_Unwind_Resume@plt", None, ["6000: br x17"]),
    ]
    return worker_report(review(program("aarch64-unknown-linux-gnu", functions), [boundary(directory)]))

  dropped = worker("2000: cbz x0, 0x2008", "2004: ret", "2008: bl 0x4000 <panic>")
  assert dropped["depth"] == 128 and not dropped["problems"], dropped
  # A reached block, and each block of a function with an unknown jump, counts.
  for body in (["2000: cbz x0, 0x2010", "2004: ret"], ["2000: cbz x0, 0x2008", "2004: ret", "2008: br x8"]):
    kept = worker(*body)
    assert kept["depth"] == 128 + 64 and "external" in {item["reason"] for item in kept["unbounded"]}, kept


def test_aarch64_leaf_assembly_frames(directory: Path) -> None:
  def quad(*body: str) -> dict:
    functions = [
      (0x1000, CALLER, 32, ["    1000:      \tbl\t0x2000 <worker>", "    1004:      \tbl\t0x3000 <scrub>"]),
      (0x2000, WORKER, 1888, ["    2000:      \tbl\t0x5000 <kernel>", "    2004:      \tret"]),
      (0x3000, SCRUB.replace("256", "512"), 4112, ["    3000:      \tret"]),
      (0x5000, "rscrypto_blake3_hash4_chunks_aarch64_sve2", None, list(body)),
    ]
    return worker_report(review(program("aarch64-unknown-linux-gnu", functions), [boundary(directory, words=512)]))

  derived = quad(
    "    5000:      \tsub\tsp, sp, #0x60",
    "    5004:      \tstp\td8, d9, [sp]",
    "    5008:      \tstp\tx29, x30, [sp, #-16]!",
    "    500c:      \tadd\tsp, sp, #0x70",
    "    5010:      \tmov\tsp, sp",
    "    5014:      \tret",
  )
  assert derived["depth"] == 1888 + 96 + 16 and not derived["problems"], derived
  assert derived["assumptions"] == ["rscrypto_blake3_hash4_chunks_aarch64_sve2: leaf assembly frame 112 B"], derived
  for body in (["    5000:      \tmov\tsp, x9"], ["    5000:      \tsub\tsp, sp, x9"], ["    5000:      \tbl\t0x2000"]):
    unknown = quad(*body, "    5004:      \tret")
    assert any(item["reason"] in {"no frame record", "recursion"} for item in unknown["unbounded"]), unknown


def test_s390x_runtime_leaf_without_a_record(directory: Path) -> None:
  def shift(*body: str) -> dict:
    functions = [
      (0x1000, CALLER, 160, ["    1000:      \tbrasl\t%r14, 0x2000", "    1006:      \tbrasl\t%r14, 0x3000", "    100c:      \tbr\t%r14"]),
      (0x2000, WORKER, 816, ["    2000:      \tbrasl\t%r14, 0x4000", "    2006:      \tbr\t%r14"]),
      (0x3000, SCRUB, 2208, ["    3000:      \tbr\t%r14"]),
      (0x4000, "__lshrti3", None, ["    4000:      \tlg\t%r0, 0(%r3)", *body, "    4016:      \tbr\t%r14", "    4018:      \tnopr\t%r7"]),
    ]
    return worker_report(review(program("s390x-unknown-linux-gnu", functions), [boundary(directory)]))

  # The load restores the stack pointer from the area where the function saved it.
  for frame, body in ((0, ["4006: srlg %r1, %r0, 0(%r4)", "400c: stg %r1, 8(%r2)"]), (160, ["4006: aghi %r15, -160", "400c: lmg %r14, %r15, 272(%r15)"])):
    leaf = shift(*body)
    assert leaf["depth"] == 816 + frame and not leaf["problems"], leaf
    assert leaf["assumptions"] == [f"__lshrti3: leaf assembly frame {frame} B"], leaf
  # Each of these can move the stack pointer; the last two do not name it.
  for instruction in ("lgr %r15, %r1", "lmg %r13, %r1, 0(%r2)", "mlgr %r14, %r3"):
    unknown = shift(f"4006: {instruction}")
    assert [item["reason"] for item in unknown["unbounded"]] == ["no frame record"], unknown


def test_power_and_riscv_frames_without_a_record() -> None:
  # The precompiled standard library has no records.
  def call(target: str, body: list[str]) -> int | None:
    enter = {"powerpc64le-unknown-linux-gnu": "1000: bl 0x2000", "riscv64gc-unknown-linux-gnu": "1000: jal 0x2000"}[target]
    return whole_call(target, [(0x1000, "prepare", 32, [enter, body[-1].replace("2008", "1004")]), (0x2000, "core::fixture::leaf", None, body)])["owned_bound_bytes"]

  power, riscv = ["2000: stdu 1, -112(1)", "2004: addi 1, 1, 112", "2008: blr"], ["2000: addi sp, sp, -0x30", "2004: addi sp, sp, 0x30", "2008: ret"]
  # A frameless leaf of POWER may also use the 288-byte protected zone.
  assert call("powerpc64le-unknown-linux-gnu", power) == 32 + 112 + 288
  assert call("riscv64gc-unknown-linux-gnu", riscv) == 32 + 0x30
  for growth in ("stdux 1, 1, 4", "mr 1, 31"):
    assert call("powerpc64le-unknown-linux-gnu", [f"2000: {growth}", *power[1:]]) is None, growth
  for growth in ("sub sp, sp, a0", "mv sp, s0"):
    assert call("riscv64gc-unknown-linux-gnu", [f"2000: {growth}", *riscv[1:]]) is None, growth


def test_aarch64_tail_scrub_counts_the_caller_frame(directory: Path) -> None:
  def tail(caller_frame: int) -> dict:
    functions = [
      (0x1000, CALLER, caller_frame, ["    1000:      \tbl\t0x2000 <worker>", "    1004:      \tadd\tsp, sp, #0xc0", "    1008:      \tb\t0x3000 <scrub>"]),
      (0x2000, WORKER, 1648, ["    2000:      \tret"]),
      (0x3000, SCRUB, 2064, ["    3000:      \tret"]),
    ]
    return worker_report(review(program("aarch64-unknown-linux-gnu", functions), [boundary(directory)]))

  # The scrub runs from the caller's entry, so the caller frame plus the worker must fit.
  covered = tail(192)
  assert not covered["problems"] and covered["tail_scrubbed_callers"] == [CALLER], covered
  oversized = tail(512)
  assert any("frame 512 + depth 1648 exceeds" in problem for problem in oversized["problems"]), oversized
  assert oversized["tail_scrubbed_callers"] == [], oversized


def test_worker_that_calls_a_worker_needs_the_outer_scrub(directory: Path) -> None:
  outer = "rscrypto::fixture::outer_worker"
  nested = dataclasses.replace(boundary(directory), workers=re.compile(rf"^(?:{re.escape(WORKER)}|{re.escape(outer)})$"))

  def problems(scrubbed: bool) -> list[str]:
    scrub = ["    1004:      \tbl\t0x3000 <scrub>"] if scrubbed else []
    functions = [
      (0x1000, CALLER, 32, ["    1000:      \tbl\t0x2000 <outer>", *scrub]),
      (0x2000, outer, 128, ["    2000:      \tbl\t0x4000 <worker>"]),
      (0x3000, SCRUB, 2064, ["    3000:      \tret"]),
      (0x4000, WORKER, 128, ["    4000:      \tret"]),
    ]
    report = review(program("aarch64-unknown-linux-gnu", functions), [nested])
    return [problem for worker in report["boundaries"][0]["workers"] for problem in worker["problems"]]

  assert problems(scrubbed=True) == []
  assert problems(scrubbed=False) == [f"callers without the scrub: {CALLER}"]


def test_closure_between_the_scrub_and_a_worker_is_a_worker(directory: Path) -> None:
  closure = f"{CALLER}::{{closure#1}}"

  def reviewed(frame: int, scrubbed: bool) -> tuple[list[int], list[str]]:
    scrub = ["    1004:      \tbl\t0x3000 <scrub>"] if scrubbed else []
    functions = [
      (0x1000, CALLER, 32, ["    1000:      \tbl\t0x2000 <closure>", *scrub]),
      (0x2000, closure, frame, ["    2000:      \tbl\t0x4000 <worker>", "    2004:      \tret"]),
      (0x3000, SCRUB, 2064, ["    3000:      \tret"]),
      (0x4000, WORKER, 128, ["    4000:      \tret"]),
    ]
    workers = review(program("aarch64-unknown-linux-gnu", functions), [boundary(directory)])["boundaries"][0]["workers"]
    return [worker["depth"] for worker in workers], [problem for worker in workers for problem in worker["problems"]]

  assert reviewed(64, scrubbed=True) == ([128, 192], [])
  assert reviewed(1936, scrubbed=True) == ([128, 2064], ["depth 2064 exceeds the 2048-byte scrub"])
  assert reviewed(64, scrubbed=False) == ([128, 192], [f"callers without the scrub: {CALLER}"])


def test_jump_to_a_worker_needs_the_scrub(directory: Path) -> None:
  # The scrub of the first call cannot clear what the second one leaves.
  functions = [
    (0x1000, CALLER, 32, ["    1000:      \tbl\t0x2000 <worker>", "    1004:      \tbl\t0x3000 <scrub>", "    1008:      \tb\t0x2000 <worker>"]),
    (0x2000, WORKER, 128, ["    2000:      \tret"]),
    (0x3000, SCRUB, 2064, ["    3000:      \tret"]),
  ]
  worker = worker_report(review(program("aarch64-unknown-linux-gnu", functions), [boundary(directory)]))
  assert worker["problems"] == [f"callers without the scrub: {CALLER}"], worker


def test_shared_workers_are_reviewed_below_each_scrub(directory: Path) -> None:
  helper, inner = (f"rscrypto::fixture::{name}" for name in ("helper", "inner"))
  operation = "rscrypto::backend::stack::scrubbed::worker::<2048, (), rscrypto::fixture::sign::{closure#0}>"
  shared = dataclasses.replace(boundary(directory), shared=True)

  def reviewed(helper_frame: int, scrub: str = "    1008:      \tbl\t0x3000 <scrub>") -> dict:
    functions = [
      # Two paths need this scrub: the direct call, and the call through the helper. The inner function has
      # its own scrub. The scrub of the operation covers its deep path, also below a function that scrubs less.
      (0x1000, CALLER, 32, ["    1000:      \tbl\t0x2000 <worker>", "    1004:      \tbl\t0x4000 <helper>", scrub, "    100c:      \tbl\t0x6000 <operation>"]),
      (0x2000, WORKER, 128, ["    2000:      \tret"]),
      (0x3000, SCRUB, 2064, ["    3000:      \tret"]),
      (0x4000, helper, helper_frame, ["    4000:      \tbl\t0x2000 <worker>", "    4004:      \tbl\t0x5000 <inner>", "    4008:      \tbl\t0x8000 <detect>", "    400c:      \tret"]),
      (0x5000, inner, 4096, ["    5000:      \tbl\t0x2000 <worker>", "    5004:      \tbl\t0x3000 <scrub>"]),
      (0x6000, operation, 4096, ["    6000:      \tbl\t0x7000 <deep>", "    6004:      \tbl\t0x3000 <scrub>", "    6008:      \tret"]),
      (0x7000, "rscrypto::fixture::deep", 4096, ["    7000:      \tbl\t0x7800 <deeper>", "    7004:      \tbl\t0x3000 <scrub>", "    7008:      \tret"]),
      (0x7800, "rscrypto::fixture::deeper", 4096, ["    7800:      \tbl\t0x2000 <worker>", "    7804:      \tret"]),
      (0x8000, "rscrypto::platform::detect::detect_uncached", 64, ["    8000:      \tret"]),
    ]
    return review(program("aarch64-unknown-linux-gnu", functions), [shared])["boundaries"][0]

  fits = reviewed(64)
  assert fits["passed"], fits
  assert {worker["worker"]: worker["depth"] for worker in fits["workers"]} == {WORKER: 128, helper: 192}, fits
  deep = reviewed(2000)
  assert [worker["problems"] for worker in deep["workers"]] == [[], ["depth 2128 exceeds the 2048-byte scrub"]], deep
  # Without a scrub at the caller, only the inner function is left to review.
  unscrubbed = reviewed(64, scrub="    1008:      \tnop")
  assert {worker["worker"] for worker in unscrubbed["workers"]} == {WORKER}, unscrubbed


def test_scrubbed_workers_fit_the_words_in_their_names() -> None:
  def name(words: int, module: str) -> str:
    return f"rscrypto::backend::stack::scrubbed::worker::<{words}, (), rscrypto::{module}::sign::{{closure#0}}>"

  def reviewed(target: str, functions: list[tuple[int, str, int | None, list[str]]], library: Sequence[str] = ()) -> list[tuple[str, int, list[str]]]:
    boundaries = review(program(target, functions), [], library=library)["boundaries"]
    return [(worker["worker"], worker["depth"], worker["problems"]) for boundary in boundaries for worker in boundary["workers"]] + [
      ("", 0, boundary["problems"]) for boundary in boundaries if boundary["problems"]
    ]

  outer, nested = name(256, "auth::rsa"), name(512, "aead::aes")
  scrub = "rscrypto::backend::stack::scrub_dead_stack::<{}>".format

  def operation(frame: int, sizes: Sequence[int] = (256,), libc: str = "malloc") -> list[tuple[str, int, list[str]]]:
    calls = [f"    {0x1004 + 4 * index:x}:      \tbl\t{address:#x} <scrub>" for index, address in enumerate({256: 0x3000, 128: 0x3800}[words] for words in sizes)]
    functions = [
      (0x1000, CALLER, 32, ["    1000:      \tbl\t0x2000 <outer>", *calls]),
      # The nested worker is deeper than the outer scrub, but its own scrub runs when it returns.
      (0x2000, outer, frame, ["    2000:      \tbl\t0x4000 <nested>", "    2004:      \tbl\t0x5000 <scrub>", "    2008:      \tbl\t0x6000 <libc>", "    200c:      \tret"]),
      (0x3000, scrub(256), 2064, ["    3000:      \tret"]),
      (0x3800, scrub(128), 1040, ["    3800:      \tret"]),
      (0x4000, nested, 3000, ["    4000:      \tret"]),
      (0x5000, scrub(512), 4112, ["    5000:      \tret"]),
      (0x6000, f"{libc}@plt", None, ["    6000:      \tret"]),
    ]
    return reviewed("aarch64-unknown-linux-gnu", functions)

  # An allocator call can save registers in the 512 bytes below the frame. A memory routine saves none.
  assert operation(1000) == [(outer, 1512, []), (nested, 3000, [])]
  assert operation(2000, libc="memcpy") == [(outer, 2000, []), (nested, 3000, [])]
  assert operation(1600)[0] == (outer, 2112, ["depth 2112 exceeds the 2048-byte scrub"])
  # The caller needs the scrub of the name. LLVM can merge two workers, and then the caller keeps its own size.
  assert operation(1000, sizes=())[0] == (outer, 1512, [f"callers without the scrub: {CALLER}"])
  assert operation(500, sizes=(128,))[0] == (outer, 1012, [])
  assert operation(1000, sizes=(128,))[0] == (outer, 1512, [f"callers without the scrub: {CALLER}"])

  # The caller can select a wide form of the scrub for its CPU. That form must also cover the words in the name.
  # Each depth includes the 128-byte red zone of a leaf, and the depth of a worker also its return address.
  for wide, problems in ((2064, []), (1040, [("", 0, ["scrub extent 1168 B cannot hold its 2048-byte buffer"])])):
    functions = [
      (0x1000, CALLER, 32, ["    1000:      \tcallq\t0x2000 <outer>", "    1005:      \tcallq\t0x3000 <scrub>", "    100a:      \tcallq\t0x3800 <wide>"]),
      (0x2000, outer, 1000, ["    2000:      \tretq"]),
      (0x3000, scrub(256), 2064, ["    3000:      \tretq"]),
      (0x3800, "rscrypto::backend::stack::scrub_dead_stack_avx512::<256>", wide, ["    3800:      \tretq"]),
    ]
    assert reviewed("x86_64-unknown-linux-gnu", functions) == [(outer, 1000 + 128 + 8, []), *problems]

  # The provider has a scrub of its own. A worker can call the entropy source of a caller, through a table of functions
  # or directly. That source gets no secret, but it can save registers in the 512 bytes below the frame.
  provider = "rscrypto_rustls::scrub::scrubbed::worker::<256, (), <rscrypto_rustls::ticket::Keys>::rotate::{closure#0}>"
  for draw in ("blr x8", "bl 0x4000 <draw>"):
    functions = [
      (0x1000, CALLER, 32, ["1000: bl 0x2000", "1004: bl 0x3000"]),
      (0x2000, provider, 1000, [f"2000: {draw}", "2004: ret"]),
      (0x3000, "rscrypto_rustls::scrub::scrub_dead_stack::<256>", 2080, ["3000: ret"]),
      (0x4000, "rscrypto_rustls::replay::draw", 4096, ["4000: ret"]),
    ]
    assert reviewed("aarch64-unknown-linux-gnu", functions) == [(provider, 1512, [])], draw
  # The library gives its entropy source as a closure, so an indirect call there is unknown.
  functions[1:3] = [(0x2000, outer, 1000, ["2000: blr x8", "2004: ret"]), (0x3000, scrub(256), 2064, ["3000: ret"])]
  assert reviewed("aarch64-unknown-linux-gnu", functions) == [(outer, 1000, ["1 unbounded path(s)"])]

  # Without a scrub, a worker may store only its frame record.
  registers = name(0, "backend::poly1305")
  for frame, problems in ((16, []), (32, ["depth 32 exceeds the 0-byte scrub"])):
    functions = [(0x1000, CALLER, 32, ["    1000:      \tbl\t0x2000 <worker>"]), (0x2000, registers, frame, ["    2000:      \tret"])]
    assert reviewed("aarch64-unknown-linux-gnu", functions) == [(registers, frame, problems)]
    missing = "no linked worker of aead::ascon128 sign; call it in tools/frame-review"
    assert reviewed("aarch64-unknown-linux-gnu", functions, [name(144, "aead::ascon128"), registers])[1:] == [("", 0, [missing])]


def test_a_scrubbed_worker_counts_the_worker_that_it_does_not_scrub(directory: Path) -> None:
  operation = "rscrypto::backend::stack::scrubbed::worker::<128, (), rscrypto::aead::aes::expand::{closure#0}>"
  scrub = "rscrypto::backend::stack::scrub_dead_stack"
  nested = dataclasses.replace(boundary(directory), scrub=scrub)

  def depth(*body: str) -> tuple[int, list[str]]:
    functions = [
      (0x1000, CALLER, 32, ["1000: bl 0x2000", "1004: bl 0x3800"]),
      (0x2000, operation, 64, [*body, "2008: ret"]),
      (0x3000, f"{scrub}::<256>", 2064, ["3000: ret"]),
      (0x3800, f"{scrub}::<128>", 1040, ["3800: ret"]),
      (0x4000, WORKER, 1040, ["4000: ret"]),
    ]
    report = review(program("aarch64-unknown-linux-gnu", functions), [nested])
    assert report["boundaries"][0]["passed"], report
    worker = report["boundaries"][1]["workers"][0]
    return worker["depth"], worker["problems"]

  assert depth("2000: bl 0x4000", "2004: bl 0x3000") == (64, [])
  # The scrub of the operation is smaller than the one that the nested worker needs, and no scrub can follow a jump.
  assert depth("2000: bl 0x4000") == (64 + 1040, ["depth 1104 exceeds the 1024-byte scrub"])
  assert depth("2000: bl 0x3000", "2004: b 0x4000") == (1040, ["depth 1040 exceeds the 1024-byte scrub"])


def test_worker_names_show_the_function_of_their_work() -> None:
  # Each name is from the compiled library.
  names = {
    "aead::quic_lb new": "176, rscrypto::aead::quic_lb::QuicLbCipher, <rscrypto::aead::quic_lb::QuicLbCipher>::new::{closure#0}",
    "auth::mlkem keygen_prepared_into": "1024, (), rscrypto::auth::mlkem::operations::keygen_prepared_into<2, 2, 192, 768, 800, 1632>::{closure#0}",
    "auth::slhdsa sign_message": (
      "1064, core::result::Result<(), rscrypto::auth::slhdsa::SlhDsaError>, rscrypto::auth::slhdsa::sign_message<rscrypto::auth::slhdsa::hash::Sha2Category3And5<32>, "
      "32, 1064, <rscrypto::auth::slhdsa::SlhDsaSha2_256fSecretKey>::sign_with<rscrypto::auth::slhdsa::os_random>::{closure#0}>::{closure#0}"
    ),
    "hashes::crypto::blake2b clone": "192, rscrypto::hashes::crypto::blake2b::Blake2b256, <rscrypto::hashes::crypto::blake2b::Blake2b256 as core::clone::Clone>::clone::{closure#0}",
    "kx_group::implementation::P256Exchange complete": (
      "256, core::result::Result<rustls::crypto::kx::SharedSecret, rustls::error::Error>, "
      "<rscrypto_rustls::kx_group::implementation::P256Exchange as rustls::crypto::kx::ActiveKeyExchange>::complete::{closure#0}"
    ),
  }
  for work, arguments in names.items():
    assert scrubbed_work(f"rscrypto::backend::stack::scrubbed::worker::<{arguments}>") == work


def test_scrub_words_follow_the_target(directory: Path) -> None:
  fixture = boundary(directory)
  assert scrub_words(fixture, "x86_64-unknown-linux-gnu") == 256
  fixture.source.write_text(
    '''const STACK_SCRUB_WORDS: usize = cfg_select! {
  all(target_arch = "x86_64", any(windows, target_os = "uefi")) => 120,
  any(target_arch = "x86_64", target_arch = "powerpc64") => 96,
  any(target_arch = "s390x", target_pointer_width = "32") => 88,
  all(target_arch = "aarch64", not(windows)) => 72,
  _ => 64,
};'''
  )
  words = {target: scrub_words(fixture, target) for target in ARCHES}
  assert words == {
    "x86_64-unknown-linux-gnu": 96,
    "aarch64-unknown-linux-gnu": 72,
    "powerpc64le-unknown-linux-gnu": 96,
    "s390x-unknown-linux-gnu": 88,
    "riscv64gc-unknown-linux-gnu": 64,
    "x86_64-pc-windows-msvc": 120,
    "aarch64-pc-windows-msvc": 64,
    "aarch64-apple-darwin": 72,
    "thumbv6m-none-eabi": 88,
  }, words


def test_register_kernels_must_not_use_the_stack(directory: Path) -> None:
  kernel = "rscrypto::fixture::sha_instructions"
  registers = dataclasses.replace(boundary(directory), registers=re.compile(rf"^{kernel}$"))

  def problems(frame: int, instruction: str) -> list[str]:
    functions = [
      (0x1000, CALLER, 32, ["    1000:      \tcallq\t0x2000 <worker>", "    1005:      \tcallq\t0x3000 <scrub>", "    100a:      \tcallq\t0x4000 <kernel>"]),
      (0x2000, WORKER, 128, ["    2000:      \tretq"]),
      (0x3000, SCRUB, 2064, ["    3000:      \tretq"]),
      (0x4000, kernel, frame, [f"    4000:      \t{instruction}", "    4008:      \tretq"]),
    ]
    return review(program("x86_64-unknown-linux-gnu", functions), [registers])["boundaries"][0]["problems"]

  assert problems(0, "sha256rnds2\t%xmm0, %xmm1, %xmm2") == []
  # On Windows, the caller stores the fifth and later arguments on the stack.
  assert problems(0, "movq\t0x28(%rsp), %rax") == []
  assert problems(0, "movdqa\t%xmm0, -0x18(%rsp)") == [f"{kernel} has no scrub and uses the stack"]
  assert problems(24, "sha256rnds2\t%xmm0, %xmm1, %xmm2") == [f"{kernel} has no scrub and uses the stack"]


def test_each_kernel_selects_its_scrub(directory: Path) -> None:
  # The CPU selects one kernel, and its caller runs the scrub of that kernel. So the depth of the software kernel does
  # not count for the scrub of the instruction kernel.
  helper, instructions = "rscrypto::fixture::finish", "rscrypto::fixture::sha_instructions"
  software = dataclasses.replace(boundary(directory), shared=True)
  software.source.write_text("const STACK_SCRUB_WORDS: usize = 256;\nconst INSTRUCTION_SCRUB_WORDS: usize = 40;\n")
  hardware = dataclasses.replace(software, name="instructions", workers=re.compile(rf"^{instructions}$"), constant="INSTRUCTION_SCRUB_WORDS")

  def depths(frame: int) -> tuple[bool, list[dict[str, int]]]:
    functions = [
      (0x1000, CALLER, 32, ["1000: callq 0x2000", "1005: callq 0x3000", "100a: callq 0x3800"]),
      (0x2000, helper, 64, ["2000: callq 0x4000", "2005: callq 0x5000", "200a: retq"]),
      (0x3000, SCRUB, 2064, ["3000: retq"]),
      (0x3800, SCRUB.replace("256", "40"), 320, ["3800: retq"]),
      (0x4000, WORKER, 1200, ["4000: retq"]),
      (0x5000, instructions, frame, ["5000: retq"]),
    ]
    report = review(program("x86_64-pc-windows-msvc", functions), [software, hardware])
    return report["passed"], [{worker["worker"]: worker["depth"] for worker in item["workers"]} for item in report["boundaries"]]

  # Each depth has two return addresses, the frame of the helper, and the frame of one kernel.
  assert depths(168) == (True, [{helper: 8 + 64 + 8 + 1200}, {helper: 8 + 64 + 8 + 168}])
  assert depths(248) == (False, [{helper: 8 + 64 + 8 + 1200}, {helper: 8 + 64 + 8 + 248}])


def test_windows_frames_and_imports(directory: Path) -> None:
  # The compiler can wrap the location of a function. The linker can give one address two names.
  remarks = """--- !Analysis
Pass:            prolog-epilog
Name:            StackSize
Function:        first
Args:
  - NumStackBytes:   '184'
  - String:          ' stack bytes in function '''
...
--- !Analysis
Pass:            prolog-epilog
Name:            StackSize
DebugLoc:        { File: 'library/alloc\\src\\raw_vec\\mod.rs', Line: 926, 
                   Column: 0 }
Function:        second.llvm.77
Args:
  - NumStackBytes:   '40'
...
"""
  # The macOS linker drops the suffix of a function that several codegen units call.
  sizes = parse_frame_remarks(remarks, "0000000140001000 t _first\n0000000140002000 T _second\n0000000140002000 T _alias\n", "_")
  assert sizes == {"first": 184, "second.llvm.77": 40, "second": 40, "alias": 40}
  imports = parse_import_slots("00000001402df2f8 R __imp_HeapFree\n0000000140001000 t first\n")
  assert imports == {0x1402DF2F8: "HeapFree"}

  def worker(*body: str, frame: int = 1000) -> dict:
    functions = [
      (0x1000, CALLER, 40, ["1000: callq 0x2000", "1005: callq 0x3000"]),
      (0x2000, WORKER, frame, list(body)),
      (0x3000, SCRUB, 2048, ["3000: retq"]),
      (0x4000, "__chkstk@plt", None, ["4000: subq $0x10, %rsp", "4004: movq %r10, (%rsp)", "4008: retq"]),
      (0x5000, "rscrypto::fixture::leaf", 100, ["5000: retq"]),
    ]
    return worker_report(review(program("x86_64-pc-windows-msvc", functions, imports={0x9000: "memcpy"}), [boundary(directory)]))

  # A leaf has no red zone. The stack probe runs before the function allocates its frame.
  probed = worker("2000: movl $0x3e8, %eax", "2005: callq 0x4000 <__chkstk>", "200a: subq %rax, %rsp", "200d: callq 0x5000 <leaf>", "2012: retq")
  assert probed["depth"] == 8 + 1000 + 8 + 100 and not probed["problems"], probed
  # A call keeps `%rsi` and `%rdi` on Windows only.
  held = worker("2000: movq 0x7000(%rip), %rsi # 0x9000 <write+0x9000>", "2007: callq 0x5000 <leaf>", "200c: callq *%rsi", "200e: retq")
  assert held["assumptions"] == ["memcpy: external leaf, frame 0 + red zone"] and not held["problems"], held
  # The record leaves out the gap of a realigned frame, which is at most the alignment less one word.
  realigned = worker("2000: pushq %rbp", "2001: subq $0x3e0, %rsp", "2008: andq $-0x40, %rsp", "200c: retq")
  assert realigned["depth"] == 8 + 1000 + 56, realigned


def test_macos_imports(directory: Path) -> None:
  # The stub at 0x6000 has no symbol. The pointer slot at 0x9010 belongs to the same import.
  imports = parse_indirect_symbols("Indirect symbols for (__TEXT,__stubs) 1 entries\naddress            index name\n0x0000000000006000    12 _memcpy\n0x0000000000009010    12 _memcpy\n")
  assert imports == {0x6000: "memcpy", 0x9010: "memcpy"}

  def worker(*body: str) -> dict:
    functions = [
      (0x1000, CALLER, 32, ["1000: bl 0x2000", "1004: bl 0x3000"]),
      (0x2000, WORKER, 96, list(body)),
      (0x3000, SCRUB, 2048, ["3000: ret"]),
      (0x5000, "rscrypto::fixture::leaf", 64, ["5000: ret"]),
      (0x6000, "__stubs", None, ["6000: adrp x16, 0x9000", "6004: ldr x16, [x16, #0x10]", "6008: br x16"]),
    ]
    return worker_report(review(program("aarch64-apple-darwin", functions, imports=imports), [boundary(directory)]))

  direct = worker("2000: bl 0x6000 <_leaf+0x1000>", "2004: ret")
  assert direct["assumptions"] == ["memcpy: external leaf, frame 0 + red zone"] and direct["depth"] == 96, direct
  load = ("2000: adrp x8, 0x9000 <write>", "2004: ldr {0}, [x8, #0x10]", "2008: bl 0x5000 <leaf>", "200c: blr {0}", "2010: ret")
  # A call keeps `x19`, and can change `x9`.
  held = worker(*(line.format("x19") for line in load))
  assert held["assumptions"] == ["memcpy: external leaf, frame 0 + red zone"] and held["depth"] == 96 + 64, held
  lost = worker(*(line.format("x9") for line in load))
  assert [item["reason"] for item in lost["unbounded"]] == ["indirect"], lost
  # A routine that is local to an assembly function has no symbol. It has a frame of its own.
  local = "rscrypto_fixture_kernel"

  def kernel(routine: list[str]) -> dict:
    functions = [
      (0x1000, CALLER, 32, ["1000: bl 0x2000", "1004: bl 0x3000"]),
      (0x2000, WORKER, 96, ["2000: bl 0x4000", "2004: ret"]),
      (0x3000, SCRUB, 2048, ["3000: ret"]),
      (0x4000, local, None, ["4000: stp x29, x30, [sp, #-0x20]!", "4004: bl 0x4010", "4008: ldp x29, x30, [sp], #0x20", "400c: ret", *routine]),
    ]
    return worker_report(review(program("aarch64-apple-darwin", functions, imports={}), [boundary(directory)]))

  assert kernel(["4010: str x9, [sp, #-0x10]!", "4014: ldr x9, [sp], #0x10", "4018: ret"])["depth"] == 96 + 32 + 16


def test_thumb_frames() -> None:
  def call(body: list[str], assembly: list[str]) -> dict:
    functions = [
      (0x1FC0, "prepare", 32, ["1fc0: bl 0x2000", "1fc4: pop {r7, pc}"]),
      (0x2000, "rscrypto::fixture::pack", 64, body),
      (0x3000, "__aeabi_fixture", None, assembly),
    ]
    return review_preparation(program("thumbv6m-none-eabi", functions, image=Image("", "thumbv6m-none-eabi")), ["prepare"])["whole_calls"][0]

  # The jump goes through the table that follows it, whose rows are data. `b` reaches 2 KiB, so the compiler uses `bl`
  # for the far jump to 0x2016. The last row is the padding that the linker writes between two functions: it reads as a
  # jump into the function before.
  body = [
    "2000: add r0, pc",
    "2002: ldrh r0, [r0, #0x4]",
    "2004: lsls r0, r0, #0x1",
    "2006: add pc, r0",
    "2008: 04 00 05 01 \t.word\t0x01050004",
    "200c: bl 0x3000 @ imm = #0xff0",
    "2010: bl 0x2016 @ imm = #0x2",
    "2014: pop {r7, pc}",
    "2016: pop {r7, pc}",
    "2018: bmi 0x1fc4 @ imm = #-0x58",
  ]
  assembly = ["3000: push {r4, r5, r6, lr}", "3002: sub sp, #0x8", "3004: add sp, #0x8", "3006: pop {r4, r5, r6, pc}"]
  # Two compiled frames, four registers, and eight bytes. A call pushes nothing, and Thumb has no red zone.
  bounded = call(body, assembly)
  assert bounded["owned_bound_bytes"] == 32 + 64 + 4 * 4 + 8, bounded
  # The walk through a function without a table follows the far jump.
  plain = ["2000: bl 0x2006 @ imm = #0x2", "2004: b 0x200a @ imm = #0x2", "2006: bl 0x3000 @ imm = #0xff6", "200a: pop {r7, pc}"]
  assert call(plain, assembly)["owned_bound_bytes"] == bounded["owned_bound_bytes"]
  # A table can also hold addresses.
  absolute = ["2000: lsls r0, r0, #0x2", "2002: adr r1, #4", "2004: ldr r0, [r1, r0]", "2006: mov pc, r0", *body[4:]]
  assert call(absolute, assembly)["owned_bound_bytes"] == bounded["owned_bound_bytes"]
  refused = {
    "a branch enters the jump": ([line.replace("2014: pop {r7, pc}", "2014: b 0x2004") for line in body], assembly),
    "no table follows the jump": ([line for line in body if ".word" not in line], assembly),
    "the assembly loads the stack pointer": (body, [line.replace("add sp, #0x8", "mov sp, r7") for line in assembly]),
  }
  for reason, arguments in refused.items():
    assert call(*arguments)["owned_bound_bytes"] is None, reason


def test_panic_exits_are_listed_and_not_counted(directory: Path) -> None:
  functions = [
    (0x1000, CALLER, 32, ["    1000:      \tbl\t0x2000 <worker>", "    1004:      \tbl\t0x3000 <scrub>"]),
    (0x2000, WORKER, 128, ["    2000:      \tbl\t0x4000 <panic>", "    2004:      \tb.ne\t0x2000 <worker>", "    2008:      \tret"]),
    (0x3000, SCRUB, 2064, ["    3000:      \tret"]),
    (0x4000, "core::panicking::panic_bounds_check", None, ["    4000:      \tbrk\t#0x1"]),
  ]
  worker = worker_report(review(program("aarch64-unknown-linux-gnu", functions), [boundary(directory)]))
  assert worker["panic_exits"] == ["core::panicking::panic_bounds_check"], worker
  assert worker["depth"] == 128 and not worker["problems"], worker


def test_target_and_portable_scoped_boundaries_are_skipped(directory: Path) -> None:
  # No worker is linked; a boundary that applies would fail with "no linked worker".
  functions = [(0x1000, CALLER, 160, ["    1000:      \tbr\t%r14"])]
  x86_only = dataclasses.replace(boundary(directory), targets=frozenset({"x86_64-unknown-linux-gnu"}))
  report = review(program("s390x-unknown-linux-gnu", functions), [x86_only])
  assert report["passed"] and not report["boundaries"], report
  native_only = dataclasses.replace(boundary(directory), portable=False)
  assert review(program("s390x-unknown-linux-gnu", functions), [native_only], portable=True)["passed"]
  assert not review(program("s390x-unknown-linux-gnu", functions), [native_only])["passed"]


def test_record_parsers() -> None:
  sizes = parse_stack_sizes("StackSizes [\n  Entry {\n    Functions: [a, b]\n    Size: 0x330\n  }\n  Entry {\n    Functions: [c]\n    Size: 0x10\n  }\n]")
  assert sizes == {"a": 0x330, "b": 0x330, "c": 0x10}
  # Another codegen unit calls the function, so the compiler added a suffix.
  symbols = parse_symbols(
    "0000000000001000 t _RNvC1a1f.llvm.343154683707554159\n0000000000001010 t .Lpcrel_hi4\n0000000000002000 d _RNvC1a4data\n",
    "0000000000001000 t a::f (.llvm.343154683707554159)\n0000000000001010 t .Lpcrel_hi4\n0000000000002000 d a::data\n",
  )
  assert symbols == {0x1000: ("_RNvC1a1f.llvm.343154683707554159", "a::f")}
  # The linker gives one address to functions with the same code. The review needs the name of the worker.
  worker = "rscrypto::backend::stack::scrubbed::worker::<40, (), rscrypto::aead::aes::f::{closure#0}>"
  for order in ((0, 1), (1, 0)):
    mangled, demangled = ("".join(f"0000000000001000 t {names[index]}\n" for index in order) for names in (("_RNvC1a1f", "_RNvW"), ("a::f", worker)))
    assert parse_symbols(mangled, demangled) == {0x1000: ("_RNvW", worker)}, order
  try:
    parse_symbols("0000000000001000 t x\n", "0000000000001004 t x\n")
  except ValueError:
    pass
  else:
    raise AssertionError("misaligned symbol tables must be rejected")


def test_preparation_never_turns_unknown_frames_into_a_bound() -> None:
  functions = [
    (0x1000, "prepare", 32, ["1000: callq 0x2000", "1005: callq 0x3000", "100a: retq"]),
    # A dynamic stack allocation: no frame record, and no frame derivable from the instructions.
    (0x2000, "allocator_without_frame", None, ["2000: subq %rdi, %rsp", "2003: callq *0x6000(%rip) # 0x8000", "2009: retq"]),
    (0x3000, "cleanup", 64, ["3000: callq *0x5008(%rip) # 0x8008", "3005: retq"]),
  ]
  dynamic = "8000 R_X86_64_GLOB_DAT calloc\n8008 R_X86_64_GLOB_DAT free"
  report = review_preparation(program("x86_64-unknown-linux-gnu", functions, dynamic), ["prepare"])
  call = report["whole_calls"][0]
  assert not report["passed"] and call["whole_call_bound_bytes"] is None, call
  assert call["frame_bytes"] == 32 and call["recorded_frame_path_bytes"] > 32
  assert {(item["reason"], item["path"][-1]) for item in call["unresolved"]} == {("no frame record", "allocator_without_frame"), ("external", "calloc"), ("external", "free")}, call
  assert all("address" in item for item in call["unresolved"])
  assert not review_preparation(program("x86_64-unknown-linux-gnu", functions), ["absent"])["passed"]


def test_preparation_resolves_relative_calls_but_not_ifuncs_or_memory_imports() -> None:
  functions = [(0x1000, "prepare", 32, ["1000: callq *0x7000(%rip) # 0x8000", "1005: retq"]), (0x2000, "leaf", 96, ["2000: retq"])]
  dynamic = "8000 R_X86_64_RELATIVE *ABS*+0x2000"
  call = review_preparation(program("x86_64-unknown-linux-gnu", functions, dynamic), ["prepare"])["whole_calls"][0]
  assert call["whole_call_bound_bytes"] == 8 + 32 + 8 + 96 + 128, call
  assert call["whole_call_bound_basis"].startswith("static") and call["owned_bound_bytes"] == 272, call
  for relocation, owned in (("8000 R_X86_64_IRELATIVE *ABS*+0x2000", None), ("8000 R_X86_64_GLOB_DAT memcpy", 8 + 32 + 8)):
    call = review_preparation(program("x86_64-unknown-linux-gnu", functions, relocation), ["prepare"])["whole_calls"][0]
    assert call["whole_call_bound_bytes"] is None and not call["assumptions"], call
    assert call["unresolved"][0]["reason"] == "external", call
    assert call["owned_bound_bytes"] == owned, call


def test_got_value_cannot_cross_an_unproved_control_flow_join() -> None:
  functions = [(0x1000, "prepare", 32, ["1000: jne 0x1010", "1002: movq 0x7000(%rip), %r12 # 0x8000", "1010: callq *%r12", "1013: retq"])]
  call = review_preparation(program("x86_64-unknown-linux-gnu", functions, "8000 R_X86_64_GLOB_DAT memcpy"), ["prepare"])["whole_calls"][0]
  assert call["unresolved"][0]["reason"] == "indirect", call


def test_branch_beyond_last_function_is_not_a_recursive_call() -> None:
  functions = [(0x1000, "prepare", 32, ["1000: callq 0x9000", "1005: retq"])]
  call = review_preparation(program("x86_64-unknown-linux-gnu", functions), ["prepare"])["whole_calls"][0]
  assert call["unresolved"][0]["reason"] == "external", call
  assert call["unresolved"][0]["path"][-1] == "0x9000", call


def test_assembly_loop_cannot_hide_repeated_stack_growth() -> None:
  functions = [(0x1000, "prepare", None, ["1000: sub sp, sp, #16", "1004: cbnz x0, 0x1000", "1008: ret"])]
  call = review_preparation(program("aarch64-unknown-linux-gnu", functions), ["prepare"])["whole_calls"][0]
  assert call["whole_call_bound_bytes"] is None, call
  assert call["unresolved"][0]["reason"] == "no frame record", call


def whole_call(target: str, functions: Sequence[tuple[int, str, int | None, list[str]]]) -> dict:
  return review_preparation(program(target, functions), ["prepare"])["whole_calls"][0]


# A VAES-style leaf: two pushes, then `rsp` saved, lowered, aligned to 64, stored at +0x200, and reloaded.
SAVE_SLOT_KERNEL = [
  "2000: pushq %r12",
  "2002: pushq %r13",
  "2004: cmpq $0x100, %rcx",
  "200b: jae 0x2019",
  "200d: popq %r13",
  "200f: popq %r12",
  "2011: movq $0x0, -0x10(%rsp)",
  "2018: retq",
  "2019: movq %rsp, %rax",
  "201c: subq $0x240, %rsp # imm = 0x240",
  "2023: andq $-0x40, %rsp",
  "2027: movq %rax, 0x200(%rsp)",
  "202f: vmovdqu64 %zmm20, 0x1c0(%rsp)",
  "2037: cmpq $0x1, %rdx",
  "203b: jne 0x202f",
  "203d: movq 0x200(%rsp), %rsp",
  "2045: popq %r13",
  "2047: popq %r12",
  "2049: retq",
]


def test_x86_indexed_stack_load_keeps_the_frame() -> None:
  # The Ed25519 base-point routines select a table word with `movq (%rsp,%rax,8), %rax`.
  def call(access: str) -> dict:
    functions = [
      (0x1000, "prepare", 32, ["1000: callq 0x2000", "1005: retq"]),
      (0x2000, "rscrypto_fixture_select", None, ["2000: pushq %rbx", "2001: subq $0x20, %rsp", access, "200a: addq $0x20, %rsp", "200e: popq %rbx", "200f: retq"]),
    ]
    return whole_call("x86_64-unknown-linux-gnu", functions)

  # The root's return address and frame, the call's return address, 8 + 0x20 B, and the red zone of a leaf.
  bounded = call("2005: movq (%rsp,%rax,8), %rax")
  assert bounded["owned_bound_bytes"] == 8 + 32 + 8 + 8 + 0x20 + 128, bounded
  assert bounded["assumptions"] == ["rscrypto_fixture_select: leaf assembly frame 40 B"], bounded
  for access in ("2005: movq %rax, (%rsp,%rax,8)", "2005: xchgq %rax, (%rsp,%rax,8)", "2005: movq (%rsp,%rax,8), %rsp"):
    assert call(access)["owned_bound_bytes"] is None, access


def test_x86_save_slot_assembly_frame() -> None:
  def call(body: list[str], target: str = "x86_64-unknown-linux-gnu") -> dict:
    functions = [
      (0x1000, "prepare", 32, ["1000: callq 0x2000", "1005: retq"]),
      (0x2000, "rscrypto_fixture_gcm_kernel", None, body),
      (0x3000, "rscrypto::fixture::leaf", 0, ["3000: retq"]),
    ]
    return whole_call(target, functions)

  # The root's return address and frame, the call's return address, then 16 B of pushes, 0x240, at most 56 B of
  # alignment, and the 128-byte red zone of a leaf.
  bounded = call(SAVE_SLOT_KERNEL)
  assert bounded["owned_bound_bytes"] == 8 + 32 + 8 + 16 + 0x240 + 56 + 128, bounded
  assert bounded["assumptions"] == ["rscrypto_fixture_gcm_kernel: assembly frame 648 B (1 symbol(s), rsp 8-byte aligned at entry, rsp reloaded from a verified save slot)"], bounded
  # A comparison only reads its last operand, so it can name the save slot.
  assert call(["2037: cmpq $0x1, 0x200(%rsp)" if line == "2037: cmpq $0x1, %rdx" else line for line in SAVE_SLOT_KERNEL]) == bounded
  # Windows has no red zone, so the clear of the released slots adds its 16 B.
  assert call(SAVE_SLOT_KERNEL, "x86_64-pc-windows-msvc")["owned_bound_bytes"] == 8 + 32 + 8 + 16 + 0x240 + 56 + 16
  refused = {
    "a store overlaps the save slot": ("202f: vmovdqu64 %zmm20, 0x1c0(%rsp)", "202f: vmovdqu64 %zmm20, 0x1c8(%rsp)"),
    "a branch enters the span past the store": ("200b: jae 0x2019", "200b: jae 0x2037"),
    "the stack address escapes": ("2037: cmpq $0x1, %rdx", "2037: leaq 0x10(%rsp), %rdi"),
    "a call runs inside the span": ("2037: cmpq $0x1, %rdx", "2037: callq 0x3000"),
    "the reload reads another slot": ("203d: movq 0x200(%rsp), %rsp", "203d: movq 0x1f8(%rsp), %rsp"),
    "rsp comes from a register": ("203d: movq 0x200(%rsp), %rsp", "203d: movq %rax, %rsp"),
    "an access falls below the red zone": ("2011: movq $0x0, -0x10(%rsp)", "2011: movq %rax, -0x100(%rsp)"),
    "the alignment repeats in a loop": ("203b: jne 0x202f", "203b: jne 0x2023"),
    "the slot lies outside the allocation": ("201c: subq $0x240, %rsp # imm = 0x240", "201c: subq $0x200, %rsp"),
    "the stack address escapes before the save": ("2004: cmpq $0x100, %rcx", "2004: leaq 0x8(%rsp), %rdi"),
  }
  for reason, (old, new) in refused.items():
    assert old in SAVE_SLOT_KERNEL, reason
    unknown = call([new if line == old else line for line in SAVE_SLOT_KERNEL])
    assert unknown["owned_bound_bytes"] is None, (reason, unknown)
    assert [(item["reason"], item["path"][-1]) for item in unknown["owned_unresolved"]] == [("no frame record", "rscrypto_fixture_gcm_kernel")], (reason, unknown)


def test_x86_frame_pointer_assembly_frame() -> None:
  # The BLAKE3 kernels keep the old stack pointer in `%rbp`.
  kernel = ["2000: pushq %rbp", "2001: movq %rsp, %rbp", "2004: subq $0x90, %rsp", "200b: andq $-0x40, %rsp", "200f: vmovdqa %ymm2, (%rsp)", "2014: movq %rbp, %rsp", "2017: popq %rbp", "2018: retq"]

  def call(body: list[str]) -> dict:
    functions = [(0x1000, "prepare", 32, ["1000: callq 0x2000", "1005: retq"]), (0x2000, "rscrypto_fixture_hash_many", None, body)]
    return whole_call("x86_64-unknown-linux-gnu", functions)

  bounded = call(kernel)
  assert bounded["owned_bound_bytes"] == 8 + 32 + 8 + 8 + 0x90 + 56 + 128, bounded
  for line in ("200f: movq %rsi, %rbp", "200f: movl %esi, %ebp", "200f: leaq 0x8(%rsp), %rbp"):
    unknown = call([line if old.startswith("200f") else old for old in kernel])
    assert unknown["owned_bound_bytes"] is None, (line, unknown)


def test_assembly_continuations_share_one_frame() -> None:
  def call(seal: list[str], avx2: list[str], poly: list[str]) -> dict:
    functions = [
      (0x1000, "prepare", 32, ["1000: callq 0x2000", "1005: retq"]),
      (0x2000, "rscrypto_fixture_seal", None, seal),
      (0x3000, "rscrypto_fixture_seal_avx2", None, avx2),
      (0x4000, "rscrypto_fixture_poly", None, poly),
      (0x5000, "rscrypto::fixture::compiled", 4096, ["5000: retq"]),
    ]
    return whole_call("x86_64-unknown-linux-gnu", functions)

  seal = [
    "2000: pushq %rbx",
    "2001: pushq %rbp",
    "2002: subq $0x20, %rsp",
    "2006: callq 0x4000",
    "200b: testq %rdi, %rdi",
    "200e: je 0x3000",
    "2014: addq $0x20, %rsp",
    "2018: popq %rbp",
    "2019: popq %rbx",
    "201a: retq",
    "201b: nopl (%rax,%rax)",
  ]
  avx2 = ["3000: callq 0x4000", "3005: jmp 0x2014"]
  poly = ["4000: rep retq", "4002: nopl (%rax,%rax)"]
  # The AVX2 continuation jumps back into the SSE routine inside the same 48-byte frame: no recursion, one frame.
  # Each call adds the 8-byte return address and the leaf's 0 B frame plus its red zone.
  shared = call(seal, avx2, poly)
  assert shared["owned_bound_bytes"] == 8 + 32 + 8 + 48 + 8 + 128, shared
  assert shared["assumptions"] == ["rscrypto_fixture_poly: leaf assembly frame 0 B", "rscrypto_fixture_seal: assembly frame 48 B (2 symbol(s))"], shared
  # A jump back to the decrement can repeat it.
  looping = call(seal, ["3000: callq 0x4000", "3005: jmp 0x2002"], poly)
  assert looping["owned_bound_bytes"] is None, looping
  assert ("no frame record", "rscrypto_fixture_seal") in {(item["reason"], item["path"][-1]) for item in looping["owned_unresolved"]}, looping
  # Without a final terminator, the helper runs into compiled code whose frame it cannot own.
  falling = call(seal, avx2, ["4000: addq %rax, %rbx"])
  assert falling["owned_bound_bytes"] is None, falling
  assert any(item["path"][-1] == "rscrypto_fixture_poly" for item in falling["owned_unresolved"]), falling
  # An assembly tail jump may keep its frame: the compiled leaf it jumps to, red zone included, is charged
  # below that frame (charging it at the region's entry would give 4,272 B).
  tail = call(seal[:-2] + ["201a: jmp 0x5000"], avx2, poly)
  assert tail["owned_bound_bytes"] == 8 + 32 + 8 + 48 + 4096 + 128, tail


def test_aarch64_labels_split_one_routine() -> None:
  def call(entry: str, ready: list[str]) -> dict:
    functions = [
      (0x1000, "prepare", 32, [f"1000: bl {entry}", "1004: ret"]),
      (0x2000, "rscrypto_fixture_seal_aarch64", None, ["2000: mov x6, #0x0", "2004: b 0x2010", "2008: nop"]),
      (0x200C, "rscrypto_fixture_seal_gather_aarch64", None, ["200c: mov x6, x1"]),
      (0x2010, "Lseal_entry", None, ["2010: stp x29, x30, [sp, #-0x70]!", "2014: cbz x19, 0x2020", "2018: ldp x1, x20, [x19], #0x10"]),
      (0x2020, "Lseal_input_ready", None, ready),
      # A constant table after the final `ret` is data, not a path into the compiled code that follows.
      (0x3000, "Lpoly_hash_ad_internal", None, ["3000: ret", "3004: 01 00 00 80 \t.word\t0x80000001", "3008: 00 00 00 00 \t.word\t0x00000000"]),
      (0x3010, "rscrypto::fixture::compiled", 16, ["3010: ret"]),
    ]
    return whole_call("aarch64-unknown-linux-gnu", functions)

  ready = ["2020: bl 0x3000", "2024: ldp x29, x30, [sp], #0x70", "2028: ret"]
  # Both entries reach one 112-byte frame: one through `b`, one by running off its end.
  for entry in ("0x2000", "0x200c"):
    shared = call(entry, ready)
    assert shared["owned_bound_bytes"] == 32 + 0x70, (entry, shared)
  looping = call("0x2000", ["2020: bl 0x3000", "2024: cbnz x0, 0x2010", "2028: ret"])
  assert looping["owned_bound_bytes"] is None, looping
  assert ("no frame record", "rscrypto_fixture_seal_aarch64") in {(item["reason"], item["path"][-1]) for item in looping["owned_unresolved"]}, looping


def table(base: int, targets: Sequence[int], big_endian: bool = False, records: dict[int, int] | None = None) -> Image:
  """The sections of a program, as `llvm-objdump --full-contents` prints them, with a relative jump table at `base`.

  Each entry of the table is its destination minus `base`. `records` adds a `.llvm_jump_table_sizes` section:
  table address -> entry count.
  """
  order = "big" if big_endian else "little"
  sections = {".rodata": (base, b"".join((target - base).to_bytes(4, order, signed=True) for target in targets))}
  if records is not None:
    sections[".llvm_jump_table_sizes"] = (0, b"".join(word.to_bytes(8, order) for record in records.items() for word in record))
  lines = []
  for name, (address, contents) in sections.items():
    lines.append(f"Contents of section {name}:")
    for offset in range(0, len(contents), 16):
      row = contents[offset : offset + 16]
      lines.append(f" {address + offset:04x} {row.hex(' ', -4):<35}  {'.' * len(row)}")
  return Image("\n".join(lines), "s390x-unknown-linux-gnu" if big_endian else "x86_64-unknown-linux-gnu")


def jump_table_call(target: str, functions: Sequence[tuple[int, str, int | None, list[str]]], image: Image) -> dict:
  return review_preparation(program(target, functions, image=image), ["prepare"])["whole_calls"][0]


X86_JUMP_TABLE = [
  "2000: cmpq $0x2, %rax",
  "2004: ja 0x2030",
  "200a: leaq 0x6ff0(%rip), %rcx # 0x9000",
  "2011: movslq (%rcx,%rax,4), %rax",
  "2015: addq %rcx, %rax",
  "2018: movq %r8, 0x28(%rsp)",
  "201d: jmpq *%rax",
  "2020: callq 0x3000",
  "2025: retq",
  "2028: retq",
  "2030: retq",
]


def test_x86_checked_jump_tables_stay_inside_their_function() -> None:
  def call(body: list[str], targets: Sequence[int] = (0x2020, 0x2028, 0x2030)) -> dict:
    functions = [
      (0x1000, "prepare", 32, ["1000: callq 0x2000", "1005: retq"]),
      (0x2000, "rscrypto::fixture::pack", 64, body),
      (0x3000, "rscrypto::fixture::leaf", 100, ["3000: retq"]),
    ]
    return jump_table_call("x86_64-unknown-linux-gnu", functions, table(0x9000, targets))

  # Every entry of indexes 0 through 2 lands in the function, whose frame and call edge already count.
  resolved = call(X86_JUMP_TABLE)
  assert resolved["owned_bound_bytes"] == 8 + 32 + 8 + 64 + 8 + 100 + 128, resolved
  assert "rscrypto::fixture::pack: jump table at 0x201d, 3 entries inside the function" in resolved["assumptions"]
  refused = {
    "an entry leaves the function": (X86_JUMP_TABLE, [0x2020, 0x3000, 0x2030]),
    "the table is shorter than the bound": (X86_JUMP_TABLE, [0x2020, 0x2028]),
    "no bound check and no table record": ([line.replace("cmpq $0x2", "testq %rax,") for line in X86_JUMP_TABLE], None),
    "a branch enters past the check": ([line.replace("2028: retq", "2028: jmp 0x2011") for line in X86_JUMP_TABLE], None),
    "a branch enters at the check's fall-through": ([line.replace("2028: retq", "2028: jmp 0x200a") for line in X86_JUMP_TABLE], None),
    "a register is rewritten": ([line.replace("movq %r8, 0x28(%rsp)", "movq %rdx, %rax") for line in X86_JUMP_TABLE], None),
    "the table is outside the image": ([line.replace("# 0x9000", "# 0xa000") for line in X86_JUMP_TABLE], None),
  }
  for reason, (body, targets) in refused.items():
    unknown = call(body, targets) if targets is not None else call(body)
    assert unknown["owned_bound_bytes"] is None, (reason, unknown)
    assert [(item["reason"], item["address"]) for item in unknown["owned_unresolved"]] == [("indirect", "0x201d")], (reason, unknown)


def test_x86_unchecked_jump_tables_need_the_compiler_record() -> None:
  # An exhaustive match on an enum: LLVM omits the bound check, and its table record gives the entry count.
  unchecked = [line for line in X86_JUMP_TABLE if not line.startswith(("2000:", "2004:"))]

  def call(body: list[str], targets: list[int], records: dict[int, int] | None) -> dict:
    functions = [
      (0x1000, "prepare", 32, ["1000: callq 0x200a", "1005: retq"]),
      (0x200A, "rscrypto::fixture::pack", 64, body),
      (0x3000, "rscrypto::fixture::leaf", 100, ["3000: retq"]),
    ]
    return jump_table_call("x86_64-unknown-linux-gnu", functions, table(0x9000, targets, records=records))

  entries = [0x2020, 0x2028, 0x2030]
  resolved = call(unchecked, entries, {0x9000: 3})
  assert resolved["owned_bound_bytes"] == 8 + 32 + 8 + 64 + 8 + 100 + 128, resolved
  assert ("rscrypto::fixture::pack: unchecked jump table at 0x201d, 3 entries of the compiler's table record inside the function") in resolved["assumptions"], resolved
  # A loop loads the table's address once and reads the index from memory.
  hoisted = [line.replace("2028: retq", "2028: jmp 0x200e") for line in unchecked]
  hoisted.insert(1, "200e: movq 0x8(%rsp), %rax")
  looped = call(hoisted, entries, {0x9000: 3})
  assert looped["owned_bound_bytes"] == resolved["owned_bound_bytes"], looped
  assert "rscrypto::fixture::pack: jump at 0x201d through a recorded table of the function" in looped["assumptions"], looped
  refused = {
    "a recorded entry leaves the function": (unchecked, [0x2020, 0x3000, 0x2030], {0x9000: 3}),
    "a branch enters the table sequence": ([line.replace("2028: retq", "2028: jmp 0x2015") for line in unchecked], entries, {0x9000: 3}),
    "a loop keeps another address": ([line.replace("2028: retq", "2028: jmp 0x2011").replace("0x9000", "0x9100") for line in unchecked], entries, {0x9000: 3}),
    "the binary has no table record": (unchecked, entries, None),
    "the record does not name the table base": (unchecked, entries, {0x9004: 3}),
  }
  for reason, (body, targets, records) in refused.items():
    unknown = call(body, targets, records)
    assert unknown["owned_bound_bytes"] is None, (reason, unknown)
    assert [(item["reason"], item["address"]) for item in unknown["owned_unresolved"]] == [("indirect", "0x201d")], (reason, unknown)


def test_s390x_and_riscv_tables_from_the_compiler_record() -> None:
  # IBM Z: the tool does not read the signed `cijh` check, so this sequence needs none. The record
  # bounds the index that `sllg` scales. The unrelated `lg` writes an unknown value into a register
  # that the jump does not use, and other instructions can do the same.
  s390x = [
    "2000: llgfr %r2, %r13",
    "2004: sllg %r2, %r2, 2",
    "200a: larl %r3, 0x9000",
    "2010: agf %r3, 0(%r2,%r3)",
    "2016: lg %r2, 24(%r1)",
    "201c: br %r3",
    "2020: br %r14",
    "2030: br %r14",
  ]

  def s390x_call(body: list[str]) -> dict:
    functions = [(0x1000, "prepare", 160, ["1000: brasl %r14, 0x2000", "1006: br %r14"]), (0x2000, "rscrypto::fixture::pack", 160, body)]
    image = table(0x9000, [0x2020, 0x2030], big_endian=True, records={0x9000: 2})
    return jump_table_call("s390x-unknown-linux-gnu", functions, image)

  for write in ("lg %r2, 24(%r1)", "lhi %r2, 1", "sgr %r2, %r5"):
    resolved = s390x_call([line.replace("lg %r2, 24(%r1)", write) for line in s390x])
    assert resolved["owned_bound_bytes"] == 160 + 160, (write, resolved)
    assert any("unchecked jump table at 0x201c, 2 entries" in item for item in resolved["assumptions"]), (write, resolved)
  # RISC-V: a second path enters at the check's fall-through, so the check proves nothing there. The
  # record bounds the index, and `auipc` at that join recomputes the base. `ld` writes an unknown value.
  riscv = [
    "2000: li a5, 0x1",
    "2002: bltu a5, s1, 0x2040",
    "2006: auipc a0, 0x7",
    "200a: slli s1, s1, 0x2",
    "200c: addi a1, a0, -0x6",
    "2010: add s1, s1, a1",
    "2012: lw a2, 0x0(s1)",
    "2014: ld a0, 0x18(a3)",
    "2018: add a1, a1, a2",
    "201a: jr a1",
    "2020: ret",
    "2030: ret",
    "2040: bgeu a5, s1, 0x2006",
    "2044: ret",
  ]

  def riscv_call(body: list[str], *, recorded: bool = True) -> dict:
    functions = [(0x1000, "prepare", 16, ["1000: jal 0x2000 <pack>", "1004: ret"]), (0x2000, "rscrypto::fixture::pack", 32, body)]
    return jump_table_call("riscv64gc-unknown-linux-gnu", functions, table(0x9000, [0x2020, 0x2030], records={0x9000: 2} if recorded else None))

  resolved = riscv_call(riscv)
  assert resolved["owned_bound_bytes"] == 16 + 32, resolved
  assert any("unchecked jump table at 0x201a, 2 entries" in item for item in resolved["assumptions"]), resolved
  refused = {
    "a load writes the jump register": s390x_call([line.replace("2016: lg %r2", "2016: lg %r3") for line in s390x]),
    "the index is not scaled by the entry width": s390x_call([line.replace("2004: sllg %r2, %r2, 2", "2004: lgr %r2, %r13") for line in s390x]),
    "a load writes the table origin": riscv_call([line.replace("ld a0", "ld a1") for line in riscv]),
    "a branch enters after the start row": riscv_call([line.replace("0x2006", "0x200a") for line in riscv]),
    "the binary has no table record": riscv_call(riscv, recorded=False),
  }
  for reason, unknown in refused.items():
    assert unknown["owned_bound_bytes"] is None, (reason, unknown)
    assert [item["reason"] for item in unknown["owned_unresolved"]] == ["indirect"], (reason, unknown)


def test_s390x_and_riscv_checked_jump_tables() -> None:
  s390x = [
    (0x1000, "prepare", 160, ["1000: brasl %r14, 0x2000", "1006: br %r14"]),
    (
      0x2000,
      "rscrypto::fixture::pack",
      160,
      [
        "2000: clgijh %r1, 1, 0x2040",
        "2006: sllg %r1, %r1, 2",
        "200c: larl %r4, 0x9000",
        "2012: agf %r4, 0(%r1,%r4)",
        "2018: stg %r6, 184(%r15)",
        "201e: br %r4",
        "2020: br %r14",
        "2030: br %r14",
        "2040: br %r14",
      ],
    ),
  ]
  call = jump_table_call("s390x-unknown-linux-gnu", s390x, table(0x9000, [0x2020, 0x2030], big_endian=True))
  assert call["owned_bound_bytes"] == 160 + 160, call
  # The `li` that sets the limit may come before an unrelated write; `auipc` + `addi` form the table base.
  riscv = [
    "2000: li a5, 0x1",
    "2002: addi a4, a1, -0x3",
    "2006: bltu a5, a4, 0x2040",
    "200a: auipc a5, 0x7",
    "200e: slli a4, a4, 0x2",
    "2010: addi a5, a5, -0xa",
    "2014: add a4, a4, a5",
    "2016: lw a4, 0x0(a4)",
    "2018: add a4, a4, a5",
    "201a: jr a4",
    "2020: ret",
    "2030: ret",
    "2040: ret",
  ]

  def riscv_call(body: list[str]) -> dict:
    functions = [(0x1000, "prepare", 16, ["1000: jal 0x2000 <pack>", "1004: ret"]), (0x2000, "rscrypto::fixture::pack", 32, body)]
    return jump_table_call("riscv64gc-unknown-linux-gnu", functions, table(0x9000, [0x2020, 0x2030]))

  assert riscv_call(riscv)["owned_bound_bytes"] == 16 + 32, riscv_call(riscv)
  # A later write to the limit register leaves the index unchecked.
  clobbered = riscv_call([line.replace("2002: addi a4, a1, -0x3", "2002: mv a5, a1") for line in riscv])
  assert [item["reason"] for item in clobbered["owned_unresolved"]] == ["indirect"], clobbered


def budget_report(target: str, portable: bool, owned: dict[str, int | None]) -> Report:
  calls = [{"root": f"rscrypto_frame_review::{name}", "owned_bound_bytes": value} for name, value in owned.items()]
  return {"target": target, "portable": portable, "whole_calls": calls}


def test_budgets_bound_each_root(directory: Path) -> None:
  # 12.5% above the bound, rounded up to a whole KiB, never below 1 KiB.
  assert [stack_budget(owned) for owned in (0, 8192, 8193, 59_112)] == [1024, 9216, 10_240, 66_560]
  budgets = {"x86_64-unknown-linux-gnu": {"native": {"seal": 9216, "open": 9216, "removed": 1024}}}
  report = budget_report("x86_64-unknown-linux-gnu", False, {"seal": 9216, "open": 9217})
  assert apply_budgets(report, budgets, "native", complete=False) == ["open: owned bound 9,217 B exceeds its 9,216 B budget"]
  assert [call["within_owned_budget"] for call in report["whole_calls"]] == [True, False], report
  assert apply_budgets(report, budgets, "native", complete=True)[-1] == "removed: budget for a root the review no longer has"
  missing = apply_budgets(budget_report("x86_64-unknown-linux-gnu", True, {"seal": 100, "sign": None}), budgets, "portable", False)
  assert missing == ["seal: no budget", "sign: owned bound unresolved"], missing
  # With allowances, a root also needs a whole-call bound within the worker cap.
  whole = budget_report("x86_64-unknown-linux-gnu", False, {"seal": 9216, "open": 9216})
  whole["whole_calls"][0].update(whole_call_bound_bytes=None, missing_allowances=["memcpy"])
  whole["whole_calls"][1].update(whole_call_bound_bytes=8 * 1024 * 1024 + 1)
  assert apply_budgets(whole, budgets, "native", False) == [], whole
  assert apply_budgets(whole, budgets, "native", False, whole_calls=True) == [
    "seal: no whole-call bound; declared edges without an allowance: memcpy",
    "open: whole-call bound 8,388,609 B exceeds the 8 MiB worker cap",
  ], whole

  # Writing replaces a reviewed configuration under `complete` and keeps every other one.
  existing = {"x86_64-unknown-linux-gnu": {"native": {"stale": 1024}, "portable": {"kept": 2048}}}
  written = updated_budgets(existing, [budget_report("x86_64-unknown-linux-gnu", False, {"seal": 8193})], complete=True)
  assert written == {"x86_64-unknown-linux-gnu": {"native": {"seal": 10_240}, "portable": {"kept": 2048}}}, written
  try:
    updated_budgets({}, [budget_report("x86_64-unknown-linux-gnu", False, {"sign": None})], complete=True)
  except SystemExit:
    pass
  else:
    raise AssertionError("an unresolved bound must not receive a budget")

  path = directory / "budgets.json"
  path.write_text(json.dumps({"targets": written}))
  assert load_budgets(path) == written
  for invalid in (
    {"targets": {"x86_64-apple-darwin": {}}},
    {"targets": {"x86_64-unknown-linux-gnu": {"fast": {}}}},
    {"targets": {"x86_64-unknown-linux-gnu": {"native": {"seal": 0}}}},
    {"budgets": {}},
  ):
    path.write_text(json.dumps(invalid))
    try:
      load_budgets(path)
    except SystemExit:
      pass
    else:
      raise AssertionError(f"invalid budgets accepted: {invalid}")


def test_s390x_unlabelled_plt_keeps_allocator_edges_separate() -> None:
  functions = [
    (0x1000, "prepare", 160, ["1000: brasl %r14, 0x2020", "1006: br %r14"]),
    (0x2000, ".plt", None, ["2000: br %r1", "2020: larl %r1, 0x8000", "2026: lg %r1, 0(%r1)", "202c: br %r1", "2040: larl %r1, 0x8008", "2046: lg %r1, 0(%r1)", "204c: br %r1"]),
  ]
  dynamic = "8000 R_390_JMP_SLOT calloc\n8008 R_390_JMP_SLOT free"
  call = review_preparation(program("s390x-unknown-linux-gnu", functions, dynamic), ["prepare"])["whole_calls"][0]
  assert call["whole_call_bound_bytes"] is None, call
  assert [item["path"][-1] for item in call["unresolved"]] == ["calloc"], call


def test_riscv_call_clobbers_an_auipc_temporary() -> None:
  functions = [
    (0x1000, "prepare", 32, ["1000: auipc t0, 0x1", "1004: jal 0x3000", "1008: jalr t0", "100c: ret"]),
    (0x2000, "stale_target", 16, ["2000: ret"]),
    (0x3000, "clobbers_t0", 16, ["3000: li t0, 1", "3004: ret"]),
  ]
  call = review_preparation(program("riscv64gc-unknown-linux-gnu", functions), ["prepare"])["whole_calls"][0]
  assert call["whole_call_bound_bytes"] is None and call["unresolved"][0]["reason"] == "indirect", call


ALLOCATOR_IMPORTS = "8000 R_X86_64_GLOB_DAT calloc\n8008 R_X86_64_GLOB_DAT memcpy"


def allocating_preparation() -> list[tuple[int, str, int | None, list[str]]]:
  # prepare (32 B) calls calloc and memcpy itself, and memcpy again below helper (64 B).
  return [
    (0x1000, "prepare", 32, ["1000: callq *0x7000(%rip) # 0x8000", "1006: callq 0x2000", "100b: callq *0x7000(%rip) # 0x8008", "1011: retq"]),
    (0x2000, "helper", 64, ["2000: callq *0x6000(%rip) # 0x8008", "2006: retq"]),
  ]


def edges_by_name(call: dict) -> dict[str, dict]:
  return {edge["name"]: edge for edge in call["declared_edges"]}


def test_declared_libc_edges_charge_only_the_call_site() -> None:
  call = review_preparation(program("x86_64-unknown-linux-gnu", allocating_preparation(), ALLOCATOR_IMPORTS), ["prepare"])["whole_calls"][0]
  # Root return slot 8 + prepare 32 + call slot 8 + helper 64 + call slot 8; no callee frame or red zone.
  assert call["owned_bound_bytes"] == 120, call
  edges = edges_by_name(call)
  assert set(edges) == {"calloc", "memcpy"} and {edge["kind"] for edge in edges.values()} == {"libc"}, call
  assert edges["calloc"]["max_entry_depth_bytes"] == 8 + 32 + 8, edges
  # memcpy is entered at 48 B from prepare and 120 B below helper; the deeper entry is its depth.
  assert edges["memcpy"]["max_entry_depth_bytes"] == 120, edges
  assert [(site["caller"], site["address"]) for site in edges["memcpy"]["call_sites"]] == [("helper", "0x2000"), ("prepare", "0x100b")], edges
  # The whole-call bound stays null until both allowances are measured.
  assert call["whole_call_bound_bytes"] is None and call["missing_allowances"] == ["calloc", "memcpy"], call
  assert not call["passed"] and {item["path"][-1] for item in call["unresolved"]} == {"calloc", "memcpy"}, call


def test_tail_calls_enter_declared_edges_at_the_callers_entry() -> None:
  aarch64 = [
    (0x1000, "prepare", 48, ["1000: bl 0x2000", "1004: add sp, sp, #0x30", "1008: b 0x9000 <free@plt>"]),
    (0x2000, "helper", 16, ["2000: b 0x9010 <calloc@plt>"]),
    (0x9000, "free@plt", None, ["9000: br x17"]),
    (0x9010, "calloc@plt", None, ["9010: br x17"]),
  ]
  call = review_preparation(program("aarch64-unknown-linux-gnu", aarch64), ["prepare"])["whole_calls"][0]
  edges = edges_by_name(call)
  # prepare released its frame before branching to free; helper tail-branches to calloc.
  assert edges["free"]["max_entry_depth_bytes"] == 0, edges
  assert edges["calloc"]["max_entry_depth_bytes"] == 48, edges
  assert call["owned_bound_bytes"] == 48 + 16 and not call["owned_unresolved"], call
  x86 = [(0x1000, "prepare", 24, ["1000: jmpq *0x7000(%rip) # 0x8008"])]
  call = review_preparation(program("x86_64-unknown-linux-gnu", x86, "8008 R_X86_64_GLOB_DAT free"), ["prepare"])["whole_calls"][0]
  assert edges_by_name(call)["free"]["max_entry_depth_bytes"] == 8, call
  # Without a call, prepare is a leaf and keeps its red zone.
  assert call["owned_bound_bytes"] == 8 + 24 + 128, call


def test_undeclared_imports_keep_the_owned_bound_unresolved() -> None:
  functions = [(0x1000, "prepare", 32, ["1000: callq *0x7000(%rip) # 0x8000", "1006: callq *0x7000(%rip) # 0x8008", "100c: retq"])]
  for dynamic, unresolved in (
    ("8000 R_X86_64_GLOB_DAT qsort\n8008 R_X86_64_GLOB_DAT calloc", "qsort"),
    ("8000 R_X86_64_GLOB_DAT dlsym\n8008 R_X86_64_GLOB_DAT calloc", "dlsym"),
    ("8000 R_X86_64_IRELATIVE *ABS*+0x2000\n8008 R_X86_64_GLOB_DAT calloc", "IFUNC resolver *ABS*+0x2000 (selected implementation unresolved)"),
  ):
    call = review_preparation(program("x86_64-unknown-linux-gnu", functions, dynamic), ["prepare"])["whole_calls"][0]
    assert call["owned_bound_bytes"] is None and call["whole_call_bound_bytes"] is None, call
    assert [(item["reason"], item["path"][-1]) for item in call["owned_unresolved"]] == [("external", unresolved)], call
    # The declared edge is still reported, but its depth is not a bound while the owned graph is unresolved.
    calloc = edges_by_name(call)["calloc"]
    assert calloc["max_entry_depth_bytes"] is None and calloc["recorded_entry_depth_bytes"] == 48, calloc
    assert any("unresolved owned call paths" in problem for problem in call["problems"]), call


def test_detection_has_no_declared_edge() -> None:
  # Detection is owned code. A std environment read below it, such as the removed
  # `RSCRYPTO_FORCE_AVX512` read, is neither cut nor declared: its subgraph stays
  # owned, so its blockers keep the root unbounded.
  functions = [
    (0x1000, "prepare", 32, ["1000: callq 0x2000", "1005: retq"]),
    (0x2000, "rscrypto::auth::mldsa::poly::Poly::ntt", 96, ["2000: callq 0x3000", "2005: retq"]),
    (0x3000, "rscrypto::platform::detect::hybrid_avx512_override", 48, ["3000: callq 0x4000", "3005: retq"]),
    (0x4000, "<std::sys::sync::rwlock::futex::RwLock>::read_contended", None, ["4000: callq *%r14", "4003: callq *0x4000(%rip) # 0x8000"]),
  ]
  dynamic = "8000 R_X86_64_GLOB_DAT syscall"
  call = review_preparation(program("x86_64-unknown-linux-gnu", functions, dynamic), ["prepare"])["whole_calls"][0]
  assert call["owned_bound_bytes"] is None and not call["declared_edges"], call
  assert {item["reason"] for item in call["owned_unresolved"]} == {"no frame record", "indirect", "external"}, call
  assert call["whole_call_bound_bytes"] is None, call


def test_getauxval_is_a_declared_libc_edge() -> None:
  functions = [
    (0x1000, "prepare", 64, ["1000: bl 0x3000", "1004: ret"]),
    (0x3000, "rscrypto::platform::detect::linux_hwcaps", 32, ["3000: bl 0x9000 <getauxval@plt>", "3004: ret"]),
    (0x9000, "getauxval@plt", None, ["9000: br x17"]),
  ]
  call = review_preparation(program("aarch64-unknown-linux-gnu", functions), ["prepare"])["whole_calls"][0]
  # Owned detection stays in the owned bound; only the libc read is an allowance.
  assert call["owned_bound_bytes"] == 64 + 32 and not call["owned_unresolved"], call
  getauxval = edges_by_name(call)["getauxval"]
  assert getauxval["kind"] == "libc" and getauxval["max_entry_depth_bytes"] == 64 + 32, getauxval
  assert call["missing_allowances"] == ["getauxval"], call


def test_owned_indirection_and_recursion_keep_the_owned_bound_null() -> None:
  for body in (["2000: callq *%rax", "2002: retq"], ["2000: callq 0x1000", "2005: retq"]):
    functions = [(0x1000, "prepare", 32, ["1000: callq *0x7000(%rip) # 0x8000", "1006: callq 0x2000", "100b: retq"]), (0x2000, "helper", 16, body)]
    call = review_preparation(program("x86_64-unknown-linux-gnu", functions, ALLOCATOR_IMPORTS), ["prepare"])["whole_calls"][0]
    assert call["owned_bound_bytes"] is None and call["whole_call_bound_bytes"] is None, call
    assert [item["reason"] for item in call["owned_unresolved"]] in (["indirect"], ["recursion"]), call
    assert edges_by_name(call)["calloc"]["max_entry_depth_bytes"] is None, call
  # Allowances cannot compose an unresolved owned graph.
  allowances: Allowances = {"libc": "fixture libc", "edges": {"calloc": 64}}
  call = review_preparation(program("x86_64-unknown-linux-gnu", functions, ALLOCATOR_IMPORTS), ["prepare"], allowances)["whole_calls"][0]
  assert call["whole_call_bound_bytes"] is None and not call["passed"], call
  missing_frame = [(0x1000, "prepare", 32, ["1000: callq 0x2000", "1005: retq"]), (0x2000, "helper", None, ["2000: subq %rdi, %rsp", "2003: retq"])]
  call = review_preparation(program("x86_64-unknown-linux-gnu", missing_frame), ["prepare"])["whole_calls"][0]
  assert call["owned_bound_bytes"] is None and call["owned_unresolved"][0]["reason"] == "no frame record", call


def test_allowances_compose_the_whole_call_bound(directory: Path) -> None:
  functions = allocating_preparation()

  def compose(edges: dict[str, int]) -> Report:
    allowances: Allowances = {"libc": "fixture libc 1.0", "edges": edges}
    return review_preparation(program("x86_64-unknown-linux-gnu", functions, ALLOCATOR_IMPORTS), ["prepare"], allowances)

  # max(owned 120, calloc 48 + 1000, memcpy 120 + 10)
  report = compose({"calloc": 1000, "memcpy": 10})
  call = report["whole_calls"][0]
  assert call["whole_call_bound_bytes"] == 1048 and call["passed"] and report["passed"], call
  assert call["whole_call_bound_basis"] == "owned bound composed with measured declared-edge allowances", call
  # A small allowance never lowers the bound below the owned frames.
  assert compose({"calloc": 0, "memcpy": 0})["whole_calls"][0]["whole_call_bound_bytes"] == 120
  assert compose({"calloc": 0, "memcpy": 900})["whole_calls"][0]["whole_call_bound_bytes"] == 1020
  partial = compose({"calloc": 1000})["whole_calls"][0]
  assert partial["whole_call_bound_bytes"] is None and partial["missing_allowances"] == ["memcpy"], partial
  oversized = compose({"calloc": 8 * 1024 * 1024, "memcpy": 0})["whole_calls"][0]
  assert oversized["whole_call_bound_bytes"] == 8 * 1024 * 1024 + 48 and not oversized["passed"], oversized

  path = directory / "allowances.json"
  for invalid in (
    {"x86_64-unknown-linux-gnu": {"edges": {"calloc": 1}}},
    {"x86_64-unknown-linux-gnu": {"libc": " ", "edges": {"calloc": 1}}},
    {"x86_64-unknown-linux-gnu": {"libc": "glibc", "edges": {"qsort": 1}}},
    {"x86_64-unknown-linux-gnu": {"libc": "glibc", "edges": {"calloc": -1}}},
    {"x86_64-unknown-linux-gnu": {"libc": "glibc", "edges": {"calloc": True}}},
    {"x86_64-unknown-linux-gnu": {"libc": "glibc", "edges": {}, "measured": "yes"}},
    {"x86_64-apple-darwin": {"libc": "libSystem", "edges": {}}},
  ):
    path.write_text(json.dumps(invalid))
    try:
      load_allowances(path)
    except SystemExit:
      pass
    else:
      raise AssertionError(f"invalid allowances accepted: {invalid}")
  valid = {"x86_64-unknown-linux-gnu": {"libc": "glibc 2.39", "edges": {"calloc": 1, "getauxval": 2}}}
  path.write_text(json.dumps(valid))
  assert load_allowances(path) == valid


def test_whole_call_groups_select_their_roots() -> None:
  assert whole_call_roots("mldsa-preparation") == PREPARATION_ROOTS
  every = whole_call_roots("all")
  assert len(every) == len(set(every)) == sum(map(len, WHOLE_CALL_GROUPS.values())), every
  assert whole_call_roots("mlkem,mlkem") == WHOLE_CALL_GROUPS["mlkem"]
  for invalid in ("", "mldsa", "mlkem,aead"):
    try:
      whole_call_roots(invalid)
    except ValueError:
      pass
    else:
      raise AssertionError(f"accepted whole-call groups {invalid!r}")


def main() -> None:
  with tempfile.TemporaryDirectory() as temporary:
    directory = Path(temporary)
    test_s390x_detection_is_reported_not_dropped(directory)
    test_detection_free_worker_passes(directory)
    test_depth_beyond_scrub_fails(directory)
    test_caller_without_scrub_and_recursion_fail(directory)
    test_power_local_entries_returns_and_red_zone(directory)
    test_riscv_auipc_pairs_labels_and_returns(directory)
    test_x86_got_imports_call_slots_and_red_zone(directory)
    test_x86_register_held_imports(directory)
    test_cleanup_that_only_the_unwinder_enters_does_not_count(directory)
    test_aarch64_leaf_assembly_frames(directory)
    test_s390x_runtime_leaf_without_a_record(directory)
    test_aarch64_tail_scrub_counts_the_caller_frame(directory)
    test_worker_that_calls_a_worker_needs_the_outer_scrub(directory)
    test_closure_between_the_scrub_and_a_worker_is_a_worker(directory)
    test_jump_to_a_worker_needs_the_scrub(directory)
    test_shared_workers_are_reviewed_below_each_scrub(directory)
    test_a_scrubbed_worker_counts_the_worker_that_it_does_not_scrub(directory)
    test_scrub_words_follow_the_target(directory)
    test_register_kernels_must_not_use_the_stack(directory)
    test_each_kernel_selects_its_scrub(directory)
    test_windows_frames_and_imports(directory)
    test_macos_imports(directory)
    test_panic_exits_are_listed_and_not_counted(directory)
    test_target_and_portable_scoped_boundaries_are_skipped(directory)
  test_record_parsers()
  test_preparation_never_turns_unknown_frames_into_a_bound()
  test_preparation_resolves_relative_calls_but_not_ifuncs_or_memory_imports()
  test_got_value_cannot_cross_an_unproved_control_flow_join()
  test_branch_beyond_last_function_is_not_a_recursive_call()
  test_assembly_loop_cannot_hide_repeated_stack_growth()
  test_power_and_riscv_frames_without_a_record()
  test_x86_indexed_stack_load_keeps_the_frame()
  test_x86_save_slot_assembly_frame()
  test_x86_frame_pointer_assembly_frame()
  test_scrubbed_workers_fit_the_words_in_their_names()
  test_worker_names_show_the_function_of_their_work()
  test_thumb_frames()
  test_assembly_continuations_share_one_frame()
  test_aarch64_labels_split_one_routine()
  test_x86_checked_jump_tables_stay_inside_their_function()
  test_x86_unchecked_jump_tables_need_the_compiler_record()
  test_s390x_and_riscv_checked_jump_tables()
  test_s390x_and_riscv_tables_from_the_compiler_record()
  test_s390x_unlabelled_plt_keeps_allocator_edges_separate()
  test_riscv_call_clobbers_an_auipc_temporary()
  test_declared_libc_edges_charge_only_the_call_site()
  test_tail_calls_enter_declared_edges_at_the_callers_entry()
  test_undeclared_imports_keep_the_owned_bound_unresolved()
  test_detection_has_no_declared_edge()
  test_getauxval_is_a_declared_libc_edge()
  test_whole_call_groups_select_their_roots()
  test_owned_indirection_and_recursion_keep_the_owned_bound_null()
  with tempfile.TemporaryDirectory() as temporary:
    test_allowances_compose_the_whole_call_bound(Path(temporary))
  with tempfile.TemporaryDirectory() as temporary:
    test_budgets_bound_each_root(Path(temporary))
  print("frames tests passed")


if __name__ == "__main__":
  main()
