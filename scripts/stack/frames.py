"""Review secret-worker stack depth in linked release artifacts.

A secret worker runs below a public frame, and the scrub that follows it
overwrites a fixed region of that dead stack. This review proves, for one
linked binary, that every worker path fits inside the scrub region. `BOUNDARIES`
names the workers with a hand-written scrub; `review_scrubbed` finds each worker
of the `scrubbed` helper of `rscrypto` and of `rscrypto-rustls`. Users build with
another profile than this repository, so the review covers both of `PROFILES`.

Frames come from the compiler: from the `.stack_sizes` records of an ELF program
(`-Z emit-stack-sizes`), or for Windows and macOS from its `prolog-epilog` remarks.
Code without a record, such as hand-written assembly, gets a frame derived from its
instructions when every stack-pointer change is provably bounded (see
`assembly_region`); each derived frame is listed as an assumption.
Calls come from the linked disassembly and are resolved by address;
a jump table whose entries stay inside its function is resolved too, when a
bound check or the compiler's table record (`-emit-jump-table-sizes-section`)
bounds its index (see `jump_table_targets`).
A path is unbounded when it reaches a function without a frame record or a
derivable frame, an indirect transfer, an unresolved external target, or
recursion. Unbounded paths and
capability detection reachable from a worker are reported, never dropped, and
each fails the review. Panic exits are listed separately, because they do not
return. In the default profile they unwind: the unwinder saves the registers deeper
than each scrub, so no scrub covers a panic.

`--mldsa-preparation` reviews whole preparation calls instead. Besides the
whole-call traversal, it reports an owned bound that stops at declared libc
imports and cold capability detection, with each edge's entry depth. A
whole-call bound composes that owned bound with measured `--allowances`.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/lib"))
from evidence_bundle import digest as sha256

CRATE = ROOT / "tools" / "frame-review"
BINARY = "rscrypto-frame-review"
# The release profile of this repository, and the default release profile of Cargo.
PROFILES = ("release-symbols", "default-symbols")
# Builds and reviews that run at the same time. Link-time optimization needs much memory.
JOBS = 3


def mnemonics(names: str) -> frozenset[str]:
  return frozenset(names.split())


@dataclass(frozen=True)
class Arch:
  # Bytes a call pushes below the caller's stack pointer before the callee's
  # recorded frame begins.
  call_slot: int
  # Bytes below the stack pointer that a function may use without allocating.
  red_zone: int


ARCHES = {
  "x86_64-unknown-linux-gnu": Arch(call_slot=8, red_zone=128),
  "aarch64-unknown-linux-gnu": Arch(call_slot=0, red_zone=0),
  "powerpc64le-unknown-linux-gnu": Arch(call_slot=0, red_zone=288),
  "s390x-unknown-linux-gnu": Arch(call_slot=0, red_zone=0),
  "riscv64gc-unknown-linux-gnu": Arch(call_slot=0, red_zone=0),
  "x86_64-pc-windows-msvc": Arch(call_slot=8, red_zone=0),
  "aarch64-pc-windows-msvc": Arch(call_slot=0, red_zone=0),
  # Apple's ABI has a red zone, but LLVM uses none on Arm64, and the memory routines of macOS use no stack.
  "aarch64-apple-darwin": Arch(call_slot=0, red_zone=0),
  "thumbv6m-none-eabi": Arch(call_slot=0, red_zone=0),
}


def has_frame_section(target: str) -> bool:
  """Whether the linked program holds the compiler's `.stack_sizes` records. Only ELF programs do."""
  return "linux" in target or target.endswith("-none-eabi")


def frame_remarks(binary: Path) -> Path:
  """The compiler's remarks with the frame of each function, for a program without `.stack_sizes` records."""
  return binary.with_name(f"{BINARY}.frames.yaml")


def library_workers(binary: Path) -> Path:
  """The names of the `scrubbed` workers in the compiled libraries, also of those that the program does not link."""
  return binary.with_name(f"{BINARY}.workers.txt")


RUST_ARCH = {"powerpc64le": "powerpc64", "riscv64gc": "riscv64", "thumbv6m": "arm"}
# Under this calling convention, each function saves the vector registers `xmm6` to `xmm15` that it uses.
WINDOWS_X64 = frozenset({"x86_64-pc-windows-msvc"})
X86_64 = WINDOWS_X64 | {"x86_64-unknown-linux-gnu"}
LINUX_TARGETS = [target for target in ARCHES if "linux" in target]


@dataclass(frozen=True)
class Boundary:
  """One scrubbed secret-worker boundary in the source."""

  name: str
  workers: re.Pattern[str]
  # The `source` constant that holds the words of the scrub.
  source: Path
  constant: str
  scrub: str = "rscrypto::backend::stack::scrub_dead_stack"
  # Targets whose artifact links the workers; None means every reviewed target.
  targets: frozenset[str] | None = None
  # Whether a portable-only build links the workers.
  portable: bool = True
  # Whether the workers also process public data. Then a caller needs no scrub, and the review starts from
  # each function that has one: whatever it calls on a path to a worker must fit in that scrub.
  shared: bool = False
  # Workers without a scrub, because they keep each secret word in registers. They must not use the stack.
  registers: re.Pattern[str] | None = None


BOUNDARIES = [
  Boundary(
    name="AES outside the x86-64 and Arm64 kernels",
    workers=re.compile(
      r"^<rscrypto::aead::aes::AesEncKey<(?:11|15)>>::(?:rekey|rekey_gcm::<.*>|ctr32_encrypt_be|encrypt_block_prefix_5_in_memory)$"
      r"|^<rscrypto::aead::aes::inverse::Aes128DecKey>::rekey$"
      r"|^rscrypto::aead::aes::inverse::aes128_decrypt_block$"
      r"|^rscrypto::aead::aes::(?:aes128_serial_worker::<.*>|ppc_gcm_pass::<(?:11|15), (?:true|false)>)$"
      r"|^<rscrypto::aead::aes_gcm::Gcm<(?:11|15)>>::hash$"
      r"|^rscrypto::aead::aes_gcm_siv::(?:crypt_generic_worker|crypt_ppc|crypt_s390x)::<(?:11|15), (?:true|false)>$"
      r"|^<rscrypto::aead::aes_siv_cmac256::AesSivCmac256>::ctr_xor_batches::<8>$"
    ),
    source=ROOT / "src" / "aead" / "aes.rs",
    constant="BLOCK_STACK_SCRUB_WORDS",
  ),
  Boundary(
    name="AES-GCM x86-64 VAES message tails",
    workers=re.compile(r"^rscrypto::aead::aes::x86_short::(?:seal|open)_worker::<(?:11|15)>$"),
    scrub="rscrypto::backend::stack::scrub_dead_stack_avx512",
    source=ROOT / "src" / "aead" / "aes" / "x86_64_short.rs",
    constant="STACK_SCRUB_WORDS",
    targets=X86_64,
    portable=False,
  ),
  Boundary(
    name="ChaCha20-Poly1305 x86-64 AVX-512 beyond one pass",
    workers=re.compile(r"^rscrypto::backend::chacha20::x86_avx512::columns$|^rscrypto::aead::poly1305::run::<"),
    scrub="rscrypto::backend::stack::scrub_dead_stack_avx512",
    source=ROOT / "src" / "aead" / "chacha20poly1305" / "x86_64_avx512.rs",
    constant="STACK_SCRUB_WORDS",
    targets=X86_64,
    portable=False,
    shared=True,
  ),
  Boundary(
    name="ChaCha20-Poly1305 x86-64 AVX-512 one-pass open",
    workers=re.compile(r"^rscrypto::aead::chacha20poly1305::x86_64_avx512::open_one_pass::<[12]>$"),
    scrub="rscrypto::backend::stack::scrub_dead_stack_avx512",
    source=ROOT / "src" / "aead" / "chacha20poly1305" / "x86_64_avx512.rs",
    constant="ONE_PASS_STACK_SCRUB_WORDS",
    targets=X86_64,
    portable=False,
  ),
  Boundary(
    name="SHA-256 kernels under HMAC",
    workers=re.compile(r"^<rscrypto::hashes::crypto::sha256::Sha256>::compress_blocks_portable$|^rscrypto::hashes::crypto::sha256::riscv64::compress_blocks_zknh$"),
    source=ROOT / "src" / "hashes" / "crypto" / "sha256" / "kernels.rs",
    constant="STACK_SCRUB_WORDS",
    shared=True,
    registers=re.compile(r"^rscrypto::hashes::crypto::sha256::(?:kernels|x86_64|aarch64)::compress_blocks_(?:x86_sha|sha_ni|aarch64_sha2|s390x_kimd)$"),
  ),
  Boundary(
    name="SHA-256 instructions under HMAC",
    workers=re.compile(r"^rscrypto::hashes::crypto::sha256::(?:kernels::compress_blocks_x86_sha|x86_64::compress_blocks_sha_ni)$"),
    source=ROOT / "src" / "hashes" / "crypto" / "sha256" / "kernels.rs",
    constant="X86_SHA_SCRUB_WORDS",
    targets=WINDOWS_X64,
    shared=True,
  ),
  Boundary(
    name="SHA-512 kernels under HMAC",
    workers=re.compile(
      r"^<rscrypto::hashes::crypto::sha512::Sha512>::compress_blocks_portable$"
      r"|^rscrypto::hashes::crypto::sha512::(?:x86_64_vector::rscrypto_sha512_compress_(?:avx2|avx512vl)|riscv64::compress_blocks_zknh)$"
    ),
    source=ROOT / "src" / "hashes" / "crypto" / "sha512" / "kernels.rs",
    constant="STACK_SCRUB_WORDS",
    shared=True,
    registers=re.compile(r"^rscrypto::hashes::crypto::sha512::(?:kernels|x86_64|aarch64)::compress_blocks_(?:x86_sha512|sha512_ni|aarch64_sha512|s390x_kimd)$"),
  ),
  Boundary(
    name="SHA-512 instructions under HMAC",
    workers=re.compile(r"^rscrypto::hashes::crypto::sha512::(?:kernels::compress_blocks_x86_sha512|x86_64::compress_blocks_sha512_ni)$"),
    source=ROOT / "src" / "hashes" / "crypto" / "sha512" / "kernels.rs",
    constant="X86_SHA512_SCRUB_WORDS",
    targets=WINDOWS_X64,
    shared=True,
  ),
  Boundary(
    name="keyed BLAKE3 kernels for one lane",
    workers=re.compile(
      r"^rscrypto::hashes::crypto::blake3::kernels::(?:compress_blocks|compress_in_place|parent_cv|root_output_block)_portable$"
      r"|^rscrypto::hashes::crypto::blake3::x86_64::(?:compress_blocks|parent_cv|root_output_block)_(?:sse41|avx2)$"
      r"|^rscrypto::hashes::crypto::blake3::x86_64::compress_in_place_(?:sse41|avx2)_bytes$"
    ),
    source=ROOT / "src" / "hashes" / "crypto" / "blake3" / "kernels.rs",
    constant="LANE_SCRUB_WORDS",
    shared=True,
    registers=re.compile(r"^rscrypto::hashes::crypto::blake3::(?:aarch64::compress(?:_blocks)?|x86_64::(?:one_lane::rows|row_lanes::row_lanes::<\d+>))$"),
  ),
  Boundary(
    name="keyed BLAKE3 kernel for one lane of Zen 5",
    workers=re.compile(r"^rscrypto::hashes::crypto::blake3::x86_64::one_lane::scalar$"),
    scrub="rscrypto::backend::stack::scrub_dead_stack_avx512",
    source=ROOT / "src" / "hashes" / "crypto" / "blake3" / "kernels.rs",
    constant="ZEN5_SCRUB_WORDS",
    targets=X86_64,
    shared=True,
  ),
]

DETECTION = re.compile(
  r"rscrypto::platform::detect|rscrypto::platform::caps|std_detect|"
  r"\bgetauxval\b|\bis_[a-z0-9_]+_feature_detected\b"
)
PANIC_EXIT = re.compile(
  r"^(core::panicking::|core::slice::index::|core::str::slice_error_fail|"
  r"<core::slice::index::RangeError>::report$|core::slice::copy_from_slice_impl::len_mismatch_fail$|"
  r"core::option::(unwrap|expect)_failed|core::result::unwrap_failed|"
  r"alloc::alloc::handle_alloc_error|alloc::raw_vec::handle_error|core::num::imp::overflow_panic::|"
  r"std::process::abort|std::sys::pal::.*::abort_internal|core::cell::panic_already_)"
)
# Historical scrub reviews assume these libc routines are leaves. Whole-call
# preparation reviews do not make this assumption: imports and IFUNC selection
# require evidence from the actual deployed libc and loader.
EXTERNAL_LEAVES = {"memcpy", "memmove", "memset", "memcmp", "bcmp", "bzero"}
# Preparation reviews stop at these edges and record the stack depth at their
# entry. Each edge needs a separately measured allowance for the deployed libc
# (and, for `getauxval`, the kernel); none is assumed frameless. `getauxval` is
# the AArch64, POWER, and IBM Z Linux capability read. Cold first-call capability
# detection is otherwise owned code: the lock-free cache, CPUID, STFLE, and
# RISC-V hwprobe. `getpid`, `mmap`, and `madvise` are the process-origin calls of
# `src/platform/process.rs`, system-call wrappers in glibc 2.39
# (`sysdeps/unix/sysv/linux/syscalls.list`, `sysdeps/unix/syscalls.list`, and
# `sysdeps/unix/sysv/linux/mmap64.c`). `getrandom` and `__errno_location` are the
# operating-system entropy calls of `getrandom`. The last two groups are the
# allocator, the entropy, and the capability calls of Windows and macOS. Any other
# import, including IFUNC relocations, remains unresolved. `__tls_get_addr` finds a
# thread-local value on RISC-V, where the linker does not replace the call.
DECLARED_LIBC = {
  "__tls_get_addr",
  "calloc",
  "malloc",
  "realloc",
  "posix_memalign",
  "free",
  "memcpy",
  "memmove",
  "memset",
  "memcmp",
  "bcmp",
  "getauxval",
  "getpid",
  "mmap",
  "madvise",
  "getrandom",
  "__errno_location",
  "HeapAlloc",
  "HeapReAlloc",
  "HeapFree",
  "GetProcessHeap",
  "ProcessPrng",
  "IsProcessorFeaturePresent",
  "bzero",
  "CCRandomGenerateBytes",
  "pthread_atfork",
  "sysctlbyname",
}
# The caller of each `scrubbed` worker overwrites as many eight-byte words as the worker's name says. The library and
# the provider for rustls have a scrub of their own.
SCRUB_MODULE = r"^(rscrypto::backend::stack|rscrypto_rustls::scrub)"
SCRUBBED_WORKER = re.compile(rf"{SCRUB_MODULE}::scrubbed::worker::<(\d+), ")
SCRUB = re.compile(rf"{SCRUB_MODULE}::scrub_dead_stack(?:_avx512)?::<(\d+)>$")
# The entropy source of the provider's caller: each indirect call in a worker of the provider, and the source of a
# recorded run.
ENTROPY_SOURCE = "SecureRandom::fill"
REPLAY_SOURCE = "rscrypto_rustls::replay::draw"
# These routines and the entropy source get no secret, but their first frames save the registers of the worker.
SAVED_REGISTERS = 512
# These routines save no register.
STACKLESS_LIBC = EXTERNAL_LEAVES | {"getauxval", "__errno_location"}
# A worker without a scrub may store only its return address and frame pointer (AArch64).
FRAME_RECORD = 16

HEADER = re.compile(r"^([0-9a-f]+) <(.+)>:$")
INSTRUCTION = re.compile(r"^\s*([0-9a-f]+):\s+(\S+)(?:\s+(.*))?$")
ANNOTATION = re.compile(r"\s*<([^>]+)>\s*$")


@dataclass
class Edge:
  kind: str  # call, tail, import, import-tail, indirect, external, jump-table
  source: int
  target: int | None = None
  name: str | None = None
  # The instructions that a jump table reaches.
  entries: frozenset[int] = frozenset()


@dataclass
class Function:
  address: int
  name: str
  demangled: str
  frame: int | None = None
  edges: list[Edge] = field(default_factory=list)
  instructions: list[tuple[str, str]] = field(default_factory=list)
  instruction_addresses: set[int] = field(default_factory=set)


@dataclass
class Program:
  target: str
  functions: dict[int, Function]
  starts: list[int]
  # Every resolved direct branch destination in the binary.
  branch_targets: set[int] = field(default_factory=set)
  # Every function name in the binary. Functions with the same code can have one address.
  names: set[str] = field(default_factory=set)

  def containing(self, address: int) -> Function | None:
    low, high = 0, len(self.starts)
    while low < high:
      middle = (low + high) // 2
      if self.starts[middle] <= address:
        low = middle + 1
      else:
        high = middle
    if low == 0:
      return None
    function = self.functions[self.starts[low - 1]]
    return function if address in function.instruction_addresses else None

  def named(self, pattern: re.Pattern[str]) -> list[Function]:
    return [function for function in self.functions.values() if pattern.search(function.demangled)]


def llvm_tool(name: str) -> Path:
  sysroot = subprocess.run(["rustc", "--print", "sysroot"], check=True, capture_output=True, text=True, cwd=ROOT).stdout.strip()
  host = subprocess.run(["rustc", "--print", "host-tuple"], check=True, capture_output=True, text=True, cwd=ROOT).stdout.strip()
  path = Path(sysroot) / "lib" / "rustlib" / host / "bin" / name
  if not path.is_file():
    raise SystemExit(f"{name} is missing from the pinned toolchain; install the llvm-tools component")
  return path


def run(tool: str, *args: str) -> str:
  return subprocess.run([str(llvm_tool(tool)), *args], check=True, capture_output=True, text=True).stdout


# The compiler adds a hash to the name of a local function that other codegen units call.
UNIT_SUFFIX = re.compile(r" \(\.llvm\.\d+\)$")


def parse_symbols(mangled: str, demangled: str, prefix: str = "") -> dict[int, tuple[str, str]]:
  """Map each defined function address to its first mangled and demangled name, without the `prefix` of the format.

  The compiler and the linker merge functions with the same code. Then the name of a `scrubbed` worker comes first,
  because the review finds the worker by this name.
  """
  symbols: dict[int, tuple[str, str]] = {}
  rows = zip(mangled.splitlines(), demangled.splitlines(), strict=True)
  for raw, readable in rows:
    raw_fields = raw.split(maxsplit=2)
    readable_fields = readable.split(maxsplit=2)
    if len(raw_fields) != 3 or raw_fields[1] not in {"t", "T", "W", "w"} or raw_fields[2].startswith(".L"):
      continue
    if raw_fields[:2] != readable_fields[:2]:
      raise ValueError(f"mangled and demangled symbol tables disagree at {raw!r}")
    address, name = int(raw_fields[0], 16), UNIT_SUFFIX.sub("", readable_fields[2].removeprefix(prefix))
    if address not in symbols or (SCRUBBED_WORKER.match(name) and not SCRUBBED_WORKER.match(symbols[address][1])):
      symbols[address] = (raw_fields[2].removeprefix(prefix), name)
  return symbols


def parse_stack_sizes(text: str) -> dict[str, int]:
  sizes: dict[str, int] = {}
  names: list[str] = []
  for line in text.splitlines():
    line = line.strip()
    if line.startswith("Functions: ["):
      names = [name.strip() for name in line.removeprefix("Functions: [").removesuffix("]").split(",")]
    elif line.startswith("Size: "):
      size = int(line.removeprefix("Size: "), 0)
      for name in names:
        sizes[name] = size
      names = []
  return sizes


# The compiler can wrap the location, which is a line of its own.
FRAME_REMARK = re.compile(r"^Pass: +prolog-epilog\nName: +StackSize\n(?:DebugLoc: .*\n(?: +.*\n)*)?Function: +(\S+)\nArgs:\n  - NumStackBytes: +'(\d+)'$", re.MULTILINE)


def parse_frame_remarks(remarks: str, mangled: str, prefix: str) -> dict[str, int]:
  """The frame of each function from the compiler's remarks. Every name of an address gets the record of one of them."""
  sizes: dict[str, int] = {}
  for recorded_name, size in FRAME_REMARK.findall(remarks):
    # The macOS linker drops the suffix of a local function that another codegen unit calls.
    recorded_name = recorded_name.strip("'")
    for name in {recorded_name, recorded_name.partition(".llvm.")[0]}:
      sizes[name] = max(int(size), sizes.get(name, 0))
  names: dict[str, list[str]] = {}
  for line in mangled.splitlines():
    address, _, name = line.split(maxsplit=2)
    names.setdefault(address, []).append(name.removeprefix(prefix))
  for group in names.values():
    if recorded := [sizes[name] for name in group if name in sizes]:
      sizes.update(dict.fromkeys(group, max(recorded)))
  return sizes


# Each form rounds the stack pointer down to a multiple of the alignment. Group 1 gives the alignment.
REALIGNMENTS = {
  "x86_64": (re.compile(r"^andq \$-(0x[0-9a-f]+), %rsp$", re.MULTILINE), lambda value: value),
  "aarch64": (re.compile(r"^and sp, x\d+, #(0x[0-9a-f]+)$", re.MULTILINE), lambda value: (1 << 64) - value),
  "riscv64gc": (re.compile(r"^andi sp, sp, -(0x[0-9a-f]+)$", re.MULTILINE), lambda value: value),
  "powerpc64le": (re.compile(r"^clrldi \d+, 1, (\d+)$", re.MULTILINE), lambda value: 1 << (64 - value)),
  "thumbv6m": (re.compile(r"^lsls r\d, r\d, #(0x[0-9a-f]+)\nmov sp, r\d$", re.MULTILINE), lambda value: 1 << value),
}


def realignment_gap(target: str, instructions: list[tuple[str, str]]) -> int:
  """The bytes that a frame can use beyond its record, when it starts at a multiple of a large alignment.

  The record leaves out the gap that the rounded stack pointer leaves. On x86-64 Linux, the compiler also rounds the
  area below the saved registers up to that alignment, and the record leaves out these bytes too. IBM Z has no such
  frame.
  """
  if (form := REALIGNMENTS.get(target.split("-", 1)[0])) is None:
    return 0
  pattern, alignment = form
  body = "\n".join(f"{mnemonic} {ANNOTATION.sub('', operands).strip()}" for mnemonic, operands in instructions)
  gap = max((alignment(int(value, 0)) - 8 for value in pattern.findall(body)), default=0)
  return 2 * gap if target == "x86_64-unknown-linux-gnu" else gap


def target_address(operands: str) -> int | None:
  """Return the absolute target objdump prints as the last branch operand."""
  operand = ANNOTATION.sub("", operands).rsplit(",", 1)[-1].strip()
  if re.fullmatch(r"0x[0-9a-f]+", operand) is None:
    return None
  return int(operand, 16)


THUMB_BRANCH = re.compile(r"b(?:eq|ne|hs|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le)?")


def classify(target: str, mnemonic: str, operands: str) -> str | None:
  """Return call, branch, indirect-call, indirect-jump, or None for one instruction."""
  arch = target.split("-", 1)[0]
  if arch == "x86_64":
    if mnemonic.startswith("call"):
      return "indirect-call" if "*" in operands else "call"
    if mnemonic.startswith("j"):
      return "indirect-jump" if "*" in operands else "branch"
    return None
  if arch == "aarch64":
    if mnemonic in {"bl"}:
      return "call"
    if mnemonic in {"blr", "blraa", "blraaz", "blrab", "blrabz"}:
      return "indirect-call"
    if mnemonic in {"br", "braa", "braaz", "brab", "brabz"}:
      return "indirect-jump"
    if mnemonic == "b" or mnemonic.startswith("b.") or mnemonic in {"cbz", "cbnz", "tbz", "tbnz"}:
      return "branch"
    return None
  if arch == "powerpc64le":
    if mnemonic in {"bl", "bla"}:
      return "call"
    if mnemonic.endswith(("ctrl", "lrl")):
      return "indirect-call"
    if mnemonic in {"bctr", "bcctr"} or (mnemonic.endswith("ctr") and mnemonic.startswith("b")):
      return "indirect-jump"
    if mnemonic.endswith("lr"):
      return None  # returns and conditional returns
    if mnemonic.startswith("b"):
      return "branch"
    return None
  if arch == "s390x":
    if mnemonic in {"brasl", "bras", "jasl", "jas"}:
      return "call"
    if mnemonic in {"basr", "bas"}:
      return "indirect-call"
    if mnemonic in {"br", "bcr"} or (mnemonic.startswith("b") and mnemonic.endswith("r")):
      return None if "%r14" in operands else "indirect-jump"
    if mnemonic.startswith(("j", "br", "crj", "cgrj", "cij", "cgij", "clrj", "clgrj", "clij", "clgij")):
      return "branch"
    return None
  if arch.startswith("thumb"):
    if mnemonic in {"bl", "blx"}:
      return "call" if mnemonic == "bl" else "indirect-call"
    if mnemonic == "bx" or operands.startswith("pc,"):
      return None if operands.endswith("lr") else "indirect-jump"
    return "branch" if THUMB_BRANCH.fullmatch(mnemonic) else None
  if arch.startswith("riscv"):
    if mnemonic in {"jal", "c.jal"}:
      first = operands.split(",", 1)[0].strip()
      return "branch" if first == "zero" else "call"
    if mnemonic in {"j", "c.j"} or mnemonic.startswith(("b", "c.b")):
      return "branch"
    return None
  raise ValueError(f"unsupported target {target}")


RISCV_REGISTER_OFFSET = re.compile(r"(-?0x[0-9a-f]+|-?\d+)\((\w+)\)")


def riscv_jalr(operands: str, upper: dict[str, int]) -> tuple[str, int | None]:
  """Resolve `jalr`/`jr` through a preceding `auipc`; return (kind, target)."""
  text = ANNOTATION.sub("", operands).strip()
  parts = [part.strip() for part in text.split(",")]
  link = "ra"
  if len(parts) == 2:
    link, text = parts
  elif len(parts) == 3:
    link, base, offset = parts
    text = f"{offset}({base})"
  match = RISCV_REGISTER_OFFSET.fullmatch(text)
  if match is None:
    base, offset = text, 0
  else:
    offset, base = int(match.group(1), 0), match.group(2)
  calls = link != "zero"
  if base == "ra" and not calls:
    return ("return", None)
  if base not in upper:
    return ("indirect-call" if calls else "indirect-jump", None)
  return ("call" if calls else "branch", (upper[base] + offset) & ((1 << 64) - 1))


GOT_SLOT = re.compile(r"\*0x[0-9a-f]+\(%rip\)\s+#\s+0x([0-9a-f]+)")
GOT_LOAD = re.compile(r"^-?0x[0-9a-f]+\(%rip\),\s*(%\w+)\s+#\s+0x([0-9a-f]+)")
X86_PRESERVED_IMPORTS = {"%rbx", "%rbp", "%r12", "%r13", "%r14", "%r15"}
X86_CALL_CLOBBERED = {"%rax", "%rcx", "%rdx", "%rsi", "%rdi", "%r8", "%r9", "%r10", "%r11"}
# Instructions whose only general-register write is their explicit last operand.
# Any other instruction may write a caller-saved register implicitly (`cqto`, string
# operations, `syscall`, ...), so it ends every caller-saved proof. `mulq` writes `%rax` and `%rdx`.
X86_EXPLICIT_WRITES = mnemonics("""
movq movl movw movb movabsq movzbl movzwl movzbq movzwq movsbl movswl movsbq movswq movslq leaq leal xorl xorq addl
addq subl subq andl andq orl orq cmpb cmpw cmpl cmpq testb testw testl testq incl incq decl decq negl negq notl
notq shll shlq shrl shrq sarl sarq nop nopl nopw pushq popq movups movaps movdqu movdqa xorps pxor vmovups vmovaps
vmovdqu vmovdqa vxorps vpxor bswapl bswapq adcl adcq sbbl sbbq roll rolq rorl rorq
""")
X86_LEGACY_REGISTERS = {
  "%rax": ("%eax", "%ax", "%al", "%ah"),
  "%rbx": ("%ebx", "%bx", "%bl", "%bh"),
  "%rcx": ("%ecx", "%cx", "%cl", "%ch"),
  "%rdx": ("%edx", "%dx", "%dl", "%dh"),
  "%rsi": ("%esi", "%si", "%sil"),
  "%rdi": ("%edi", "%di", "%dil"),
  "%rbp": ("%ebp", "%bp", "%bpl"),
  "%rsp": ("%esp", "%sp", "%spl"),
}
X86_PARENT_REGISTER = {alias: parent for parent, aliases in X86_LEGACY_REGISTERS.items() for alias in aliases}


def x86_destination(operands: str) -> str | None:
  """The register an AT&T-syntax instruction writes, if its last operand is one."""
  text = operands.split("#", 1)[0].strip()
  last = text.rsplit(",", 1)[-1].strip() if text else ""
  return last if re.fullmatch(r"%\w+", last) else None


def x86_parent_register(register: str) -> str:
  """The 64-bit general register that contains `register`, or `register` itself."""
  return X86_PARENT_REGISTER.get(register, re.sub(r"^(%r(?:[89]|1[0-5]))[dwb]$", r"\1", register))


def x86_import_step(target: str, state: dict, kind: str | None, mnemonic: str, operands: str, imports: dict[int, frozenset]) -> None:
  """Apply one x86-64 instruction to the imports that registers hold.

  Any instruction outside `X86_EXPLICIT_WRITES` ends every caller-saved proof.
  """
  if kind in {"call", "indirect-call"}:
    clobbered = X86_CALL_CLOBBERED - ({"%rsi", "%rdi"} if "windows" in target else set())
  elif kind is not None or mnemonic in X86_EXPLICIT_WRITES or mnemonic.startswith(("cmov", "set")):
    clobbered = set()
  else:
    clobbered = {"%rax", "%rdx"} if mnemonic == "mulq" else X86_CALL_CLOBBERED
  for register in clobbered:
    state.pop(register, None)
  if kind is not None:
    return
  value = state.get(operands.split(",", 1)[0].strip()) if mnemonic == "movq" else None
  if mnemonic.startswith(("xchg", "xadd", "mulx", "cmpxchg", "cpuid", "leave", "enter")):
    state.clear()  # implicit or multiple destinations; no partial proof
  if mnemonic == "movq" and (load := GOT_LOAD.match(operands)):
    value = imports.get(int(load.group(2), 16))
  if destination := x86_destination(operands):
    destination = x86_parent_register(destination)
    state.pop(destination, None)
    if value is not None and destination in X86_PRESERVED_IMPORTS | X86_CALL_CLOBBERED:
      state[destination] = value


AARCH64_SLOT_LOAD = re.compile(r"(x\d+), \[(x\d+)(?:, #(0x[0-9a-f]+))?\]")
AARCH64_COPY = re.compile(r"(x\d+), (x\d+)")
AARCH64_PRESERVED = {f"x{number}" for number in range(19, 29)}


def aarch64_import_step(_target: str, state: dict, kind: str | None, mnemonic: str, operands: str, imports: dict[int, frozenset]) -> None:
  """Apply one AArch64 instruction to the imports, and to the pages of `adrp`, that registers hold.

  Any instruction other than the page address, the load from a slot, and the copy can write each register that it names.
  """
  if kind in {"call", "indirect-call"}:
    for register in state.keys() - AARCH64_PRESERVED:
      del state[register]
    return
  text = ANNOTATION.sub("", operands).strip()
  value = None
  if mnemonic == "ldr" and (load := AARCH64_SLOT_LOAD.fullmatch(text)):
    text = load[1]
    if isinstance(page := state.get(load[2]), tuple):
      value = imports.get(page[0] + int(load[3] or "0", 0))
  elif mnemonic == "mov" and (copy := AARCH64_COPY.fullmatch(text)):
    text, value = copy[1], state.get(copy[2])
  elif mnemonic == "adrp" and (page_address := target_address(operands)) is not None:
    text, value = text.split(",", 1)[0], (page_address,)
  for number in re.findall(r"\b[xw](\d+)\b", text):
    state.pop(f"x{number}", None)
  if value is not None:
    state[text] = value


def join_registers(left: dict, right: dict) -> dict:
  """What each register holds after two paths join: one of the targets of both paths, or the same page."""
  both = ((register, left[register], right[register]) for register in left.keys() & right.keys())
  return {register: one if one == other else one | other for register, one, other in both if one == other or isinstance(one, frozenset) and isinstance(other, frozenset)}


AARCH64_SP_SUB = re.compile(r"^sp, sp, #(0x[0-9a-f]+|\d+)$")
AARCH64_SP_PREINDEX = re.compile(r"\[sp, #-(0x[0-9a-f]+|\d+)\]!")
X86_STACK_POINTER = re.compile(r"%(?:rsp|esp|spl|sp)\b")
X86_COMPARISON = re.compile(r"(?:cmp|test)[bwlq]")
X86_STACK_POINTER_NAMES = {"%rsp", "%esp", "%sp", "%spl"}
# `disp(%rsp)` with an optional index; group 1 is the displacement, group 2 the index part.
X86_RSP_MEMORY = re.compile(r"(-?0x[0-9a-f]+|-?\d+)?\(%rsp(,[^)]*)?\)")
X86_IMMEDIATE = re.compile(r"^\$(-?0x[0-9a-f]+|-?\d+)$")
TERMINATORS = {
  "x86_64": {"jmp", "jmpq", "ret", "retq", "ud2", "hlt"},
  "aarch64": {"b", "br", "braa", "brab", "braaz", "brabz", "ret", "retaa", "retab", "brk", "udf", "hlt"},
  "powerpc64le": {"b", "blr", "bctr", "trap"},
  "s390x": {"br", "j", "jg"},
  "riscv64gc": {"j", "jr", "ret", "unimp"},
  "thumbv6m": {"b", "bx", "udf"},
}
ALIGNMENT_PADDING = re.compile(r"^(?:nop[a-z]*|int3)$")
# objdump prints constant tables in a code section as data directives.
DATA_DIRECTIVE = re.compile(r"(?:^|\s)\.(?:byte|short|hword|word|long|quad|xword)\b")
# Store widths, in bytes, of the moves that the save-slot check understands.
X86_STORE_WIDTHS = {"movq": 8, "movl": 4, "movw": 2, "movb": 1, "movdqa": 16, "movdqu": 16, "movaps": 16, "movups": 16}
X86_VECTOR_MOVES = re.compile(r"^vmov(?:dq[au](?:8|16|32|64)?|ap[sd]|up[sd])$")
X86_VECTOR_WIDTHS = {"zmm": 64, "ymm": 32, "xmm": 16}


@dataclass(frozen=True)
class AssemblyRegion:
  """Frameless assembly symbols that share one stack frame, and that frame's bound."""

  frame: int
  members: frozenset[int]
  note: str


def instruction_rows(function: Function) -> list[tuple[int, str, str]]:
  return [(address, mnemonic, operands) for address, (mnemonic, operands) in zip(sorted(function.instruction_addresses), function.instructions, strict=True)]


def frameless_assembly(program: Program, function: Function) -> bool:
  """A defined function without a compiler frame record: hand-written assembly."""
  return function.frame is None and external_name(program, function) is None and bool(function.instructions)


def falls_through(program: Program, function: Function) -> bool:
  """Whether execution can run off the end of `function` into the next symbol.

  Alignment padding and data after the final terminator are skipped unless a
  branch targets them.
  """
  rows = instruction_rows(function)
  while rows and rows[-1][0] not in program.branch_targets and (ALIGNMENT_PADDING.match(rows[-1][1]) or DATA_DIRECTIVE.search(rows[-1][2])):
    rows.pop()
  if not rows:
    return True
  _, mnemonic, operands = rows[-1]
  returns = (mnemonic == "rep" and operands.strip().startswith("ret")) or (mnemonic == "pop" and operands.endswith("pc}"))
  return not returns and mnemonic not in TERMINATORS[program.target.split("-", 1)[0]]


def split_arguments(text: str) -> list[str]:
  """Split at the commas outside parentheses."""
  parts, depth, current = [], 0, ""
  for character in text:
    if character == "," and depth == 0:
      parts.append(current.strip())
      current = ""
      continue
    depth += {"(": 1, ")": -1}.get(character, 0)
    current += character
  if current.strip():
    parts.append(current.strip())
  return parts


def x86_operands(operands: str) -> list[str]:
  """The AT&T operands, without annotations or comments."""
  return split_arguments(ANNOTATION.sub("", operands).split("#", 1)[0])


def x86_immediate(operand: str) -> int | None:
  match = X86_IMMEDIATE.match(operand)
  return int(match.group(1), 0) if match else None


# Loads that read their memory source and write only their register destination.
X86_REGISTER_LOADS = mnemonics("""
movq movl movw movb movzbl movzbw movzbq movzwl movzwq movsbl movsbw movsbq movswl movswq movslq vmovq
""")


def x86_register_load(mnemonic: str, parts: list[str]) -> bool:
  """Whether the instruction loads its memory source into a register other than `rsp`."""
  return (
    mnemonic in X86_REGISTER_LOADS
    and len(parts) == 2
    and X86_RSP_MEMORY.fullmatch(parts[0]) is not None
    and re.fullmatch(r"%[a-z0-9]+", parts[1]) is not None
    and parts[1] not in X86_STACK_POINTER_NAMES
  )


def x86_stack_effect(mnemonic: str, operands: str, red_zone: int) -> tuple[str, int] | None:
  """Classify one x86-64 instruction's effect on `rsp`; None when it cannot be bounded.

  Kinds: `grow` (a decrement of N bytes, or a clear of a released slot N bytes below
  `rsp` where the ABI has no red zone), `align` (`and $-N, %rsp`), `restore`
  (`movq N(%rsp), %rsp`), `unwind` (`movq %rbp, %rsp`), `copy` (the stack address
  escapes into another register), and `none`.
  """
  parts = x86_operands(operands)
  text = ", ".join(parts)
  if mnemonic in {"pushq", "pushfq"}:
    return ("grow", 8)
  if mnemonic in {"popq", "popfq"}:
    return None if parts and parts[-1] in X86_STACK_POINTER_NAMES else ("none", 0)
  if mnemonic.startswith(("push", "pop", "enter", "leave")):
    return None  # other widths and frame-pointer forms are not modeled
  if X86_STACK_POINTER.search(text) is None:
    return ("none", 0)
  if mnemonic.startswith(("xchg", "cmpxchg", "xadd")):
    return None  # writes every operand
  for memory in X86_RSP_MEMORY.finditer(text):
    if memory.group(2):
      if x86_register_load(mnemonic, parts):
        continue  # reads the stack and writes only a register
      return None  # any other indexed stack access has no static offset
    if (offset := int(memory.group(1) or "0", 0)) < -red_zone:
      # Below the red zone, a routine can only clear. A value that it reads again can change there.
      return ("grow", -offset) if mnemonic.startswith("mov") and parts == ["$0x0", memory.group()] else None
  destination, source = parts[-1], parts[0]
  if destination in X86_STACK_POINTER_NAMES:
    immediate = x86_immediate(source) if len(parts) == 2 else None
    if mnemonic == "subq" and immediate is not None:
      return ("grow", immediate) if immediate >= 0 else ("none", 0)
    if mnemonic == "addq" and immediate is not None:
      return ("grow", -immediate) if immediate < 0 else ("none", 0)
    if mnemonic == "andq" and immediate is not None and immediate < 0 and (-immediate) & (-immediate - 1) == 0:
      return ("align", -immediate)
    memory = X86_RSP_MEMORY.fullmatch(source) if len(parts) == 2 else None
    if mnemonic == "leaq" and memory is not None:
      displacement = int(memory.group(1) or "0", 0)
      return ("grow", -displacement) if displacement < 0 else ("none", 0)
    if mnemonic == "movq" and memory is not None:
      return ("restore", int(memory.group(1) or "0", 0))
    if mnemonic == "movq" and source == "%rbp":
      return ("unwind", 0)
    return None
  if mnemonic.startswith("lea") or any(part in X86_STACK_POINTER_NAMES for part in parts):
    return ("copy", 0)
  return ("none", 0)


def aarch64_stack_effect(mnemonic: str, operands: str) -> tuple[str, int] | None:
  """Classify one AArch64 instruction's effect on `sp`; None when it cannot be bounded.

  Decrements are an immediate `sub sp, sp, #N`, a pre-indexed `[sp, #-N]!`
  access, or a negative post-index. Any other write to `sp` (other than
  `add sp, sp, #N`, which prints as `mov sp, sp` for zero), and any access
  below `sp`, makes the frame unknown: Linux AArch64 has no red zone.
  """
  text = ANNOTATION.sub("", operands).split("//", 1)[0].strip()
  if mnemonic == "sub" and text.startswith("sp,"):
    match = AARCH64_SP_SUB.match(text)
    return ("grow", int(match.group(1), 0)) if match else None
  if match := AARCH64_SP_PREINDEX.search(text):
    return ("grow", int(match.group(1), 0))
  if "[sp]," in text:
    match = re.search(r"\[sp\], #(-?(?:0x[0-9a-f]+|\d+))$", text)
    if match is None:
      return None
    change = int(match.group(1), 0)
    return ("grow", -change) if change < 0 else ("none", 0)
  if "[sp, #-" in text:
    return None  # access below sp without a recorded stack adjustment
  if text.startswith("sp,") and not (mnemonic == "add" and AARCH64_SP_SUB.fullmatch(text)) and (mnemonic, text) != ("mov", "sp, sp"):
    return None
  return ("none", 0)


def thumb_stack_effect(mnemonic: str, operands: str) -> tuple[str, int] | None:
  """Classify one Thumb instruction's effect on `sp`; None when it cannot be bounded."""
  if mnemonic == "push":
    return ("grow", 4 * len(operands.split(",")))
  if immediate := re.fullmatch(r"sp, #(0x[0-9a-f]+)", operands):
    return ("grow", int(immediate[1], 16)) if mnemonic == "sub" else ("none", 0)
  return None if operands.startswith("sp,") else ("none", 0)


def powerpc_stack_effect(mnemonic: str, operands: str) -> tuple[str, int] | None:
  """Classify one POWER instruction's effect on register 1; None when it cannot be bounded."""
  text = ANNOTATION.sub("", operands).strip()
  if mnemonic == "stdu" and (growth := re.fullmatch(r"1, -(\d+)\(1\)", text)):
    return ("grow", int(growth[1]))
  if text.startswith("1,") and not mnemonic.startswith("b") and (mnemonic, text.rstrip("0123456789")) != ("addi", "1, 1, "):
    return None
  return ("none", 0)


def riscv_stack_effect(mnemonic: str, operands: str) -> tuple[str, int] | None:
  """Classify one RISC-V instruction's effect on `sp`; None when it cannot be bounded."""
  text = ANNOTATION.sub("", operands).strip()
  if mnemonic == "addi" and (change := re.fullmatch(r"sp, sp, (-?)(0x[0-9a-f]+)", text)):
    return ("grow", int(change[2], 16)) if change[1] else ("none", 0)
  return None if text.startswith("sp,") else ("none", 0)


def s390x_stack_effect(mnemonic: str, operands: str) -> tuple[str, int] | None:
  """Classify one IBM Z instruction's effect on `%r15`; None when it cannot be bounded.

  An epilogue loads `%r15` from the area where the prologue saved it. Another load multiple, and a register pair
  from `%r14`, can write `%r15` without naming it.
  """
  text = f"{mnemonic} {ANNOTATION.sub('', operands).strip()}"
  if growth := re.fullmatch(r"ag[fh]i %r15, -(\d+)|lay %r15, -(\d+)\(%r15\)", text):
    return ("grow", int(growth[1] or growth[2]))
  if loaded := re.match(r"lm\w* %r(\d+), %r(\d+),", text):
    return ("none", 0) if int(loaded[1]) <= int(loaded[2]) else None
  return None if re.match(r"\w+ %r15,|(?:[dm]|lpq|s[lr]d)\w* %r14,", text) else ("none", 0)


def x86_store_width(mnemonic: str, parts: list[str]) -> int | None:
  if mnemonic in X86_STORE_WIDTHS:
    return X86_STORE_WIDTHS[mnemonic]
  if X86_VECTOR_MOVES.match(mnemonic) and parts:
    register = re.match(r"%([xyz]mm)\d+", parts[0])
    return X86_VECTOR_WIDTHS[register.group(1)] if register else None
  return None


def x86_restore_is_verified(program: Program, rows: list[tuple[int, str, str]], restore: int, offset: int, sources: dict[int, set[int]]) -> int | None:
  """Prove that `movq OFFSET(%rsp), %rsp` at row `restore` reloads an earlier `rsp`.

  The accepted idiom is `movq %rsp, %R`, then only immediate `sub`/`and`
  stack decrements, then `movq %R, OFFSET(%rsp)`, where the slot lies inside
  the bytes those subtractions allocate. Nothing may branch into the save
  sequence after its first instruction. Between the slot store and the
  restore: `rsp` does not change, its address does not escape, no call runs,
  no store through `rsp` overlaps the slot, and every branch into that span
  starts inside it. The restored value is then one that `rsp` held on every
  path that reaches the restore. Returns the row of the save, or None. The
  caller also rejects any other escape of the stack address in the region.
  """
  store = next(
    (index for index in range(restore - 1, -1, -1) if rows[index][1] == "movq" and x86_operands(rows[index][2])[1:] == [f"{offset:#x}(%rsp)" if offset else "(%rsp)"]), None
  )
  general = (set(X86_LEGACY_REGISTERS) - {"%rsp"}) | {f"%r{n}" for n in range(8, 16)}
  if store is None or x86_operands(rows[store][2])[0] not in general:
    return None
  saved = x86_operands(rows[store][2])[0]
  save, allocated = store - 1, 0
  while save >= 0 and x86_operands(rows[save][2]) != ["%rsp", saved]:
    effect = x86_stack_effect(rows[save][1], rows[save][2], 0)
    if rows[save][1] not in {"subq", "andq"} or effect is None or effect[0] not in {"grow", "align"}:
      return None
    allocated += effect[1] if effect[0] == "grow" else 0
    save -= 1
  if save < 0 or rows[save][1] != "movq" or not 0 <= offset <= allocated - 8:
    return None  # the slot must be memory that this save sequence allocated
  if any(rows[index][0] in program.branch_targets for index in range(save + 1, store + 1)):
    return None
  low, high = rows[store][0], rows[restore][0]
  for index in range(store + 1, restore):
    _address, mnemonic, operands = rows[index]
    effect = x86_stack_effect(mnemonic, operands, 0)
    if effect is None or effect[0] != "none" or mnemonic.startswith("call"):
      return None
    parts = x86_operands(operands)
    if X86_COMPARISON.fullmatch(mnemonic):
      continue  # reads both operands
    if parts and (memory := X86_RSP_MEMORY.fullmatch(parts[-1])) is not None and len(parts) > 1:
      width = x86_store_width(mnemonic, parts)
      start = int(memory.group(1) or "0", 0)
      if width is None or (start < offset + 8 and offset < start + width):
        return None
  for target in range(low + 1, high + 1):
    if target in sources and any(not low <= source < high for source in sources[target]):
      return None
  return save


def x86_frame_pointer_is_stable(rows: list[tuple[int, str, str]]) -> bool:
  """Whether `%rbp` holds a former `%rsp`: one `movq %rsp, %rbp`, and no other write but the epilogue's `popq`."""
  writes = [
    (mnemonic, x86_operands(operands))
    for _, mnemonic, operands in rows
    if mnemonic not in {"pushq", "popq"} and (register := x86_destination(operands)) is not None and x86_parent_register(register) == "%rbp"
  ]
  return writes == [("movq", ["%rsp", "%rbp"])]


STACK_EFFECTS = {
  "aarch64": aarch64_stack_effect,
  "powerpc64le": powerpc_stack_effect,
  "riscv64gc": riscv_stack_effect,
  "s390x": s390x_stack_effect,
  "thumbv6m": thumb_stack_effect,
}


def assembly_region(program: Program, function: Function) -> AssemblyRegion | None:
  """Bound the frame of code without a compiler record: hand-written assembly, or the precompiled standard library.

  The region is `function` and every frameless symbol it reaches by a direct
  jump or by running off its end. ELF-visible labels split one routine into
  such symbols, and a continuation reached by `jmp` still uses the frame of
  the code that jumped. Calls leave the region. The frame is the sum of every
  stack decrement in the region; on x86-64, `and $-N, %rsp` adds `N - 8`
  because the ABI keeps `rsp` 8-byte aligned. The sum bounds the region only
  when no decrement can repeat: a backward branch that spans a decrement, an
  unresolved jump, an unmodeled stack-pointer write, an access below the
  stack pointer beyond the red zone, or an unverified reload of `rsp` from a
  save slot or from `rbp` makes the frame unknown.
  """
  arch = program.target.split("-", 1)[0]
  if not frameless_assembly(program, function):
    return None
  members = {function.address}
  pending = [function]
  while pending:
    current = pending.pop()
    successors = [(edge.target, False) for edge in current.edges if edge.kind == "tail"]
    if falls_through(program, current):
      index = bisect.bisect_right(program.starts, current.address)
      if index >= len(program.starts):
        return None
      successors.append((program.starts[index], True))
    for address, fallthrough in successors:
      if address is None:
        return None
      if address in members:
        continue
      successor = program.functions[address]
      if not frameless_assembly(program, successor):
        if fallthrough:
          return None  # runs into code whose frame this region cannot own
        continue  # a tail call out of the region; the traversal charges it
      members.add(address)
      pending.append(successor)
  rows = sorted(row for address in members for row in instruction_rows(program.functions[address]))
  resolved = {edge.source for address in members for edge in program.functions[address].edges if edge.kind in {"tail", "import-tail"}}
  sources: dict[int, set[int]] = {}
  frame, decrements, branches, alignments, restores, copies, multiple_of_eight, unwinds = 0, [], [], [], [], [], True, False
  for index, (address, mnemonic, operands) in enumerate(rows):
    kind = classify(program.target, mnemonic, operands)
    if kind == "indirect-jump" and address not in resolved:
      return None
    if kind == "branch":
      destination = target_address(operands)
      if destination is None:
        return None
      branches.append((address, destination))
    effect = x86_stack_effect(mnemonic, operands, ARCHES[program.target].red_zone) if arch == "x86_64" else STACK_EFFECTS[arch](mnemonic, operands)
    if effect is None:
      return None
    if effect[0] == "grow":
      frame += effect[1]
      multiple_of_eight = multiple_of_eight and effect[1] % 8 == 0
      decrements.append(address)
    elif effect[0] == "align":
      alignments.append(effect[1])
      decrements.append(address)
    elif effect[0] == "restore":
      restores.append((index, effect[1]))
    elif effect[0] == "copy":
      copies.append(index)
    elif effect[0] == "unwind":
      unwinds = True
  if unwinds and not x86_frame_pointer_is_stable(rows):
    return None
  if any(destination <= decrement <= source for source, destination in branches for decrement in decrements):
    return None  # a loop can repeat a stack decrement; static sum is not a bound
  if restores:
    # Every direct branch into the region: its own, and jumps from other symbols.
    for source, destination in branches:
      sources.setdefault(destination, set()).add(source)
    for other in program.functions.values():
      for edge in other.edges:
        if edge.kind == "tail" and edge.target is not None:
          sources.setdefault(edge.target, set()).add(edge.source)
  saves = set()
  for index, offset in restores:
    if (save := x86_restore_is_verified(program, rows, index, offset, sources)) is None:
      return None
    saves.add(save)
  if restores and not set(copies) <= saves:
    return None  # another register holds a stack address that could reach the save slot
  frame += sum(alignment - 8 if multiple_of_eight else alignment - 1 for alignment in alignments)
  name = function.demangled
  leaf = not any(edge.kind in {"call", "import"} for address in members for edge in program.functions[address].edges)
  if len(members) == 1 and leaf and not alignments and not restores:
    note = f"{name}: leaf assembly frame {frame} B"
  else:
    details = [f"{len(members)} symbol(s)"]
    if alignments:
      details.append("rsp 8-byte aligned at entry")
    if restores:
      details.append("rsp reloaded from a verified save slot")
    if unwinds:
      details.append("rsp reloaded from rbp")
    note = f"{name}: assembly frame {frame} B ({', '.join(details)})"
  return AssemblyRegion(frame, frozenset(members), note)


class Image:
  """The bytes of the sections with jump tables, by address, from the text of `llvm-objdump --full-contents`.

  `jump_tables` maps each jump table's address to its entry count, from the
  compiler's `.llvm_jump_table_sizes` records (one pair of pointer-size words
  per table). An address recorded more than once keeps its largest count.
  """

  RECORDS = ".llvm_jump_table_sizes"
  SECTIONS = (".text", ".rodata", ".rdata", RECORDS)
  ROW = re.compile(r" ([0-9a-f]+) (.{35})  ")

  def __init__(self, contents: str, target: str) -> None:
    self.order: Literal["little", "big"] = "big" if target.startswith("s390x") else "little"
    sections: dict[str, tuple[int, bytearray]] = {}
    name = ""
    for line in contents.splitlines():
      if line.startswith("Contents of section "):
        name = line.removeprefix("Contents of section ").removesuffix(":")
      elif row := self.ROW.match(line):
        sections.setdefault(name, (int(row[1], 16), bytearray()))[1].extend(bytes.fromhex(row[2]))
    width = 4 if target.startswith("thumb") else 8
    _, records = sections.pop(self.RECORDS, (0, bytearray()))
    words = [int.from_bytes(records[offset : offset + width], self.order) for offset in range(0, len(records), width)]
    self.jump_tables: dict[int, int] = {}
    for address, count in zip(words[::2], words[1::2], strict=True):
      self.jump_tables[address] = max(count, self.jump_tables.get(address, 0))
    self.sections = list(sections.values())

  def int32(self, address: int) -> int | None:
    """The signed 32-bit value stored at `address`, or None outside the sections."""
    for start, data in self.sections:
      if start <= address <= start + len(data) - 4:
        return int.from_bytes(data[address - start : address - start + 4], self.order, signed=True)
    return None


# Symbolic values while following a jump-table sequence; i is the index, 0 <= i <= bound, and an
# unchecked index has bound None.
#   ("const", c)                 c
#   ("index", scale, bound)      scale * i
#   ("address", base, scale, bound) base + scale * i
#   ("entry", base, scale, bound) the signed 32-bit table entry at base + scale * i
#   ("target", origin, entry)    origin + entry
#   ("unknown",)                 a loaded value; every step that reads it fails
JUMP_TABLE_STEPS = 12
RISCV_STORES = {"sd", "sw", "sh", "sb", "fsd", "fsw", "c.sd", "c.sw", "c.sdsp", "c.swsp", "c.fsd", "c.fsdsp"}
RISCV_LOADS = {"ld", "lw", "lwu", "lh", "lhu", "lb", "lbu", "c.ld", "c.lw", "c.ldsp", "c.lwsp"}
# Each of these IBM Z instructions writes only its first operand.
S390X_FIRST_OPERAND_WRITES = mnemonics("""
lg lgf llgf l ly lh lhy lgh llh llgh lb lgb llc llgc risbgz lr lgr lhi lghi ar agr ahi aghi sr sgr mhi mghi
""")


def x86_jump_table_step(state: dict, mnemonic: str, operands: str) -> bool:
  """Apply one x86-64 instruction of a jump-table sequence; False if it is not one."""
  parts = x86_operands(operands)
  if mnemonic in {"movq", "movl", "movw", "movb"} and len(parts) == 2 and parts[1].endswith(")"):
    return True  # a store writes no register
  if mnemonic == "leaq" and len(parts) == 2 and parts[0].endswith("(%rip)"):
    annotated = re.search(r"#\s+0x([0-9a-f]+)", operands)
    if annotated is None:
      return False
    state[parts[1]] = ("const", int(annotated.group(1), 16))
    return True
  memory = re.fullmatch(r"\((%\w+),(%\w+),4\)", parts[0]) if mnemonic == "movslq" and len(parts) == 2 else None
  if memory is not None:
    base, index = state.get(memory.group(1)), state.get(memory.group(2))
    if base is None or base[0] != "const" or index is None or index[0] != "index" or index[1] != 1:
      return False
    state[parts[1]] = ("entry", base[1], 4, index[2])
    return True
  if mnemonic == "addq" and len(parts) == 2 and parts[0].startswith("%"):
    return add_symbolic(state, parts[1], state.get(parts[0]), state.get(parts[1]))
  return False


def s390x_jump_table_step(state: dict, mnemonic: str, operands: str) -> bool:
  """Apply one IBM Z instruction of a jump-table sequence; False if it is not one."""
  parts = [part.strip() for part in ANNOTATION.sub("", operands).split(",")]
  if mnemonic in {"stg", "st", "sty", "stc", "sth", "std", "ste", "stmg", "xc"}:
    return True
  if mnemonic == "sllg" and len(parts) == 3 and re.fullmatch(r"\d+", parts[2]):
    source = state.get(parts[1])
    if source is None or source[0] != "index":
      return False
    state[parts[0]] = ("index", source[1] << int(parts[2]), source[2])
    return True
  if mnemonic == "larl" and len(parts) == 2 and (address := target_address(operands)) is not None:
    state[parts[0]] = ("const", address)
    return True
  if mnemonic == "agf":
    match = re.fullmatch(r"(%r\d+), 0\((%r\d+),(%r\d+)\)", ANNOTATION.sub("", operands).strip())
    if match is None:
      return False
    destination, first, second = match.groups()
    origin = state.get(destination)
    values = [state.get(first), state.get(second)]
    consts = [value for value in values if value is not None and value[0] == "const"]
    indexes = [value for value in values if value is not None and value[0] == "index"]
    if origin is None or origin[0] != "const" or len(consts) != 1 or len(indexes) != 1:
      return False
    state[destination] = ("target", origin[1], ("entry", consts[0][1], indexes[0][1], indexes[0][2]))
    return True
  if mnemonic in S390X_FIRST_OPERAND_WRITES:
    state[parts[0]] = ("unknown",)
    return True
  return False


def riscv_jump_table_step(state: dict, mnemonic: str, operands: str, address: int) -> bool:
  """Apply one RISC-V instruction of a jump-table sequence; False if it is not one."""
  parts = [part.strip() for part in ANNOTATION.sub("", operands).split(",")]
  if mnemonic in RISCV_STORES:
    return True
  if mnemonic == "auipc" and len(parts) == 2:
    value = int(parts[1], 0) & 0xFFFFF
    value -= (value & 0x80000) << 1
    state[parts[0]] = ("const", (address + (value << 12)) & ((1 << 64) - 1))
    return True
  if mnemonic in {"addi", "c.addi"} and len(parts) == 3:
    source = state.get(parts[1])
    if source is None or source[0] != "const":
      return False
    state[parts[0]] = ("const", (source[1] + int(parts[2], 0)) & ((1 << 64) - 1))
    return True
  if mnemonic in {"slli", "c.slli"} and len(parts) == 3:
    source = state.get(parts[1])
    if source is None or source[0] != "index":
      return False
    state[parts[0]] = ("index", source[1] << int(parts[2], 0), source[2])
    return True
  if mnemonic in {"add", "c.add"} and len(parts) == 3:
    return add_symbolic(state, parts[0], state.get(parts[1]), state.get(parts[2]))
  if mnemonic in {"lw", "c.lw"} and len(parts) == 2:
    match = re.fullmatch(r"0x0\((\w+)\)|0\((\w+)\)", parts[1])
    source = state.get(match.group(1) or match.group(2)) if match else None
    if source is not None and source[0] == "address":
      state[parts[0]] = ("entry", source[1], source[2], source[3])
      return True
  if mnemonic in RISCV_LOADS and len(parts) == 2 and "(" in parts[1]:
    state[parts[0]] = ("unknown",)
    return True
  return False


def add_symbolic(state: dict, destination: str, left: tuple | None, right: tuple | None) -> bool:
  """`destination = left + right` for the sums a jump-table sequence forms."""
  if left is None or right is None:
    return False
  pair = {left[0]: left, right[0]: right}
  if set(pair) == {"const", "index"}:
    state[destination] = ("address", pair["const"][1], pair["index"][1], pair["index"][2])
  elif set(pair) == {"const", "entry"}:
    state[destination] = ("target", pair["const"][1], pair["entry"])
  else:
    return False
  return True


def jump_table_bound(target: str, rows: list[tuple[int, str, str]], position: int) -> tuple[str, int] | None:
  """The register and inclusive bound that the unsigned check at `rows[position]` proves on its fall-through."""
  _, mnemonic, operands = rows[position]
  if target.startswith("x86_64") and mnemonic == "ja" and position > 0:
    previous = x86_operands(rows[position - 1][2])
    if rows[position - 1][1] == "cmpq" and len(previous) == 2 and (bound := x86_immediate(previous[0])) is not None:
      return (previous[1], bound) if bound >= 0 else None
  if target.startswith("s390x") and mnemonic == "clgijh":
    parts = [part.strip() for part in ANNOTATION.sub("", operands).split(",")]
    if len(parts) == 3 and re.fullmatch(r"\d+", parts[1]):
      return (parts[0], int(parts[1]))
  if target.startswith("riscv") and mnemonic == "bltu":
    parts = [part.strip() for part in ANNOTATION.sub("", operands).split(",")]
    if len(parts) != 3:
      return None
    # The limit register's last write must be `li`; stores and branches only read their first operand.
    for earlier in range(position - 1, max(position - 4, 0) - 1, -1):
      earlier_mnemonic, earlier_parts = rows[earlier][1], [part.strip() for part in rows[earlier][2].split(",")]
      if earlier_parts[0] != parts[0] or earlier_mnemonic in RISCV_STORES or earlier_mnemonic.startswith(("b", "c.b")):
        continue
      if earlier_mnemonic in {"li", "c.li"} and len(earlier_parts) == 2:
        return (parts[1], int(earlier_parts[1], 0))
      return None
  return None


class UncheckedIndex(dict):
  """Jump-table state without a bound check: a register read before the sequence writes it holds the index."""

  def get(self, register, default=None):
    return super().get(register, ("index", 1, None))


def table_jump(program: Program, rows: list[tuple[int, str, str]], start: int, position: int, state: dict, joins_at_start: bool) -> tuple | None:
  """The symbolic target of the jump at `rows[position]` after the table steps from `rows[start]`.

  None when a branch enters the span, a row is not a step that the target's
  table rules accept, or the jump register does not hold a table entry plus
  its origin.
  With `joins_at_start`, a branch may enter at `rows[start]` itself.
  """
  first = start + 1 if joins_at_start else start
  if any(rows[index][0] in program.branch_targets for index in range(first, position + 1)):
    return None
  for address, mnemonic, operands in rows[start:position]:
    if program.target.startswith("x86_64"):
      stepped = x86_jump_table_step(state, mnemonic, operands)
    elif program.target.startswith("s390x"):
      stepped = s390x_jump_table_step(state, mnemonic, operands)
    else:
      stepped = riscv_jump_table_step(state, mnemonic, operands, address)
    if not stepped:
      return None
  _, mnemonic, operands = rows[position]
  if program.target.startswith("x86_64"):
    register = operands.strip().removeprefix("*")
  elif program.target.startswith("s390x"):
    register = operands.strip()
  else:
    register = ANNOTATION.sub("", operands).split(",")[-1].strip()
  value = state.get(register)
  return value if value is not None and value[0] == "target" else None


def jump_table_targets(program: Program, image: Image, function: Function, source: int) -> tuple[list[int], bool] | None:
  """Every destination of the register jump at `source` through a relative jump table, and whether it is checked.

  A checked jump follows an unsigned bound check of an index register within
  a few instructions; the steps start at the check's fall-through, and no
  branch may enter there. Without a check that proves this, the steps may start
  at any row, every register they read before writing holds the index, and
  the table base must have an entry count in the compiler's record. A branch
  may enter at that start row, because the record, not the path, bounds the
  index. The index must be scaled by exactly the 4-byte entry width, because
  the record counts entries. LLVM omits the check only when the index cannot
  leave the table unless the program already has undefined behavior. Either
  way, every row from the start through the jump must be a table step, a
  store, or an instruction that writes an unknown value to one register (a
  load on RISC-V, `S390X_FIRST_OPERAND_WRITES` on IBM Z), which no later step
  accepts. No branch may enter after the start. Each
  entry for every index is read from the linked image; the destinations are
  returned only when every entry is readable.
  """
  rows = instruction_rows(function)
  position = next((index for index, row in enumerate(rows) if row[0] == source), None)
  if position is None:
    return None
  window = range(position - 1, max(position - JUMP_TABLE_STEPS, 0) - 1, -1)
  checks = ((row, bound) for row in window if (bound := jump_table_bound(program.target, rows, row)) is not None)
  check = value = None
  if match := next(checks, None):
    check, bound = match
    value = table_jump(program, rows, check + 1, position, {bound[0]: ("index", 1, bound[1])}, joins_at_start=False)
  if value is None:
    check = None
    for start in window:
      value = table_jump(program, rows, start, position, UncheckedIndex(), joins_at_start=True)
      if value is not None and value[2][2] == 4:
        break
    else:
      value = None
  if value is None:
    return None
  _, origin, (_, table, scale, limit) = value
  if limit is None:
    if not (count := image.jump_tables.get(table)):
      return None
    limit = count - 1
  targets = []
  for index in range(limit + 1):
    entry = image.int32(table + scale * index)
    if entry is None:
      return None
    targets.append((origin + entry) & ((1 << 64) - 1))
  return targets, check is not None


def recorded_tables(program: Program, image: Image) -> dict[int, set[int]]:
  """The recorded jump tables of each function: every entry leads to an instruction of that function."""
  tables: dict[int, set[int]] = {}
  for table, count in image.jump_tables.items():
    entries = [image.int32(table + 4 * index) for index in range(count)]
    owner = program.containing(table + entries[0]) if entries and entries[0] is not None else None
    if owner is not None and all(entry is not None and table + entry in owner.instruction_addresses for entry in entries):
      tables.setdefault(owner.address, set()).add(table)
  return tables


def adds_table_entry(program: Program, rows: list[tuple[int, str, str]], position: int, tables: set[int]) -> bool:
  """Whether the x86-64 jump at `rows[position]` goes to the sum of a table's address and an entry of that table.

  `tables` are the recorded tables of the function that owns `rows`. The compiler forms this sum only to jump
  through one of them. So the index may come from memory, and a loop may keep the table's address in a register
  that code before the loop loads. No branch may enter inside the sum.
  """
  register = rows[position][2].strip().removeprefix("*")
  window = range(max(position - JUMP_TABLE_STEPS, 1), position)
  written = next((index for index in reversed(window) if x86_parent_register(x86_destination(rows[index][2]) or "") == register), None)
  if not program.target.startswith("x86_64") or written is None or (rows[written - 1][1], rows[written][1]) != ("movslq", "addq"):
    return False
  base = x86_operands(rows[written][2])[0]
  loads = [operands for _, mnemonic, operands in rows if mnemonic == "leaq" and x86_operands(operands)[1:] == [base]]
  return (
    re.fullmatch(rf"\({base},%\w+,4\), {register}", ", ".join(x86_operands(rows[written - 1][2]))) is not None
    and any(int(match.group(1), 16) in tables for operands in loads if (match := re.search(r"#\s+0x([0-9a-f]+)", operands)))
    and not any(rows[index][0] in program.branch_targets for index in range(written, position + 1))
  )


THUMB_TABLE_JUMP = re.compile(
  r"(?:add (r\d), pc\nldr[bh] \1, \[\1, #0x4\]\nlsls \1, \1, #0x1\nadd pc, \1|lsls (r\d), r\d, #0x2\nadr (r\d), #[4-8]\nldr \2, \[\3, \2\]\nmov pc, \2)\n(?:mov r8, r8\n)?\w+ .*\.(?:word|short)\b.*"
)


def follows_inline_table(program: Program, rows: list[tuple[int, str, str]], position: int) -> bool:
  """Whether the Thumb jump at `rows[position]` goes through the table that the compiler places right after it.

  The compiler writes `pc` from a register only for such a jump. The table holds blocks of its function, as distances or
  as addresses. No branch may enter the sequence.
  """
  sequence = rows[max(position - 3, 0) : position + 3]
  return (
    program.target.startswith("thumb")
    and THUMB_TABLE_JUMP.match("\n".join(f"{mnemonic} {ANNOTATION.sub('', operands)}" for _, mnemonic, operands in sequence)) is not None
    and not any(address in program.branch_targets for address, _, _ in sequence[1:4])
  )


def resolve_jump_tables(program: Program, image: Image) -> None:
  """Replace register jumps through jump tables that stay inside their function.

  Such a jump moves only between instructions of a function whose frame and
  calls the review already counts, so it is no longer an unresolved transfer.
  Every other register jump stays indirect.
  """
  recorded = recorded_tables(program, image)
  for function in program.functions.values():
    for position, edge in enumerate(function.edges):
      if edge.kind != "indirect" or function.frame is None:
        continue
      resolved = jump_table_targets(program, image, function, edge.source)
      if resolved is None or not all(target in function.instruction_addresses for target in resolved[0]):
        rows = instruction_rows(function)
        source = next(index for index, row in enumerate(rows) if row[0] == edge.source)
        if adds_table_entry(program, rows, source, recorded.get(function.address, set())):
          tables = recorded[function.address]
          entries = frozenset(table + entry for table in tables for index in range(image.jump_tables[table]) if (entry := image.int32(table + 4 * index)) is not None)
          function.edges[position] = Edge("jump-table", edge.source, name=f"jump at {edge.source:#x} through a recorded table of the function", entries=entries)
        elif follows_inline_table(program, rows, source):
          function.edges[position] = Edge("jump-table", edge.source, name=f"jump at {edge.source:#x} through the table that follows it")
        continue
      targets, checked = resolved
      name = (
        f"jump table at {edge.source:#x}, {len(targets)} entries inside the function"
        if checked
        else f"unchecked jump table at {edge.source:#x}, {len(targets)} entries of the compiler's table record inside the function"
      )
      function.edges[position] = Edge("jump-table", edge.source, name=name, entries=frozenset(targets))


def slot_edges(program: Program, source: int, jump: bool, targets: Iterable[str | int]) -> list[Edge]:
  """The edges of a transfer to each of the `targets` that import slots hold: the name of an import, or an address."""
  edges = []
  for target in sorted(targets, key=str):
    if isinstance(target, str):
      edges.append(Edge("import-tail" if jump else "import", source, name=target))
    elif target in program.functions:
      edges.append(Edge("tail" if jump else "call", source, target=target))
    else:
      edges.append(Edge("external", source, target=target))
  return edges


def follow_paths(program: Program, imports: dict[int, str | int]) -> None:
  """Walk each function from its entry to resolve register calls and to drop the cleanup after a panic.

  On x86-64 and AArch64, the walk tracks full-width loads from an import slot and full-width register copies.
  Two paths that load different slots give both targets. A path that bypasses a load, or a partial-register write,
  makes the target unknown. Calls preserve the callee-saved registers of the ABI and clobber the others. A panic does
  not return, so the block that LLVM places after its call is not its successor.

  Only the unwinder enters the code that the walk does not reach. The unwinder saves registers deeper than each
  scrub, so no scrub covers a panic, and the edges of that code do not count. They stay when a jump of the function
  has an unknown target.
  """
  arch = program.target.split("-", 1)[0]
  step = {"x86_64": x86_import_step, "aarch64": aarch64_import_step}.get(arch)
  slots = {slot: frozenset({value}) for slot, value in imports.items()}
  for function in program.functions.values():
    if not function.edges:
      continue
    rows = instruction_rows(function)
    positions = {address: index for index, (address, _, _) in enumerate(rows)}
    entries = {edge.source: edge.entries for edge in function.edges if edge.kind == "jump-table"}
    panics = {edge.source for edge in function.edges if edge.kind == "call" and edge.target in program.functions and PANIC_EXIT.search(program.functions[edge.target].demangled)}
    held: dict[int, frozenset | None] = {}
    states: dict[int, dict] = {0: {}}
    pending = [0]
    while pending:
      index = pending.pop()
      address, mnemonic, operands = rows[index]
      state = dict(states[index])
      kind = classify(program.target, mnemonic, operands)
      if kind in {"indirect-call", "indirect-jump"}:
        value = state.get(ANNOTATION.sub("", operands).strip().removeprefix("*"))
        held[address] = value if isinstance(value, frozenset) else None
      if step is not None:
        step(program.target, state, kind, mnemonic, operands, slots)
      successors = [positions[entry] for entry in entries.get(address, ())]
      # A far jump of Thumb is a call to an address in the same function.
      if kind in {"branch", "call"} and (destination := target_address(operands)) in positions:
        successors.append(positions[destination])
      if mnemonic not in TERMINATORS[arch] and address not in panics and index + 1 < len(rows):
        successors.append(index + 1)
      for successor in successors:
        previous = states.get(successor)
        merged = state if previous is None else join_registers(previous, state)
        if previous is None or merged != previous:
          states[successor] = dict(merged)
          pending.append(successor)
    edges, unknown_jump = [], function.frame is None
    for edge in function.edges:
      jump = rows[positions[edge.source]][1] in TERMINATORS[arch]
      if edge.kind == "indirect" and (targets := held.get(edge.source)) is not None:
        edges.extend(slot_edges(program, edge.source, jump, targets))
        continue
      unknown_jump |= (edge.kind == "indirect" and jump) or (edge.kind == "jump-table" and not edge.entries)
      edges.append(edge)
    function.edges = [edge for edge in edges if unknown_jump or positions[edge.source] in states]


def parse_dynamic_symbols(text: str) -> dict[int, str | int]:
  """Map each GOT slot with a symbolic dynamic relocation to its import."""
  slots: dict[int, str | int] = {}
  for line in text.splitlines():
    fields = line.split()
    if len(fields) != 3 or re.fullmatch(r"[0-9a-f]+", fields[0]) is None:
      continue
    slot, relocation, value = int(fields[0], 16), fields[1], fields[2]
    if "IRELATIVE" in relocation:
      slots[slot] = f"IFUNC resolver {value} (selected implementation unresolved)"
    elif value.startswith("*ABS*+") and relocation.endswith("_RELATIVE"):
      slots[slot] = int(value.removeprefix("*ABS*+"), 0)
    elif not value.startswith("*ABS*"):
      slots[slot] = value.split("@", 1)[0]
  return slots


def parse_import_slots(symbols: str) -> dict[int, str]:
  """Map each import slot of a PE program to its import. The linker names a slot `__imp_NAME`."""
  return {int(address, 16): name for address, name in re.findall(r"^([0-9a-f]+) \S __imp_(\S+)$", symbols, re.MULTILINE)}


def parse_indirect_symbols(text: str) -> dict[int, str]:
  """Map each stub and each pointer slot of a Mach-O program to its import."""
  return {int(address, 16): name for address, name in re.findall(r"^0x([0-9a-f]+) +\d+ _(\S+)$", text, re.MULTILINE)}


def parse_disassembly(
  target: str, text: str, symbols: dict[int, tuple[str, str]], sizes: dict[str, int], imports: dict[int, str | int] | None = None, image: Image | None = None
) -> Program:
  functions: dict[int, Function] = {}
  for address, (mangled, demangled) in symbols.items():
    functions[address] = Function(address, mangled, demangled, sizes.get(mangled))

  current: Function | None = None
  rows: list[tuple[Function, int, str, str]] = []
  for line in text.splitlines():
    if header := HEADER.match(line):
      address = int(header.group(1), 16)
      name = header.group(2)
      if name.startswith(".L"):
        continue  # assembler-local label inside the current function
      current = functions.get(address)
      if current is None:
        # Linker-synthesized entries (PLT stubs, section labels) have no
        # symbol-table function. Keep them as frameless targets.
        current = Function(address, name, name, None)
        functions[address] = current
      continue
    if current is None or (instruction := INSTRUCTION.match(line)) is None:
      continue
    operands = instruction.group(3) or ""
    if target.startswith("thumb"):
      operands = operands.split("@", 1)[0].strip()  # a comment with the immediate or the loaded address
    rows.append((current, int(instruction.group(1), 16), instruction.group(2), operands))

  # Some linkers emit one label for all import stubs. Treating them as one
  # callee connects every import to every caller and loses calloc/free's
  # actual call sites.
  entries: dict[int, Function] = {}
  if "apple" in target:
    entries = {address: Function(address, f"{name}@plt", f"{name}@plt") for _, address, _, _ in rows if (name := (imports or {}).get(address))}
  if target.startswith("s390x"):
    # Split only the exact larl/lg/br sequence whose GOT slot has a symbolic
    # relocation.
    for index in range(len(rows) - 2):
      owner, address, mnemonic, operands = rows[index]
      if owner.name != ".plt" or mnemonic != "larl" or not operands.startswith("%r1,"):
        continue
      slot = target_address(operands)
      value = imports.get(slot) if imports else None
      following = [(row[2], row[3].strip()) for row in rows[index + 1 : index + 3]]
      if isinstance(value, str) and following == [("lg", "%r1, 0(%r1)"), ("br", "%r1")]:
        entries[address] = Function(address, f"{value}@plt", f"{value}@plt")
  # A Mach-O program has no symbol for a routine that is local to an assembly function. The calls of the function show
  # where it starts.
  owners = {address: owner for owner, address, _, _ in rows}
  for owner, _, mnemonic, operands in rows:
    if owner.frame is None and classify(target, mnemonic, operands) == "call" and (destination := target_address(operands)) != owner.address and owners.get(destination) is owner:
      name = f"{owner.demangled} at +{destination - owner.address:#x}"
      entries.setdefault(destination, Function(destination, name, name))
  functions.update(entries)
  section = entry = None
  for index, (owner, address, mnemonic, operands) in enumerate(rows):
    if address in entries:
      section, entry = owner, entries[address]
    elif owner is not section:
      entry = None
    if entry is not None:
      rows[index] = (entry, address, mnemonic, operands)

  program = Program(target, functions, sorted(functions), names={demangled for _, demangled in symbols.values()})
  branch_targets = set()
  for function, address, mnemonic, operands in rows:
    function.instruction_addresses.add(address)
    if classify(target, mnemonic, operands) == "branch" and (destination := target_address(operands)) is not None:
      branch_targets.add(destination)
  program.branch_targets = branch_targets
  upper: dict[str, int] = {}
  previous: Function | None = None
  for function, address, mnemonic, operands in rows:
    if function is not previous:
      upper = {}
      previous = function
    function.instructions.append((mnemonic, operands))
    if address in branch_targets:
      upper.clear()
    is_riscv = target.startswith("riscv")
    if is_riscv and mnemonic == "auipc":
      register, immediate = (part.strip() for part in operands.split(","))
      value = int(immediate, 0) & 0xFFFFF
      value -= (value & 0x80000) << 1  # the 20-bit immediate is signed
      upper[register] = (address + (value << 12)) & ((1 << 64) - 1)
      continue
    if is_riscv and mnemonic not in {"jalr", "jr", "c.jalr", "c.jr"}:
      # Any other write to a register ends what `auipc` proved about it.
      # Treating stores and branches as writes only makes a later `jalr`
      # indirect, which is the conservative direction.
      upper.pop(operands.split(",", 1)[0].strip(), None)
    if is_riscv and mnemonic in {"jalr", "jr", "c.jalr", "c.jr"}:
      if mnemonic in {"jr", "c.jr"}:
        operands = f"zero, {operands}"
      kind, destination = riscv_jalr(operands, upper)
      if kind == "return":
        continue
      if kind in {"call", "indirect-call"}:
        upper.pop("ra", None)  # the link register now holds the return address
    elif is_riscv and mnemonic == "ret":
      continue
    else:
      kind = classify(target, mnemonic, operands)
      destination = target_address(operands) if kind in {"call", "branch"} else None
    if kind is None or (target.startswith("s390x") and destination == address + 2):
      continue  # the compiler's trap on IBM Z is a jump into itself
    if is_riscv:
      upper.clear()  # branch joins and calls end the straight-line auipc proof
    if kind in {"indirect-call", "indirect-jump"}:
      # A call through a GOT slot names its import in the dynamic relocations.
      slot = GOT_SLOT.search(operands)
      if slot is not None and imports and int(slot.group(1), 16) in imports:
        function.edges.extend(slot_edges(program, address, kind == "indirect-jump", [imports[int(slot.group(1), 16)]]))
      else:
        function.edges.append(Edge("indirect", address, name=f"{mnemonic} {operands}".strip()))
      continue
    if destination is None:
      function.edges.append(Edge("indirect", address, name=f"{mnemonic} {operands}".strip()))
      continue
    callee = program.containing(destination)
    annotation = ANNOTATION.search(operands)
    if target.startswith("thumb"):
      # `b` reaches 2 KiB, so the compiler jumps further inside a function with `bl`.
      if callee is function and function.frame is not None and destination != function.address:
        continue
      # The linker fills a gap between functions with 0xd4d4, which reads as this jump.
      if callee is not function and (mnemonic, destination) == ("bmi", address - 0x54):
        continue
    if callee is None:
      function.edges.append(Edge("external", address, destination, annotation.group(1) if annotation else None))
      continue
    if kind == "branch" and callee is function:
      continue
    function.edges.append(Edge("call" if kind == "call" else "tail", address, callee.address))
  for function in functions.values():
    if function.frame is not None:
      function.frame += realignment_gap(target, function.instructions)
  if image is not None:
    resolve_jump_tables(program, image)
  follow_paths(program, imports or {})
  return program


def external_name(program: Program, function: Function) -> str | None:
  """Return the imported symbol behind a linker-synthesized PLT stub."""
  name = function.name
  for prefix in ("__plt_",):
    if name.startswith(prefix):
      return name.removeprefix(prefix)
  if name.endswith("@plt"):
    return name.removesuffix("@plt")
  return None


@dataclass
class Declared:
  """The deepest entry of one declared edge, below the visited function's entry."""

  kind: str  # libc, or the entropy source of a caller
  entry: int
  sites: set[tuple[str, str, str]]  # (caller, call instruction address, callee)


class Unbounded(TypedDict):
  reason: str
  path: list[str]
  address: str


@dataclass
class Depth:
  bytes: int
  path: list[str]
  unbounded: list[Unbounded]
  detection: list[list[str]]
  panic_exits: set[str]
  assumptions: set[str]
  declared: dict[str, Declared] = field(default_factory=dict)


def declare(depth: Depth, name: str, kind: str, entry: int, sites: set[tuple[str, str, str]]) -> None:
  if (known := depth.declared.get(name)) is None:
    depth.declared[name] = Declared(kind, entry, set(sites))
  else:
    known.entry = max(known.entry, entry)
    known.sites |= sites


def declared_callee(program: Program, callee: Function) -> tuple[str, str] | None:
  """Return the (name, kind) of a declared edge whose entry is this function."""
  if (imported := external_name(program, callee)) in DECLARED_LIBC:
    return imported, "libc"
  return (ENTROPY_SOURCE, "entropy") if callee.demangled == REPLAY_SOURCE else None


def depth_of(
  program: Program, root: Function, *, assume_memory_leaves: bool = True, declared_edges: bool = False, covered: Mapping[int, int] | None = None
) -> Depth:
  """Return the deepest stack use below `root`'s entry and every unresolved path.

  Traversal does not enter the `covered` functions. Each scrubs what it leaves below itself, or its caller calls the
  scrub of that many words. A `scrubbed` worker can omit that call, and then its depth counts the function.

  With `declared_edges`, traversal stops at each declared libc import, and at
  the entropy source of the provider's caller. Such an edge charges only its
  caller's frame and call slot, and its entry depth is recorded for a separately
  measured allowance. Everything else is accounted for exactly as without it.
  """
  if declared_edges and assume_memory_leaves:
    raise ValueError("declared edges replace the external-leaf assumption")
  arch = ARCHES[program.target]
  covered = covered or {}
  scrubs = frozenset(covered.values())
  memo: dict[int, Depth] = {}
  active: list[int] = []

  def visit(function: Function) -> Depth:
    if function.address in memo:
      return memo[function.address]
    if function.address in active:
      cycle = [program.functions[address].demangled for address in active[active.index(function.address) :]]
      return Depth(0, [function.demangled], [{"reason": "recursion", "path": cycle, "address": hex(function.address)}], [], set(), set())
    active.append(function.address)
    name = function.demangled
    imported = external_name(program, function)
    if assume_memory_leaves and imported in EXTERNAL_LEAVES:
      result = Depth(arch.red_zone, [name], [], [], set(), {f"{imported}: external leaf, frame 0 + red zone"})
    elif imported is not None:
      result = Depth(0, [name], [{"reason": "external", "path": [name, imported], "address": hex(function.address)}], [], set(), set())
    else:
      frame = function.frame
      assumptions: set[str] = set()
      region = assembly_region(program, function) if frame is None else None
      edges = function.edges
      # Tail edges of compiled code follow the epilogue, so they enter at this
      # function's entry depth. An assembly jump may keep its frame allocated.
      tail_base = 0
      if region is not None:
        frame = region.frame
        assumptions.add(region.note)
        tail_base = frame
        edges = [edge for address in sorted(region.members) for edge in program.functions[address].edges if not (edge.kind == "tail" and edge.target in region.members)]
      missing: list[Unbounded] = [] if frame is not None else [{"reason": "no frame record", "path": [name], "address": hex(function.address)}]
      # Keep walking when this frame is unknown. Otherwise its allocator
      # callbacks, indirect calls, and cleanup edges disappear from the report.
      # The numeric sum is NOT a bound whenever any path remains unresolved.
      known_frame = frame if frame is not None else 0
      result = Depth(known_frame, [name], missing, [], set(), assumptions)
      calls = [edge for edge in edges if edge.kind in {"call", "import"}]
      if not calls or region is not None:
        # Assembly may use the red zone between its calls.
        result.bytes = known_frame + arch.red_zone
      overwritten = frozenset({0, *scrub_sizes(program, function)}) if SCRUBBED_WORKER.match(name) else scrubs
      for edge in edges:
        stop = None  # (callee, declared edge name, kind)
        callee = program.functions[edge.target] if edge.kind in {"call", "tail"} and edge.target is not None else None
        if declared_edges and edge.kind in {"import", "import-tail"} and edge.name in DECLARED_LIBC:
          stop = (str(edge.name), str(edge.name), "libc")
        elif declared_edges and callee is not None and (declared := declared_callee(program, callee)) is not None:
          stop = (callee.demangled, *declared)
        elif declared_edges and edge.kind == "indirect" and "rscrypto_rustls::" in name:
          stop = (ENTROPY_SOURCE, ENTROPY_SOURCE, "entropy")
        if stop is not None:
          # Charge only the caller's frame and call slot. The callee's own use,
          # its red zone and callbacks included, belongs to the edge's allowance.
          callee_name, label, kind = stop
          base = known_frame + arch.call_slot if edge.kind in {"call", "import", "indirect"} else tail_base
          declare(result, label, kind, base, {(name, hex(edge.source), callee_name)})
          if base > result.bytes:
            result.bytes, result.path = base, [name, callee_name]
          continue
        if edge.kind in {"import", "import-tail"}:
          if assume_memory_leaves and edge.name in EXTERNAL_LEAVES:
            result.assumptions.add(f"{edge.name}: external leaf, frame 0 + red zone")
            base = known_frame + arch.call_slot if edge.kind == "import" else tail_base
            result.bytes = max(result.bytes, base + arch.red_zone)
          else:
            result.unbounded.append({"reason": "external", "path": [name, str(edge.name)], "address": hex(edge.source)})
          if DETECTION.search(str(edge.name)):
            result.detection.append([name, str(edge.name)])
          continue
        if edge.kind == "jump-table":
          result.assumptions.add(f"{name}: {edge.name}")
          continue
        if callee is None:
          label = edge.name or (f"{edge.target:#x}" if edge.target is not None else "?")
          result.unbounded.append({"reason": edge.kind, "path": [name, label], "address": hex(edge.source)})
          continue
        if PANIC_EXIT.search(callee.demangled):
          result.panic_exits.add(callee.demangled)
          continue
        # No scrub can follow a jump.
        if covered.get(callee.address) in (overwritten if edge.kind == "call" else {0}):
          continue
        if external_name(program, callee) == "__chkstk":
          result.assumptions.add("__chkstk: uses only the frame that its caller allocates after the call")
          continue
        child = visit(callee)
        base = known_frame + arch.call_slot if edge.kind == "call" else tail_base
        result.unbounded.extend({**item, "path": [name, *item["path"]]} for item in child.unbounded)
        result.detection.extend([name, *path] for path in child.detection)
        result.panic_exits |= child.panic_exits
        result.assumptions |= child.assumptions
        for label, entry in child.declared.items():
          declare(result, label, entry.kind, base + entry.entry, entry.sites)
        if DETECTION.search(callee.demangled):
          result.detection.append([name, callee.demangled])
        if base + child.bytes > result.bytes:
          result.bytes = base + child.bytes
          result.path = [name, *child.path]
    # Keep one shortest witness to each unresolved edge. The retained graph
    # contains every edge, so this does not discard alternate callers. Without
    # deduplication a shared subgraph expands into thousands of
    # repeated paths and obscures the actual blockers.
    witnesses = {}
    for item in result.unbounded:
      identity = (item["reason"], item.get("address"), item["path"][-1])
      if identity not in witnesses or len(item["path"]) < len(witnesses[identity]["path"]):
        witnesses[identity] = item
    result.unbounded = list(witnesses.values())
    result.detection = list({tuple(path): path for path in result.detection}.values())
    active.pop()
    memo[function.address] = result
    return result

  return visit(root)


def scrub_sizes(program: Program, function: Function) -> list[int]:
  """The words of each scrub that `function` calls."""
  callees = [program.functions[edge.target].demangled for edge in function.edges if edge.kind == "call" and edge.target in program.functions]
  return [int(match.group(2)) for callee in callees if (match := SCRUB.match(callee))]


def cfg_holds(condition: str, facts: set[str]) -> bool:
  """Evaluate the condition of a `cfg_select!` arm."""
  name, group, arguments = condition.partition("(")
  if not group:
    return condition == "_" or condition in facts
  values = [cfg_holds(argument, facts) for argument in split_arguments(arguments.removesuffix(")"))]
  return not values[0] if name == "not" else {"all": all, "any": any}[name](values)


def scrub_words(boundary: Boundary, target: str) -> int:
  """The words of the scrub on `target`: a number, or the first arm of a `cfg_select!` that holds."""
  constant = re.search(rf"const {boundary.constant}: usize = (?:(\d+)|cfg_select! {{(.*?)\n}});", boundary.source.read_text(), re.DOTALL)
  if constant is None:
    raise ValueError(f"{boundary.constant} is missing from {boundary.source}")
  if constant.group(1):
    return int(constant.group(1))
  cpu = target.split("-", 1)[0]
  facts = {f'target_arch = "{RUST_ARCH.get(cpu, cpu)}"', f'target_pointer_width = "{32 if cpu.startswith("thumb") else 64}"'}
  if "windows" in target:
    facts.add("windows")
  return next(int(words) for condition, words in re.findall(r"(\S.*) => (\d+),", constant.group(2)) if cfg_holds(condition, facts))


STACK_POINTER = {"x86_64": re.compile(r"%[er]?spl?\b"), "aarch64": re.compile(r"\bw?sp\b"), "s390x": re.compile(r"%r15\b")}


def uses_stack(program: Program, function: Function) -> bool:
  """Whether a function owns a frame or names the stack pointer. Assembly has no frame record.

  On Windows, a function loads its fifth and later arguments from the stack.
  """
  pointer = STACK_POINTER[program.target.split("-", 1)[0]]
  return bool(function.frame) or any(
    pointer.search(ANNOTATION.sub("", operands)) and not x86_register_load(mnemonic, x86_operands(operands)) for mnemonic, operands in function.instructions
  )


def closure_workers(program: Program, workers: list[Function], scrubs: list[Function]) -> list[Function]:
  """Return each closure without a scrub that calls one of `workers`.

  The compiler can leave a closure of the scrubbing function out of line. The scrub must then cover its frame too.
  """
  called, scrubbing = ({function.address for function in group} for group in (workers, scrubs))
  return [
    function
    for function in program.named(re.compile(r"::\{closure#\d+\}$"))
    if function.address not in called and (targets := {edge.target for edge in function.edges}) & called and not targets & scrubbing
  ]


def shared_workers(program: Program, workers: list[Function], scrubbing: frozenset[int]) -> list[Function]:
  """Return what the scrubbing functions call on a path to `workers`.

  A path does not cross another function that scrubs, or a `scrubbed` worker, whose own scrub covers it.
  It ends at the public calls of the review crate. A function that only a `scrubbed` worker reaches needs no scrub of
  its own: the depth of that worker counts it.
  """
  operations = {function.address for function in program.functions.values() if SCRUBBED_WORKER.match(function.demangled)}
  callers: dict[int, set[int]] = {}
  for function in program.functions.values():
    for edge in function.edges:
      if edge.kind in {"call", "tail"} and edge.target is not None:
        callers.setdefault(edge.target, set()).add(function.address)
  reaching = {worker.address for worker in workers}
  pending = list(reaching)
  while pending:
    found = callers.get(pending.pop(), set()) - reaching - scrubbing - operations
    reaching |= found
    pending.extend(found)
  exposed: set[int] = set()
  pending = [address for address in program.functions if address not in callers]
  while pending:
    if (address := pending.pop()) not in exposed | operations:
      exposed.add(address)
      pending.extend(edge.target for edge in program.functions[address].edges if edge.kind in {"call", "tail"} and edge.target is not None)
  called = [program.functions[address] for address in sorted(reaching) if callers.get(address, set()) & scrubbing & exposed]
  return [function for function in called if not function.demangled.startswith(ROOT_PREFIX)]


class Report(TypedDict, total=False):
  target: str
  profile: str
  boundaries: list[dict]
  passed: bool
  whole_calls: list[dict]
  whole_call_groups: str
  stack_cap_bytes: int
  declared_libc_edges: list[str]
  allowances: Allowances | None
  allowances_file: dict | None
  scope: str
  budget_configuration: str
  budget_problems: list[str]
  binary: str
  portable: bool
  rustflags: str
  binary_sha256: str
  rustc: str
  source: dict[str, object]
  source_unchanged: bool
  host: str
  generated_at: str
  command: list[str]
  build_flags: list[str] | None
  build_provenance: str


def review_boundary(
  program: Program,
  name: str,
  bound: int,
  scrubs: list[Function],
  workers: list[Function],
  covered: Mapping[int, int],
  problems: list[str],
  *,
  shared: bool = False,
  operation: bool = False,
  wide: Sequence[Function] = (),
) -> dict:
  """Review `workers` against the scrub of `bound` bytes that follows each of them.

  An `operation` runs a whole public call. So it may call the declared edges and detect the CPU.
  A function of a `shared` boundary may also detect it: the depth counts that path.
  A caller can select a `wide` form of the scrub for its CPU. Each form must cover the bytes, and a caller that
  needs AVX-512 has only the wide one.
  """
  arch = ARCHES[program.target]
  if bound and len(scrubs) != 1:
    problems.append(f"expected one linked scrub, found {len(scrubs)}")
  scrub = scrubs[0] if len(scrubs) == 1 else None
  worker_addresses = {worker.address for worker in workers}
  if not workers:
    problems.append("no linked worker")
  # A leaf scrub may keep part of its buffer in the red zone, so compare the
  # buffer with the scrub's full extent rather than its recorded frame.
  forms = {form.address for form in [*scrubs, *wide]}
  for form in [*scrubs, *wide]:
    extent = depth_of(program, form)
    if extent.unbounded or extent.bytes < bound:
      problems.append(f"scrub extent {extent.bytes} B cannot hold its {bound}-byte buffer")
  worker_reports = []
  for worker in workers:
    depth = depth_of(program, worker, assume_memory_leaves=not operation, declared_edges=operation, covered=covered)
    libc = {label: arch.red_zone if label in STACKLESS_LIBC else SAVED_REGISTERS for label in depth.declared}
    total = max([depth.bytes, *(depth.declared[label].entry + allowance for label, allowance in libc.items())]) + arch.call_slot
    caller_functions = [
      function
      for function in program.functions.values()
      if function is not worker and any(edge.kind in {"call", "tail"} and edge.target == worker.address for edge in function.edges)
    ]
    callers = sorted(function.demangled for function in caller_functions)
    unscrubbed = []
    tail_scrubbed = []
    worker_problems = []
    for function in caller_functions:
      # The depth of a worker includes each worker that it calls without a scrub, and the scrub of its own
      # caller overwrites both.
      if (function.address in worker_addresses or SCRUBBED_WORKER.match(function.demangled)) and not operation:
        continue
      if any(edge.kind == "tail" and edge.target == worker.address for edge in function.edges):
        # No scrub can follow this jump.
        unscrubbed.append(function.demangled)
        continue
      if scrub is not None and any(edge.kind == "call" and edge.target in forms for edge in function.edges):
        continue
      # LLVM merges workers with the same code. Then a caller of the second one scrubs the size of that worker.
      sizes = scrub_sizes(program, function)
      if operation and sizes and total <= 8 * min(sizes):
        continue
      if scrub is not None and any(edge.kind == "tail" and edge.target == scrub.address for edge in function.edges):
        # A tail branch runs the scrub after this caller releases its frame, so the scrub's
        # buffer starts at the caller's entry: the caller frame and the worker must both fit.
        if function.frame is None:
          worker_problems.append(f"tail-scrubbed caller without a frame record: {function.demangled}")
        elif function.frame + total > bound:
          worker_problems.append(f"tail-scrubbed caller {function.demangled}: frame {function.frame} + depth {total} exceeds the {bound}-byte scrub")
        else:
          tail_scrubbed.append(function.demangled)
        continue
      unscrubbed.append(function.demangled)
    unscrubbed.sort()
    tail_scrubbed.sort()
    if depth.unbounded:
      worker_problems.append(f"{len(depth.unbounded)} unbounded path(s)")
    if depth.detection and not (operation or shared):
      worker_problems.append(f"{len(depth.detection)} capability-detection path(s)")
    if total > (bound or FRAME_RECORD):
      worker_problems.append(f"depth {total} exceeds the {bound}-byte scrub")
    if not callers:
      worker_problems.append("no direct caller")
    if unscrubbed and bound and not shared:
      worker_problems.append(f"callers without the scrub: {', '.join(unscrubbed)}")
    worker_reports.append(
      {
        "worker": worker.demangled,
        "frame": worker.frame,
        "depth": total,
        "deepest_path": depth.path,
        "callers": callers,
        "tail_scrubbed_callers": tail_scrubbed,
        "unbounded": depth.unbounded,
        "detection": depth.detection if not (operation or shared) else [],
        "panic_exits": sorted(depth.panic_exits),
        "assumptions": sorted([*depth.assumptions, *(f"{label}: {allowance} B below its entry" for label, allowance in libc.items())]),
        "problems": worker_problems,
      }
    )
  passed = not problems and all(not report["problems"] for report in worker_reports)
  return {"boundary": name, "bound": bound, "scrub_frame": scrub.frame if scrub is not None else None, "workers": worker_reports, "problems": problems, "passed": passed}


GENERIC_ARGUMENTS = re.compile(r"(?<=\w)(?:::)?<[^<>]*>")
SELF_TYPE = re.compile(r"(?<![\w:])<([^<>]*)>")
SCRUBBED_WORK = re.compile(r".*?\brscrypto(?:::(hashes::crypto::\w+|\w+(?:::\w+)?)\b.*|_rustls::(.+?)(?: as .+)?)::(\w+)(?:::\{closure#\d+\})+")


def scrubbed_work(worker: str) -> str:
  """The primitive and the function whose work a `scrubbed` worker runs, such as `auth::rsa` and `sign_signature`.

  The provider has its own code for each type, so the type names the work there.
  """
  text, previous = worker.removesuffix(">").split("::worker::<", 1)[1], ""
  while text != previous:
    text, previous = SELF_TYPE.sub(r"\1", GENERIC_ARGUMENTS.sub("", text)), text
  return " ".join(filter(None, SCRUBBED_WORK.fullmatch(text.rsplit(", ", 1)[1]).groups()))


def review_scrubbed(program: Program, boundaries: list[Boundary], library: list[str]) -> list[dict]:
  """Review each linked worker of the `scrubbed` helper, and require one for the work of each `library` worker.

  The depth stops at each nested worker with its own scrub: it leaves nothing behind when it returns.
  """
  covered = {function.address: scrub_words(boundary, program.target) for boundary in boundaries if not boundary.shared for function in program.named(boundary.workers)}
  covered |= {function.address: 0 for pattern in (SCRUBBED_WORKER, SCRUB) for function in program.named(pattern)}
  workers: dict[tuple[str, int], list[Function]] = {}
  for function in program.functions.values():
    if match := SCRUBBED_WORKER.match(function.demangled):
      workers.setdefault((match.group(1), int(match.group(2))), []).append(function)
  results = []
  for (module, words), group in sorted(workers.items()):
    scrubs, wide = (program.named(re.compile(rf"^{module}::{scrub}::<{words}>$")) for scrub in ("scrub_dead_stack", "scrub_dead_stack_avx512"))
    name = f"`{module.partition('::')[0]}` workers with {words} words"
    results.append(review_boundary(program, name, 8 * words, scrubs, group, covered, [], operation=True, wide=wide))
  linked = {scrubbed_work(name) for name in program.names if SCRUBBED_WORKER.match(name)}
  if missing := {scrubbed_work(worker) for worker in library} - linked:
    problem = f"no linked worker of {', '.join(sorted(missing))}; call it in tools/frame-review"
    results.append({"boundary": "`scrubbed` functions of the libraries", "bound": 0, "scrub_frame": None, "workers": [], "problems": [problem], "passed": False})
  return results


def review(program: Program, boundaries: list[Boundary] = BOUNDARIES, portable: bool = False, library: Sequence[str] = ()) -> Report:
  results = []
  boundaries = [boundary for boundary in boundaries if (boundary.targets is None or program.target in boundary.targets) and (boundary.portable or not portable)]
  for boundary in boundaries:
    problems: list[str] = []
    words = scrub_words(boundary, program.target)
    scrubs = program.named(re.compile(rf"^{re.escape(boundary.scrub)}::<{words}>$"))
    workers = program.named(boundary.workers)
    others = [other for other in boundaries if other is not boundary]
    covered: dict[int, int] = {}
    if not boundary.shared:
      workers += closure_workers(program, workers, scrubs)
    elif len(scrubs) == 1:
      scrubbing = frozenset(function.address for function in program.functions.values() if any(edge.kind in {"call", "tail"} and edge.target == scrubs[0].address for edge in function.edges))
      workers = shared_workers(program, workers, scrubbing)
      # The kernel of the CPU selects the scrub, so a path to a kernel with another scrub does not count here.
      kernels = {function.address for other in others if other.source == boundary.source for function in program.named(other.workers)}
      covered = dict.fromkeys(scrubbing | kernels, 0)
    if boundary.registers is not None:
      problems.extend(
        f"{function.demangled} has no scrub and uses the stack"
        for function in program.named(boundary.registers)
        if uses_stack(program, function) and not any(other.workers.search(function.demangled) for other in others)
      )
    results.append(review_boundary(program, boundary.name, 8 * words, scrubs, workers, covered, problems, shared=boundary.shared))
  results.extend(review_scrubbed(program, boundaries, list(library)))
  return {"target": program.target, "boundaries": results, "passed": all(item["passed"] for item in results)}


PREPARATION_ROOTS = [f"rscrypto_frame_review::prepare_{parameter}_{form}" for parameter in (44, 65, 87) for form in ("in", "borrowed", "owned_lifecycle", "borrowed_lifecycle")]
# Whole-call root groups: each `tools/frame-review` boundary wraps one public operation.
WHOLE_CALL_GROUPS = {
  "mldsa-preparation": PREPARATION_ROOTS,
  "mldsa-signing": [
    f"rscrypto_frame_review::{name}" for parameter in (44, 65, 87) for name in (f"sign_{parameter}_deterministic", f"sign_{parameter}_prepared", f"verify_{parameter}")
  ],
  "mlkem": [
    f"rscrypto_frame_review::mlkem_{parameter}_{operation}" for parameter in (512, 768, 1024) for operation in ("generate", "encapsulate", "decapsulate", "prepared_decapsulate")
  ],
  "slhdsa": [f"rscrypto_frame_review::slhdsa_sha2_128s_{operation}" for operation in ("generate", "sign", "verify")],
  "xwing": [f"rscrypto_frame_review::xwing_{operation}" for operation in ("generate", "encapsulate", "decapsulate", "prepared_decapsulate")],
  "hpke": [f"rscrypto_frame_review::hpke_{suite}_{operation}" for suite in ("x25519", "xwing") for operation in ("derive_keypair", "seal", "open")],
  "hpke-in": [f"rscrypto_frame_review::hpke_{suite}_{operation}_in" for suite in ("x25519", "xwing") for operation in ("derive_keypair", "sender", "receiver")],
  "aead-records": [f"rscrypto_frame_review::{operation}_{cipher}" for cipher in ("aes128gcm", "aes256gcm", "chacha20poly1305") for operation in ("seal", "open")],
  "composite": [
    f"rscrypto_frame_review::composite_{traditional}_{operation}" for traditional in ("ed25519", "p256") for operation in ("sign", "sign_hedged", "sign_prepared", "verify")
  ],
}


def whole_call_roots(groups: str) -> list[str]:
  """Return the roots of comma-separated `groups`, or of every group for `all`."""
  names = list(WHOLE_CALL_GROUPS) if groups == "all" else groups.split(",")
  unknown = [name for name in names if name not in WHOLE_CALL_GROUPS]
  if unknown or not names:
    raise ValueError(f"unknown whole-call group(s) {unknown}; choose from {', '.join(WHOLE_CALL_GROUPS)} or all")
  return [root for name in dict.fromkeys(names) for root in WHOLE_CALL_GROUPS[name]]


STACK_CAP = 8 * 1024 * 1024


class Allowances(TypedDict):
  libc: str
  edges: dict[str, int]
  evidence: NotRequired[object]


def load_allowances(path: Path) -> dict[str, Allowances]:
  """Read measured declared-edge allowances: target -> {libc, edges: {edge: bytes}}.

  Each allowance is the stack a declared edge may use below the stack pointer
  at its entry, red zone included, on the named deployed libc. The review only
  composes these numbers; it cannot check how they were measured.
  """
  data = json.loads(path.read_text())
  if not isinstance(data, dict):
    raise SystemExit(f"{path}: expected an object keyed by target")
  names = DECLARED_LIBC
  for target, entry in data.items():
    if target not in ARCHES:
      raise SystemExit(f"{path}: unsupported target {target}")
    if not isinstance(entry, dict) or set(entry) - {"libc", "edges", "evidence"} or not {"libc", "edges"} <= set(entry):
      raise SystemExit(f"{path}: {target} needs exactly libc, edges, and optional evidence")
    if not isinstance(entry["libc"], str) or not entry["libc"].strip():
      raise SystemExit(f"{path}: {target} needs the deployed libc identity")
    if not isinstance(entry["edges"], dict):
      raise SystemExit(f"{path}: {target} edges must map declared edge names to bytes")
    for name, value in entry["edges"].items():
      if name not in names:
        raise SystemExit(f"{path}: {target} names {name!r}, which is not a declared edge")
      if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise SystemExit(f"{path}: {target} allowance for {name} must be a non-negative integer")
  return data


def review_preparation(program: Program, roots: list[str] = PREPARATION_ROOTS, allowances: Allowances | None = None) -> Report:
  """Whole-call accounting; no imported routine is silently assumed frameless.

  Each root has two traversals. The whole-call traversal descends everywhere
  and is a bound only when nothing is unresolved. The owned traversal stops at
  declared edges; its bound covers the artifact's own code, and the whole-call
  bound composes it with a measured allowance for every declared edge reached.
  """
  arch = ARCHES[program.target]
  edges = allowances["edges"] if allowances is not None else {}
  reports = []
  for name in roots:
    matches = program.named(re.compile(rf"^{re.escape(name)}$"))
    if len(matches) != 1:
      reports.append({"root": name, "whole_call_bound_bytes": None, "owned_bound_bytes": None, "passed": False, "problems": [f"expected one linked root, found {len(matches)}"]})
      continue
    root = matches[0]
    depth = depth_of(program, root, assume_memory_leaves=False)
    owned = depth_of(program, root, assume_memory_leaves=False, declared_edges=True)
    recorded = depth.bytes + arch.call_slot
    owned_recorded = owned.bytes + arch.call_slot
    owned_bound = None if owned.unbounded else owned_recorded
    declared = []
    missing = []
    composed = owned_recorded
    for label, entry in sorted(owned.declared.items()):
      depth_at_entry = entry.entry + arch.call_slot
      if label in edges:
        composed = max(composed, depth_at_entry + edges[label])
      else:
        missing.append(label)
      declared.append(
        {
          "name": label,
          "kind": entry.kind,
          # An entry depth is a bound only when every path in the owned graph is.
          "max_entry_depth_bytes": depth_at_entry if owned_bound is not None else None,
          "recorded_entry_depth_bytes": depth_at_entry,
          "allowance_bytes": edges.get(label),
          "call_sites": [{"caller": caller, "address": address, "callee": callee} for caller, address, callee in sorted(entry.sites)],
        }
      )
    if not depth.unbounded:
      bound, basis = recorded, "static: every frame and edge resolved"
    elif owned_bound is not None and not missing:
      bound = composed
      basis = "owned bound composed with measured declared-edge allowances"
    else:
      bound, basis = None, None
    problems = []
    if bound is None:
      if owned_bound is None:
        problems.append("unresolved owned call paths; the owned frame sum is not a bound")
      if missing:
        problems.append(f"declared edges without a measured allowance: {', '.join(missing)}")
    elif bound > STACK_CAP:
      problems.append("exceeds the 8 MiB worker cap")
    reports.append(
      {
        "root": name,
        "address": hex(root.address),
        "frame_bytes": root.frame,
        "whole_call_bound_bytes": bound,
        "whole_call_bound_basis": basis,
        "owned_bound_bytes": owned_bound,
        "owned_recorded_path_bytes": owned_recorded,
        "owned_path": owned.path,
        "owned_unresolved": owned.unbounded,
        "declared_edges": declared,
        "missing_allowances": missing,
        "recorded_frame_path_bytes": recorded,
        "recorded_frame_path": depth.path,
        "unresolved": depth.unbounded,
        "capability_detection": depth.detection,
        "panic_exits_abort": sorted(depth.panic_exits),
        "assumptions": sorted(depth.assumptions),
        "passed": bound is not None and bound <= STACK_CAP,
        "problems": problems,
      }
    )
  return {
    "target": program.target,
    "whole_calls": reports,
    "stack_cap_bytes": STACK_CAP,
    "declared_libc_edges": sorted(DECLARED_LIBC),
    "allowances": allowances,
    "scope": "Linked public-operation wrappers (ML-DSA preparation including owned/borrowed destruction, ML-DSA signing and verification, ML-KEM, X-Wing, AEAD record seal and open, composite ML-DSA signing and verification); not enclosing TLS, worker, signal-handler or arbitrary Allocator callbacks. All syntactically reachable return/error paths are included; abort paths are listed separately. Unknown frames never constitute a bound. Public storage supplied by the caller is outside the borrowed call's frame. Owned bounds cover the artifact's own code and charge each declared libc edge only its caller's frame and call slot; they are not whole-call bounds until every reached declared edge has a measured allowance for the deployed libc.",
    "passed": all(item["passed"] for item in reports),
  }


ROOT_PREFIX = "rscrypto_frame_review::"
CONFIGURATIONS = ("native", "portable")


def stack_budget(depth: int) -> int:
  """Add 12.5% to the stack depth, round up to a whole KiB and allow at least 1 KiB."""
  return max(1024, -(-depth * 9 // (8 * 1024)) * 1024)


def load_budgets(path: Path) -> dict[str, dict[str, dict[str, int]]]:
  """Read per-root owned-bound budgets: {"targets": {target: {configuration: {root: bytes}}}}."""
  data = json.loads(path.read_text())
  targets = data.get("targets") if isinstance(data, dict) else None
  if not isinstance(targets, dict):
    raise SystemExit(f"{path}: expected an object with a `targets` object")
  for target, configurations in targets.items():
    if target not in ARCHES or not isinstance(configurations, dict) or not set(configurations) <= set(CONFIGURATIONS):
      raise SystemExit(f"{path}: {target!r} must be a reviewed target with native and/or portable budgets")
    for configuration, roots in configurations.items():
      if not isinstance(roots, dict) or not all(isinstance(name, str) and isinstance(value, int) and not isinstance(value, bool) and value > 0 for name, value in roots.items()):
        raise SystemExit(f"{path}: {target} {configuration} budgets must map root names to positive integers")
  return targets


def apply_budgets(report: Report, budgets: dict, configuration: str, complete: bool, whole_calls: bool = False) -> list[str]:
  """Record each root's budget in `report` and return the budget problems.

  A root fails when its owned bound is unresolved, it has no budget, or the
  bound exceeds the budget. With `complete`, a budget for a root that the
  review no longer has is also a problem. With `whole_calls` (allowances were
  supplied), a root also fails when it has no whole-call bound or the bound
  exceeds the 8 MiB worker cap.
  """
  expected = budgets.get(str(report["target"]), {}).get(configuration, {})
  problems = []
  reviewed = set()
  for call in report["whole_calls"]:
    name = str(call["root"]).removeprefix(ROOT_PREFIX)
    reviewed.add(name)
    budget = expected.get(name)
    owned = call["owned_bound_bytes"]
    call["owned_budget_bytes"] = budget
    call["within_owned_budget"] = budget is not None and owned is not None and owned <= budget
    if owned is None:
      problems.append(f"{name}: owned bound unresolved")
    elif budget is None:
      problems.append(f"{name}: no budget")
    elif owned > budget:
      problems.append(f"{name}: owned bound {owned:,} B exceeds its {budget:,} B budget")
    whole = call.get("whole_call_bound_bytes")
    if whole_calls and owned is not None and whole is None:
      missing = ", ".join(call.get("missing_allowances", [])) or "unresolved"
      problems.append(f"{name}: no whole-call bound; declared edges without an allowance: {missing}")
    elif whole_calls and whole is not None and whole > STACK_CAP:
      problems.append(f"{name}: whole-call bound {whole:,} B exceeds the 8 MiB worker cap")
  if complete:
    problems.extend(f"{name}: budget for a root the review no longer has" for name in sorted(set(expected) - reviewed))
  report["budget_configuration"] = configuration
  report["budget_problems"] = problems
  return problems


def updated_budgets(existing: dict, reports: list[Report], complete: bool) -> dict:
  """Budgets from these reports' owned bounds, merged over `existing`; refuses any unresolved bound."""
  targets = json.loads(json.dumps(existing))
  for report in reports:
    configuration = "portable" if report["portable"] else "native"
    roots = {} if complete else dict(targets.get(str(report["target"]), {}).get(configuration, {}))
    for call in report["whole_calls"]:
      owned = call["owned_bound_bytes"]
      if owned is None:
        raise SystemExit(f"{report['target']} {configuration} {call['root']}: no owned bound to budget")
      roots[str(call["root"]).removeprefix(ROOT_PREFIX)] = stack_budget(int(owned))
    targets.setdefault(str(report["target"]), {})[configuration] = dict(sorted(roots.items()))
  return {target: dict(sorted(targets[target].items())) for target in sorted(targets)}


def load(target: str, binary: Path, evidence: Path | None = None) -> Program:
  mangled = run("llvm-nm", "--defined-only", "-n", str(binary))
  demangled = run("llvm-nm", "--defined-only", "-n", "-C", str(binary))
  prefix = "_" if "apple" in target else ""
  symbols = parse_symbols(mangled, demangled, prefix)
  if has_frame_section(target):
    stack_sizes = run("llvm-readobj", "--stack-sizes", str(binary))
    sizes = parse_stack_sizes(stack_sizes)
  else:
    stack_sizes = frame_remarks(binary).read_text()
    sizes = parse_frame_remarks(stack_sizes, mangled, prefix)
  if not sizes:
    raise SystemExit(f"{binary} has no frame records; build it with the flags of `build`")
  disassembly = run("llvm-objdump", "-d", "--no-show-raw-insn", str(binary))
  relocations, imports = "", {}
  if "windows" in target:
    imports = parse_import_slots(mangled)
    # A direct call goes through a stub with the name of the import.
    stubs = set(imports.values())
    symbols = {address: (f"{raw}@plt", f"{raw}@plt") if raw in stubs else (raw, readable) for address, (raw, readable) in symbols.items()}
  elif "apple" in target:
    relocations = run("llvm-objdump", "--macho", "--indirect-symbols", str(binary))
    imports = parse_indirect_symbols(relocations)
  elif "linux" in target:
    relocations = run("llvm-objdump", "-R", str(binary))
    imports = parse_dynamic_symbols(relocations)
  image = Image(run("llvm-objdump", "--full-contents", *(f"--section={name}" for name in Image.SECTIONS), str(binary)), target)
  program = parse_disassembly(target, disassembly, symbols, sizes, imports, image)
  program.names = {UNIT_SUFFIX.sub("", row.split(maxsplit=2)[-1].removeprefix(prefix)) for row in demangled.splitlines()}
  if evidence is not None:
    for name, content in {
      "symbols.txt": mangled,
      "symbols-demangled.txt": demangled,
      "stack-sizes.txt": stack_sizes,
      "disassembly.txt": disassembly,
      "dynamic-relocations.txt": relocations,
    }.items():
      (evidence / name).write_text(content)
    graph = [
      {
        "address": hex(function.address),
        "name": function.demangled,
        "frame_bytes": function.frame,
        "edges": [{"kind": edge.kind, "source": hex(edge.source), "target": hex(edge.target) if edge.target is not None else None, "name": edge.name} for edge in function.edges],
      }
      for function in program.functions.values()
    ]
    (evidence / "call-graph.json").write_text(json.dumps(graph, indent=2) + "\n")
  return program


def cross_linker(target: str) -> str:
  """The pinned Zig when this host has it, otherwise the target's GNU cross compiler."""
  if subprocess.run([str(ROOT / "scripts" / "tooling" / "zig.sh")], check=False, capture_output=True).returncode == 0:
    return str(ROOT / "scripts" / "ct" / "zig-cc.sh")
  import cross_build

  compiler = f"{cross_build.LINUX_TARGETS[target][1]}-gcc"
  if shutil.which(compiler) is None:
    raise SystemExit(f"{target} needs the pinned Zig or {compiler} to link")
  return compiler


# Each flag leaves the code unchanged and adds a section that no program loads: the compiler's frame records (ELF
# only) and its jump-table records (address and entry count).
RECORD_FLAGS = ("-Z", "emit-stack-sizes", "-C", "llvm-args=-emit-jump-table-sizes-section")
# The compiler writes the frame of each function to a file. It is for the formats without a section of frame records.
FRAME_REMARKS = ("-C", "remark=prolog-epilog")


def build(target: str, portable: bool, rustflags: list[str], profile: str = PROFILES[0]) -> Path:
  if target not in ARCHES:
    raise SystemExit(f"unsupported target {target}; choose from {', '.join(ARCHES)}")
  # Builds run at the same time: each configuration has its own directory, and each profile its own one in there.
  target_dir = ROOT / "target" / "frame-review" / f"{target}-{'portable' if portable else 'native'}"
  environment = dict(os.environ)
  key = target.upper().replace("-", "_")
  # The default is the shipping configuration: no target flags beyond the
  # frame and jump-table records the review reads.
  flags = [*RECORD_FLAGS, *rustflags]
  rustc = subprocess.check_output(["rustc", "--version", "--verbose"], text=True, cwd=ROOT)
  # Windows and macOS programs have no frame records. The same numbers are in the compiler's remarks. Cargo keeps a
  # current build, so the directory of the remarks names the compiler and the flags that wrote them.
  remarks = target_dir / target / f"remarks-{hashlib.sha256(repr((rustc, flags, profile)).encode()).hexdigest()[:16]}"
  if not has_frame_section(target):
    flags += [*FRAME_REMARKS, "-Z", f"remark-dir={remarks}"]
  environment["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags)
  environment.pop("RUSTFLAGS", None)
  if f"host: {target}\n" not in rustc and target != "thumbv6m-none-eabi" and f"CARGO_TARGET_{key}_LINKER" not in environment:
    environment[f"CARGO_TARGET_{key}_LINKER"] = str(ROOT / "scripts" / "stack" / "msvc-link.sh") if "msvc" in target else cross_linker(target)
    environment["ZIG_CC_TARGET"] = target
    environment["MSVC_LINK_MACHINE"] = "arm64" if target.startswith("aarch64") else "i386:x86-64"
  command = ["cargo", "build", "--locked", "--profile", profile, "--manifest-path", str(CRATE / "Cargo.toml"), "--target", target, "--target-dir", str(target_dir)]
  command += ["--message-format", "json-render-diagnostics"]
  if portable:
    command += ["--features", "portable-only"]
  messages = [json.loads(line) for line in subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True, env=environment, cwd=ROOT).stdout.splitlines()]
  libraries = [
    name for message in messages if message.get("target", {}).get("name") in {"rscrypto", "rscrypto_rustls"} for name in message.get("filenames", []) if name.endswith(".rlib")
  ]
  binary = target_dir / target / profile / (BINARY + ".exe" * ("windows" in target))
  if not has_frame_section(target):
    frame_remarks(binary).write_text("".join(records.read_text() for records in sorted(remarks.glob("*.codegen.opt.yaml"))))
  names = {UNIT_SUFFIX.sub("", name) for name in run("llvm-nm", "--defined-only", "--demangle", "--format=just-symbols", *libraries).splitlines()}
  library_workers(binary).write_text("".join(f"{name}\n" for name in sorted(names) if SCRUBBED_WORKER.match(name)))
  return binary


def markdown(report: Report) -> str:
  lines = [f"## {report['target']}, {'portable' if report['portable'] else 'native'}, {report['profile']}: {'pass' if report['passed'] else 'FAIL'}", ""]
  if "whole_calls" in report:
    allowances = report.get("allowances")
    lines.append(f"Declared-edge allowances: {allowances['libc'] if allowances else 'none supplied'}")
    lines.append("")

  def size(value: int | None) -> str:
    return f"{value} B" if value is not None else "UNRESOLVED"

  for call in report.get("whole_calls", []):
    budget = f" (budget {size(call['owned_budget_bytes'])})" if "owned_budget_bytes" in call else ""
    lines.append(f"- `{call['root']}`: whole-call bound {size(call['whole_call_bound_bytes'])}, owned bound {size(call['owned_bound_bytes'])}{budget}")
    if "recorded_frame_path_bytes" in call:
      lines.append(f"  - recorded frame path sum: {call['recorded_frame_path_bytes']} B (not a bound when unresolved)")
    for edge in call.get("declared_edges", []):
      allowance = edge["allowance_bytes"]
      lines.append(
        f"  - declared {edge['kind']} `{edge['name']}`: entry depth {size(edge['max_entry_depth_bytes'])}"
        f" (recorded {edge['recorded_entry_depth_bytes']} B), {len(edge['call_sites'])} call site(s), "
        f"allowance {str(allowance) + ' B' if allowance is not None else 'not measured'}"
      )
    for item in call.get("owned_unresolved", []):
      lines.append(f"  - owned {item['reason']} at {item.get('address', '?')}: {' -> '.join(item['path'])}")
    if call.get("unresolved"):
      lines.append(f"  - whole-call unresolved edges, declared subgraphs included: {len(call['unresolved'])} (see report.json)")
    lines.extend(f"  - problem: {problem}" for problem in call["problems"])
  for boundary in report.get("boundaries", []):
    lines.append(f"### {boundary['boundary']} (scrub {boundary['bound']} B, scrub frame {boundary['scrub_frame']} B)")
    lines.extend(f"- problem: {problem}" for problem in boundary["problems"])
    for worker in boundary["workers"]:
      status = "pass" if not worker["problems"] else "FAIL: " + "; ".join(worker["problems"])
      lines.append(f"- `{worker['worker']}`: frame {worker['frame']} B, depth {worker['depth']} B, {status}")
      lines.append(f"  - deepest: {' -> '.join(worker['deepest_path'])}")
      for path in worker["detection"]:
        lines.append(f"  - detection: {' -> '.join(path)}")
      for item in worker["unbounded"]:
        lines.append(f"  - unbounded ({item['reason']}): {' -> '.join(item['path'])}")
      for assumption in worker["assumptions"]:
        lines.append(f"  - assumption: {assumption}")
      if worker["panic_exits"]:
        lines.append(f"  - panic exits: {len(worker['panic_exits'])}")
    lines.append("")
  return "\n".join(lines)


def source_identity() -> dict[str, object]:
  names = (
    subprocess.check_output(
      [
        "git",
        "ls-files",
        "--cached",
        "--others",
        "--exclude-standard",
        "-z",
        "--",
        "Cargo.toml",
        "Cargo.lock",
        "build.rs",
        "rust-toolchain.toml",
        ".cargo",
        ".config",
        "src",
        "rscrypto-rustls",
        "tools/Cargo.toml",
        "tools/Cargo.lock",
        "tools/frame-review",
        "scripts/stack",
        "scripts/ct/zig-cc.sh",
      ],
      cwd=ROOT,
    )
    .decode()
    .split("\0")
  )
  return {
    "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    "files": {name: sha256(ROOT / name) if (ROOT / name).is_file() else None for name in sorted(set(names) - {""})},
  }


def review_configuration(
  args: argparse.Namespace, roots: list[str] | None, budgets: dict | None, allowances: dict[str, Allowances], source: dict[str, object], work: tuple[str, str, str]
) -> Report:
  """Build and review one target in one configuration and one profile."""
  target, configuration, profile = work
  portable = configuration == "portable"
  binary = args.binary or build(target, portable, args.rustflags.split(), profile)
  evidence = args.evidence / "-".join(work) if args.evidence is not None else None
  if evidence is not None:
    evidence.mkdir()
    for path in (binary, frame_remarks(binary), library_workers(binary)):
      if path.exists():
        shutil.copy2(path, evidence)
    binary = evidence / binary.name
  program = load(target, binary, evidence)
  if roots is not None:
    report = review_preparation(program, roots, allowances=allowances.get(target))
    report["whole_call_groups"] = args.whole_calls
    report["allowances_file"] = {"path": str(args.allowances), "sha256": sha256(args.allowances)} if args.allowances is not None else None
    if evidence is not None and args.allowances is not None:
      shutil.copy2(args.allowances, evidence / "allowances.json")
  else:
    report = review(program, portable=portable, library=library_workers(binary).read_text().splitlines())
  if budgets is not None:
    apply_budgets(report, budgets, configuration, complete=args.whole_calls == "all", whole_calls=args.allowances is not None)
  report["profile"] = profile
  report["binary"] = str(binary)
  report["portable"] = portable
  report["rustflags"] = args.rustflags
  report["binary_sha256"] = sha256(binary)
  report["rustc"] = subprocess.check_output(["rustc", "-Vv"], text=True).strip()
  report["source"] = source
  report["source_unchanged"] = source == source_identity()
  report["host"] = platform.platform()
  report["generated_at"] = datetime.now(UTC).isoformat()
  report["command"] = args.command
  report["build_flags"] = [*RECORD_FLAGS, *(() if has_frame_section(target) else FRAME_REMARKS), *args.rustflags.split()] if args.binary is None else None
  report["build_provenance"] = "built by this invocation" if args.binary is None else "caller-supplied artifact; build/source configuration requires separate evidence"
  if not report["source_unchanged"]:
    report["passed"] = False
  if evidence is not None:
    (evidence / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (evidence / "report.md").write_text(markdown(report))
    (evidence / "SHA256SUMS").write_text("".join(f"{sha256(path)}  {path.name}\n" for path in sorted(evidence.iterdir()) if path.is_file() and path.name != "SHA256SUMS"))
  return report


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--target", action="append", help="target to build and review; repeatable (default: all, but only the Linux targets with --whole-calls)")
  parser.add_argument("--portable", action="store_true", help="build with the portable-only feature")
  parser.add_argument("--rustflags", default="", help="extra rustc flags for the build, space-separated")
  parser.add_argument(
    "--profile", action="append", choices=PROFILES, help=f"Cargo profile of tools/Cargo.toml for the build; repeatable (default: both, but only {PROFILES[0]} with --whole-calls)"
  )
  parser.add_argument("--binary", type=Path, help="review an existing binary, next to the records that its build wrote (requires one --target)")
  parser.add_argument("--json", type=Path, help="write the full report as JSON")
  parser.add_argument("--mldsa-preparation", action="store_true", help="shorthand for --whole-calls mldsa-preparation")
  parser.add_argument(
    "--whole-calls",
    metavar="GROUPS",
    help=f"review whole public calls instead of scrub boundaries; comma-separated groups from {', '.join(WHOLE_CALL_GROUPS)}, or all; unresolved paths fail",
  )
  parser.add_argument("--evidence", type=Path, help="new directory retaining binaries, disassembly, call graphs, source identity and reports")
  parser.add_argument("--allowances", type=Path, help="JSON of measured declared-edge allowances per target and deployed libc (with --whole-calls)")
  parser.add_argument("--all-configurations", action="store_true", help="review both the native and the --portable build of each target")
  parser.add_argument("--budgets", type=Path, help="JSON of per-root owned-bound budgets (with --whole-calls); the budgets alone decide the exit status")
  parser.add_argument("--write-budgets", type=Path, help="write budgets from these owned bounds, 12.5%% above each and rounded up to 1 KiB, merged into the file")
  args = parser.parse_args(argv)
  args.command = sys.argv if argv is None else [sys.argv[0], *argv]
  if args.mldsa_preparation and args.whole_calls is not None:
    parser.error("--mldsa-preparation is shorthand for --whole-calls mldsa-preparation; pass one")
  if args.mldsa_preparation:
    args.whole_calls = "mldsa-preparation"
  try:
    roots = whole_call_roots(args.whole_calls) if args.whole_calls is not None else None
  except ValueError as error:
    parser.error(str(error))

  targets = args.target or (list(ARCHES) if roots is None else LINUX_TARGETS)
  if args.binary is not None and len(targets) != 1:
    parser.error("--binary requires exactly one --target")
  if args.allowances is not None and roots is None:
    parser.error("--allowances applies only to --whole-calls")
  if (args.budgets is not None or args.write_budgets is not None) and roots is None:
    parser.error("--budgets and --write-budgets apply only to --whole-calls")
  if args.all_configurations and (args.portable or args.binary is not None):
    parser.error("--all-configurations builds both configurations; omit --portable and --binary")
  configurations = list(CONFIGURATIONS) if args.all_configurations else ["portable" if args.portable else "native"]
  profiles = args.profile or (PROFILES if roots is None and args.binary is None else PROFILES[:1])
  work = [(target, configuration, profile) for target in targets for configuration in configurations for profile in profiles]
  if args.binary is not None and len(work) != 1:
    parser.error("--binary requires exactly one --profile")
  budgets = load_budgets(args.budgets) if args.budgets is not None else None
  allowances = load_allowances(args.allowances) if args.allowances is not None else {}
  if args.evidence is not None:
    args.evidence.mkdir(parents=True, exist_ok=False)
  source = source_identity()
  reports = []
  review_one = partial(review_configuration, args, roots, budgets, allowances, source)
  with ProcessPoolExecutor(min(JOBS, len(work))) as pool:
    for report in pool.map(review_one, work):
      reports.append(report)
      print(markdown(report), flush=True)
  if args.json is not None:
    args.json.write_text(json.dumps(reports, indent=2) + "\n")
  if args.write_budgets is not None:
    existing = load_budgets(args.write_budgets) if args.write_budgets.exists() else {}
    document = {
      "rule": "Owned stack bound of each `--whole-calls all` root, 12.5% above the reviewed bound and rounded up to "
      "1 KiB. Regenerate with `just stack-budgets` after a reviewed stack change.",
      "targets": updated_budgets(existing, reports, complete=args.whole_calls == "all"),
    }
    args.write_budgets.write_text(json.dumps(document, indent=2) + "\n")
    if budgets is None:
      # Every reviewed root had an owned bound, or writing would have stopped.
      return 0 if all(report["source_unchanged"] for report in reports) else 1
  if budgets is not None:
    failures = [(report["target"], report["budget_configuration"], problem) for report in reports for problem in report["budget_problems"]]
    for target, configuration, problem in failures:
      print(f"budget failure: {target} {configuration}: {problem}")
    if not failures:
      print(f"Every owned bound is within its budget: {len(reports)} configuration(s).")
    return 0 if not failures and all(report["source_unchanged"] for report in reports) else 1
  return 0 if all(report["passed"] for report in reports) else 1


if __name__ == "__main__":
  sys.exit(main())
