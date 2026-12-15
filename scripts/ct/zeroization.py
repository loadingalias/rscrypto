#!/usr/bin/env -S uv run python
"""Check one production SecretBytes<32> drop in final release-LTO LLVM IR.

This is a fixed-owner compiler regression gate, not whole-library cleanup proof.
It consumes the existing linked CT artifact build; it does not compile a second
implementation or make post-drop reads that could keep ordinary stores alive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

SYMBOL = "zeroize_entry_secret_bytes_32"


def inspect_ir(ir: str) -> dict[str, object]:
    match = re.search(r"^define [^\n]*@" + SYMBOL + r"\([^\n]*\n(.*?)^}", ir, re.M | re.S)
    if match is None:
        raise ValueError(f"missing final-LTO definition: {SYMBOL}")
    body = match.group(1)
    # Deliberately accept only the simple straight-line sentinel. A compiler
    # shape change needs review, rather than a guessed loop/control-flow proof.
    if re.search(r"^\s*(?:br|switch|invoke|callbr|indirectbr)\b", body, re.M):
        raise ValueError("cleanup sentinel is not straight-line; review new compiler output")
    owners = re.findall(r"(%[-\w.]+) = alloca \[32 x i8\], align 8\b", body)
    if len(owners) != 1:
        raise ValueError("expected one aligned 32-byte owner allocation")
    owner = re.escape(owners[0])
    pointer = rf"ptr (?:noundef |nonnull |align 8 |dereferenceable\(32\) )*{owner}"
    # Bind both the full zero fill and the compiler barrier to the alloca itself.
    # Any intervening read, overwrite, call or early return invalidates the proof.
    wipe = re.search(
        rf'^  call void @llvm\.memset\.p0\.i64\({pointer}, i8 0, i64 32, i1 false\)[^\n]*\n'
        rf'  call void asm sideeffect (?:inteldialect )?"/\* \$\{{0(?::q)?\}} \*/", "r,~\{{memory\}}"\({pointer}\) (#\d+)\n'
        r'  fence syncscope\("singlethread"\) seq_cst\n'
        rf'  call void @llvm\.lifetime\.end\.p0\({pointer}\)\n'
        r'  ret i8 %[-\w.]+\n\Z', body, re.M)
    if wipe is None:
        raise ValueError("expected the owner zero fill, read barrier, compiler fence, lifetime end and return")
    if not re.search(rf"^attributes {wipe[1]} = \{{ nounwind memory\(read, inaccessiblemem: readwrite\) \}}$", ir, re.M):
        raise ValueError("cleanup barrier must be able to read the cleared bytes")
    for line in body[:wipe.start()].splitlines():
        if re.search(r"\bret\b", line):
            raise ValueError("return before cleanup")
        if re.search(r"\bcall\b", line) and not any(token in line for token in
                ("@llvm.lifetime.start.", "@llvm.memcpy.", 'asm sideeffect "",')):
            raise ValueError("unreviewed call in cleanup sentinel")
    return {"symbol": SYMBOL, "cleared_bytes": list(range(32)), "compiler_fence": True,
            "mechanism": "memset-and-read-barrier", "control_flow": "straight-line",
            "evidence": "final-release-LTO-IR"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    directory = args.artifact_dir
    ir_files = list(directory.glob("rscrypto_ct_evidence*.ll"))
    binaries = [path for path in (directory / "rscrypto-ct-evidence", directory / "rscrypto-ct-evidence.exe") if path.is_file()]
    report: dict[str, object] = {"status": "fail", "scope": "8-byte-aligned SecretBytes<32> drop sentinel only",
        "limits": ["Other alignments, owners, operations, heap cleanup, error paths and compiler-created copies are not verified.",
                   "IR is checked automatically; retained final disassembly still requires machine-code review."]}
    try:
        if len(ir_files) != 1 or len(binaries) != 1:
            raise ValueError("expected one final linked binary and its emitted LLVM IR")
        binary = binaries[0]
        # Use the checked final symbol map and named disassembly. PE binaries
        # need linker-map names because their native nm symbol table is empty.
        symbols = directory / (binary.name + ".binary.symbols.txt")
        assembly = directory / (binary.name + ".binary.disasm.txt")
        if not re.search(r"^[0-9a-fA-F]+ [0-9a-fA-F]+ [tTwW] _?" + SYMBOL + r"$", symbols.read_text(), re.M):
            raise ValueError("cleanup sentinel missing from linked binary symbol table")
        if not re.search(r"^[0-9a-fA-F]+ <_?" + SYMBOL + r">:$", assembly.read_text(), re.M):
            raise ValueError("cleanup sentinel missing from final disassembly")
        report.update(inspect_ir(ir_files[0].read_text()))
        report["artifacts"] = {path.name: digest(path) for path in (binary, ir_files[0], symbols, assembly)}
        report["status"] = "pass"
    except (OSError, ValueError) as error:
        report["error"] = str(error)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
