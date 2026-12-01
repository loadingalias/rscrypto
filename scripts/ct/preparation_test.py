#!/usr/bin/env -S uv run python
"""Verify CT preparation preserves measurements and rejects unmatched selectors."""

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import binsec

ROOT = Path(__file__).resolve().parents[2]
TARGET = "x86_64-unknown-linux-gnu"


def executable(path, source):
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(source)
  path.chmod(0o755)


def snapshot(root):
  return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()}


class PreparationTests(unittest.TestCase):
  def test_artifacts_preserve_evidence_on_success_and_failure(self):
    for target, failure in ((target, failure)
                            for target in (TARGET, "x86_64-pc-windows-msvc", "riscv64gc-unknown-linux-gnu",
                                           "s390x-unknown-linux-gnu")
                            for failure in ("", "--release", "-Zpanic-abort-tests", "rust-src")):
      with self.subTest(target=target, failure=failure), tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary).resolve()
        commands = root / "commands"
        executable(commands / "git", f"#!/bin/sh\nprintf '%s\\n' '{root}'\n")
        sysroot = root / "sysroot"
        rust_src = sysroot / "lib/rustlib/src/rust/library"
        if failure != "rust-src":
          (rust_src / "std/src").mkdir(parents=True)
          (rust_src / "std/src/lib.rs").write_bytes(b"// fixture rust-src\n")
        host = TARGET if target.startswith(("riscv64", "s390x")) else target
        executable(commands / "rustc", f"#!/bin/sh\n" +
                   f"if [ \"$*\" = '--print sysroot' ]; then echo '{sysroot}'; else echo 'host: {host}'; fi\n")
        llvm_bin = sysroot / "lib/rustlib" / host / "bin"
        for tool in ("llvm-objdump", "llvm-nm", "llvm-size"):
          executable(llvm_bin / tool, f"#!/bin/sh\necho 'sysroot {tool}'\n")
        objdump = commands / "custom tools/objdump"
        nm = commands / "custom tools/nm.exe"
        executable(objdump, f"#!{sys.executable}\n" + '''
import json, os, sys
from pathlib import Path
with Path(os.environ['OBJDUMP_CALLS']).open('a') as log:
  log.write(json.dumps(sys.argv[1:]) + '\\n')
print('override objdump')
''')
        executable(nm, "#!/bin/sh\necho 'override nm'\n")
        executable(commands / "cc", "#!/bin/sh\necho 'fixture linker'\n")
        executable(root / "scripts/lib/python.sh", f"#!/bin/sh\necho '{commands / 'reporter'}'\n")
        executable(commands / "reporter", f"#!{sys.executable}\n" + '''
import os, sys
if sys.argv[1:3] == ['-X', 'utf8']: del sys.argv[1:3]
if os.path.basename(sys.argv[1]) in ('provenance.py', 'library_harness.py'):
  os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
''')
        (root / "scripts/ct").mkdir()
        shutil.copy2(ROOT / "scripts/ct/provenance.py", root / "scripts/ct/provenance.py")
        shutil.copy2(ROOT / "scripts/ct/library_harness.py", root / "scripts/ct/library_harness.py")
        shutil.copy2(ROOT / "Cargo.toml", root / "Cargo.toml")
        for path in ("tools/Cargo.toml", "tools/ct-harness/Cargo.toml"):
          manifest = root / path
          manifest.parent.mkdir(parents=True, exist_ok=True)
          manifest.write_text('[package]\nname = "fixture"\nversion = "0.0.0"\n')
        for path in ("ct.toml", "Cargo.lock", "tools/Cargo.lock"):
          lockfile = root / path
          lockfile.parent.mkdir(parents=True, exist_ok=True)
          lockfile.touch()
        (root / "ct.toml").write_text('[equality_evidence.release_binary]\nfeatures = ["std", "full", "parallel", "os-entropy"]\n')
        executable(commands / "cargo", f"#!{sys.executable}\n" + '''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
assert os.environ['RUSTUP_TOOLCHAIN'] == os.environ['EXPECTED_TOOLCHAIN']
if args == ['-V']:
  print('cargo fixture')
  sys.exit(0)
if os.environ['FAIL_BUILD'] and os.environ['FAIL_BUILD'] in args:
  sys.exit(17)
build = Path(args[args.index('--target-dir') + 1])
assert not (build / 'stale-build').exists()
emit = build / args[args.index('--target') + 1] / 'release'
emit.mkdir(parents=True, exist_ok=True)
linked = '-Zpanic-abort-tests' in args
prefix = emit / 'rscrypto_ct_harness'
if linked:
  output = next(arg for arg in args if arg.startswith('--emit=llvm-ir='))
  prefix = Path(output.split('=', 2)[2].split(',', 1)[0]).with_suffix('')
for extension in ('s', 'o'):
  prefix.with_suffix('.' + extension).write_text('fresh')
prefix.with_suffix('.ll').write_text('attributes #0 = { "target-features"="+zknh,-relax,+v,+zknh" }\\n')
if linked:
  windows = 'windows-msvc' in args[args.index('--target') + 1]
  binary = emit / ('rscrypto-tests.exe' if windows else 'rscrypto-tests')
  binary.write_text('binary')
  print(json.dumps({'reason': 'compiler-artifact', 'target': {'name': 'rscrypto'}, 'profile': {'test': True}, 'executable': str(binary)}))
  if windows:
    flag = next(arg for arg in args if arg.startswith('link-arg=/MAP:'))
    Path(flag.removeprefix('link-arg=/MAP:')).write_text('map')
    print('"C:/Build Tools/link.exe" "input.o" "/OUT:C:/build/rscrypto-ct-evidence.exe"')
  else:
    flag = next(arg for arg in args if arg.startswith('link-arg=-Wl,--Map='))
    Path(flag.split('=', 2)[2]).write_text('map')
    print('linker "-o" binary')
''')
        output = root / "target/ct" / target / "release"
        retained = output / "dudect/runs/historical"
        retained.mkdir(parents=True)
        (retained / "dudect-raw.csv").write_bytes(b"original measurement\n")
        (output / "binsec").mkdir()
        (output / "binsec/report.json").write_text('{"status":"secure"}')
        before = snapshot(output)
        current_reports = ("provenance.json", "artifact-hashes.txt", "evidence-index.json",
                           "asm-heuristics.json", "asm-heuristics.md")
        for name in current_reports:
          (output / name).write_text("stale report")
        artifacts = output / "artifacts"
        artifacts.mkdir()
        (artifacts / "stale-artifact").write_text("stale")
        build = root / "target/ct-build" / target / "release"
        build.mkdir(parents=True)
        (build / "stale-build").write_text("stale")
        before_preflight = snapshot(output)
        env = {key: value for key, value in os.environ.items()
               if key not in {"BASH_ENV", "ENV"} and not key.startswith("BASH_FUNC_")}
        env.update(PATH=str(commands) + os.pathsep + os.environ["PATH"], FAIL_BUILD=failure)
        env.update(LLVM_OBJDUMP=str(objdump), LLVM_NM=str(nm.with_suffix("")))
        env["OBJDUMP_CALLS"] = str(root / "objdump-calls.jsonl")
        env['EXPECTED_TOOLCHAIN'] = subprocess.check_output(
          [str(ROOT / 'scripts/lib/toolchain.sh')], text=True).strip()
        env.pop("LLVM_SIZE", None)
        result = subprocess.run(
          [shutil.which("bash"), str(ROOT / "scripts/ct/artifacts.sh"), "--target", target],
          cwd=root, env=env, capture_output=True, text=True,
        )
        if failure == "rust-src":
          self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
          self.assertIn("missing rust-src", result.stderr)
          self.assertIn("rustup component add", result.stderr)
          self.assertEqual(snapshot(output), before_preflight)
          self.assertTrue((build / "stale-build").is_file())
          self.assertFalse((root / "objdump-calls.jsonl").exists())
          continue
        self.assertEqual(result.returncode, 17 if failure else 0, result.stdout + result.stderr)
        self.assertFalse((artifacts / "stale-artifact").exists())
        self.assertFalse((build / "stale-build").exists())
        for path, contents in before.items():
          self.assertEqual((output / path).read_bytes(), contents)
        for name in current_reports:
          path = output / name
          if failure:
            self.assertFalse(path.exists(), name)
          elif path.exists():
            self.assertNotEqual(path.read_text(), "stale report", name)
        if not failure:
          disassemblies = [json.loads(line) for line in (root / "objdump-calls.jsonl").read_text().splitlines()
                           if "--disassemble" in json.loads(line)]
          self.assertEqual(len(disassemblies), 1)  # The final linked binary.
          for command in disassemblies:
            self.assertEqual("--mattr=+vector,+message-security-assist-extension4" in command, target == "s390x-unknown-linux-gnu", command)
            # llvm-objdump decodes only the RISC-V extensions it is given: each one that the IR enables.
            self.assertEqual("--mattr=+v,+zknh" in command, target.startswith("riscv64"), command)
          binary = "rscrypto-ct-evidence.exe" if "windows" in target else "rscrypto-ct-evidence"
          self.assertEqual((artifacts / binary).read_text(), "binary")
          provenance = json.loads((output / "provenance.json").read_text())
          self.assertEqual(provenance["rust_src"], {
            "path": str(rust_src),
            "std_lib_sha256": hashlib.sha256(b"// fixture rust-src\n").hexdigest(),
          })
          tools = provenance["tools"]
          for tool, output_name, expected in (
            ("llvm_objdump", f"{binary}.binary.raw-disasm.txt", "override objdump"),
            ("llvm_nm", "rscrypto_ct_harness.o.raw-symbols.txt", "override nm"),
            ("llvm_size", "rscrypto_ct_harness.o.size.txt", "sysroot llvm-size"),
          ):
            self.assertEqual(tools[tool], expected)
            self.assertEqual((artifacts / output_name).read_text().strip(), expected)

  def test_binsec_selection_preserves_unrelated_results(self):
    manifest = {
      "target": [{"name": TARGET, "claim": "ct-claimed", "binsec": "required"},
                 {"name": "unsupported", "binsec": "unsupported"}],
      "binsec_kernel": [{"id": "known", "symbol": "known_symbol", "targets": [TARGET]}],
    }
    for selector, target, expected in (
      ("typo", TARGET, 2), ("known", "unsupported", 2),
      ("typo", "unsupported", 2), ("", TARGET, 2),
      ("known", TARGET, 0), ("known_symbol", TARGET, 0),
      (None, TARGET, 1), (None, "unsupported", 0),
    ):
      with self.subTest(selector=selector, target=target), tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        output = root / "target/ct" / target / "release/binsec"
        output.mkdir(parents=True)
        (output / "unrelated.json").write_text("retained")
        before = snapshot(output)
        ct = {**manifest, "binsec_kernel": []} if selector is None else manifest
        args = ["binsec.py", "--target", target, "--allow-missing-binsec"]
        if selector is not None:
          args += ["--kernel", selector]
        with patch.object(binsec, "ROOT", root), patch.object(binsec, "load_manifest", return_value=ct), \
             patch.object(binsec, "find_binsec", return_value=None) as probe, \
             patch.object(binsec, "candidate_identity", return_value={}), patch.object(sys, "argv", args), \
             contextlib.redirect_stderr(io.StringIO()) as stderr, contextlib.redirect_stdout(io.StringIO()):
          try:
            status = binsec.main()
          except SystemExit as error:
            status = error.code
        self.assertEqual(status, expected)
        for path, contents in before.items():
          self.assertEqual((output / path).read_bytes(), contents)
        if expected == 2:
          self.assertIn("no BINSEC kernel matches", stderr.getvalue())
          probe.assert_not_called()
          self.assertEqual(snapshot(output), before)
        if selector in ("known", "known_symbol") and target == TARGET:
          self.assertTrue((output / "known/binsec-report.json").is_file())


if __name__ == "__main__":
  unittest.main()
