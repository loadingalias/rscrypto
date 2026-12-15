#!/usr/bin/env -S uv run python
"""Negative controls for the bounded optimized-cleanup gate."""
import sys
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zeroization import inspect_ir


def fixture():
    return """define i8 @zeroize_entry_secret_bytes_32(ptr %input) {
  %secret = alloca [32 x i8], align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %secret, ptr %input, i64 32, i1 false)
  %byte = load i8, ptr %secret, align 8
  call void @llvm.memset.p0.i64(ptr nonnull align 8 %secret, i8 0, i64 32, i1 false)
  call void asm sideeffect "/* ${0} */", "r,~{memory}"(ptr nonnull %secret) #7
  fence syncscope("singlethread") seq_cst
  call void @llvm.lifetime.end.p0(ptr nonnull %secret)
  ret i8 %byte
}
attributes #7 = { nounwind memory(read, inaccessiblemem: readwrite) }
"""


class ZeroizationTest(unittest.TestCase):
    def test_linked_evidence_with_pe_symbol_map(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            binary = directory / 'rscrypto-ct-evidence.exe'
            binary.write_bytes(b'linked PE fixture')
            (directory / 'rscrypto_ct_evidence.ll').write_text(fixture())
            # PE has no native nm names; the checked linker map names its code.
            binary.with_name(binary.name + '.binary.nm-symbols.txt').write_text('')
            binary.with_name(binary.name + '.binary.raw-disasm.txt').write_text('140001000: retq\n')
            symbols = binary.with_name(binary.name + '.binary.symbols.txt')
            assembly = binary.with_name(binary.name + '.binary.disasm.txt')
            symbols.write_text('0000000140001000 0000000000000010 T zeroize_entry_secret_bytes_32\n')
            assembly.write_text('0000000140001000 <zeroize_entry_secret_bytes_32>:\n140001000: retq\n')
            report = directory / 'report.json'

            def run():
                result = subprocess.run([sys.executable, str(Path(__file__).with_name('zeroization.py')),
                    '--artifact-dir', str(directory), '--out', str(report)], capture_output=True, text=True)
                return result.returncode, json.loads(report.read_text())

            code, evidence = run()
            self.assertEqual(code, 0, evidence)
            self.assertIn(symbols.name, evidence['artifacts'])
            self.assertIn(assembly.name, evidence['artifacts'])
            for path in (symbols, assembly):
                original = path.read_text()
                path.write_text('')
                self.assertEqual(run()[0], 1)
                path.write_text(original)

    def test_complete(self):
        self.assertEqual(inspect_ir(fixture())['cleared_bytes'], list(range(32)))

    def test_wrong_clear_or_missing_observer(self):
        for old, new in (("i8 0, i64 32", "i8 1, i64 32"),
                         ("i8 0, i64 32", "i8 0, i64 31"),
                         ("%secret, i8 0", "%other, i8 0"),
                         ("%secret) #7", "%other) #7"),
                         ("asm sideeffect", "asm"),
                         ("r,~{memory}", "r"),
                         ("memory(read, inaccessiblemem: readwrite)", "memory(none)"),
                         ("align 8", "align 1")):
            with self.subTest(change=new), self.assertRaises(ValueError):
                inspect_ir(fixture().replace(old, new))

    def test_missing_step_or_intervening_effect(self):
        lines = fixture().splitlines()
        for i in (4, 5, 6, 7, 8):
            with self.subTest(missing=lines[i]), self.assertRaises(ValueError):
                inspect_ir('\n'.join(lines[:i] + lines[i + 1:]))
        for operation in ('%read = load i8, ptr %secret', 'call void @unknown(ptr %secret)',
                          'store i8 1, ptr %secret', 'ret i8 %byte', 'br i1 %bit, label %a, label %b'):
            with self.subTest(operation=operation), self.assertRaises(ValueError):
                inspect_ir(fixture().replace('  call void asm', f'  {operation}\n  call void asm'))

    def test_missing_symbol(self):
        with self.assertRaises(ValueError):
            inspect_ir('')


if __name__ == '__main__':
    unittest.main()
