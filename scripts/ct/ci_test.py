"""Keep full CT selection complete."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from manifest import required_dudect_cases

spec = importlib.util.spec_from_file_location('ct_ci', Path(__file__).with_name('ci.py'))
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


class Verdict(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.lane = {'platform': 'aarch64-linux', 'lane': 'aarch64-linux'}
        self.gnu = 'aarch64-unknown-linux-gnu'
        self.musl = 'aarch64-unknown-linux-musl'

    def report(self, lane, target, *, flat=False, **fields):
        path = self.root if flat else self.root / f"ct-{lane['lane']}-reports"
        path = (path / f"ct-{lane['lane']}-reports.json" if lane.get('target')
                else path / target / 'release' / 'ct-report.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        report = {'kind': 'rscrypto.ct.full-report', 'profile': 'release', 'target': target,
                  'git_commit': 'commit', 'git_dirty': False, 'evidence_complete': True,
                  'status': 'pass', 'failure_count': 0, 'provenance_sha256': 'build',
                  'dudect': {'gate': 'required', 'filter': None, 'filter_tokens': [],
                             'smoke': False, 'shard': lane.get('shard')}}
        path.write_text(json.dumps({**report, **fields}))

    def test_both_arm_targets_must_pass_on_the_exact_clean_commit(self):
        self.report(self.lane, self.gnu)
        self.assertEqual(ci.verdict(self.root, [self.lane], '', 'commit'), 1)
        for fields in ({'status': 'fail', 'failure_count': 2}, {'failure_count': 1}, {'git_commit': 'other'},
                       {'git_dirty': True}, {'evidence_complete': False}, {'profile': 'debug'}):
            with self.subTest(fields=fields):
                self.report(self.lane, self.musl, **fields)
                self.assertEqual(ci.verdict(self.root, [self.lane], '', 'commit'), 1)
        self.report(self.lane, self.musl)
        self.assertEqual(ci.verdict(self.root, [self.lane], 'skipped', 'commit'), 0)
        self.assertEqual(ci.verdict(self.root, [self.lane], 'failure', 'commit'), 1)
        self.report(self.lane, self.gnu, flat=True)
        self.assertEqual(ci.verdict(self.root, [self.lane], '', 'commit'), 1)

    def test_flat_single_download_and_missing_second_lane(self):
        for target in (self.gnu, self.musl):
            self.report(self.lane, target, flat=True)
        self.assertEqual(ci.verdict(self.root, [self.lane], '', 'commit'), 0)
        second = {'platform': 'x86_64-linux', 'lane': 'x86_64-linux'}
        self.assertEqual(ci.verdict(self.root, [self.lane, second], '', 'commit'), 1)
        self.assertEqual(ci.verdict(self.root, [], '', 'commit'), 1)

    def test_required_riscv_keeps_all_shards_in_the_run_and_checks_exact_coverage(self):
        output = self.root / 'output'
        with patch.dict(os.environ, INPUT_ARCHITECTURES='riscv64-linux', REQUIRE_RISCV='true',
                        DIAGNOSTIC_CASE='', GITHUB_RUN_ID='42', GITHUB_OUTPUT=str(output)), \
             patch.object(sys, 'argv', ['ci.py', 'plan']):
            ci.main()
        values = dict(line.split('=', 1) for line in output.read_text().splitlines())
        self.assertEqual(values['riscv'], '')  # No second retry owner.
        lanes = json.loads(values['matrix'])['include']
        self.assertEqual([row['shard'] for row in lanes], ['1/4', '2/4', '3/4', '4/4'])
        self.assertEqual(len({row['lane'] for row in lanes}), 4)
        self.assertEqual(len(json.loads(values['builds'])['include']), 1)
        target = 'riscv64gc-unknown-linux-gnu'
        manifest = tomllib.loads((Path(__file__).resolve().parents[2] / 'ct.toml').read_text())
        cases = [{'name': case['name'], 'status': 'pass'} for case in required_dudect_cases(manifest, target)]
        for index, lane in enumerate(lanes):
            timing = {'gate': 'required', 'filter': None, 'filter_tokens': [], 'smoke': False,
                      'shard': lane['shard'], 'cases': cases[index::4]}
            self.report(lane, target, dudect=timing)
        self.assertEqual(ci.verdict(self.root, lanes, '', 'commit'), 0)
        for mismatch in ({'provenance_sha256': 'other'}, {'dudect': {**timing, 'shard': '1/4'}},
                         {'dudect': {**timing, 'gate': 'diagnostic'}},
                         {'dudect': {**timing, 'filter_tokens': ['mldsa']}},
                         {'dudect': {**timing, 'smoke': True}},
                         {'dudect': {**timing, 'cases': cases[:-4:4] + cases[:1]}}):
            self.report(lane, target, **{'dudect': timing, **mismatch})
            self.assertEqual(ci.verdict(self.root, lanes, '', 'commit'), 1)


class Selection(unittest.TestCase):
    def test_mldsa_suite_uses_the_required_inventory_on_all_three_native_targets(self):
        manifest = tomllib.loads((Path(__file__).resolve().parents[2] / 'ct.toml').read_text())
        cases = {case['name']: case for case in manifest['dudect_case']}
        dense = {'mldsa_ntt_dense_fixed_vs_random', 'mldsa_inverse_ntt_dense_fixed_vs_random',
                 'mldsa_inverse_ntt_portable_dense_fixed_vs_random',
                 'mldsa_montgomery_dense_fixed_vs_random', 'mldsa_product_dense_fixed_vs_random',
                 'mldsa_accumulate_dense_fixed_vs_random', 'mldsa_row_product_dense_fixed_vs_random'}
        # The zero-input cases of the four kernels POWER dispatches to its vector unit,
        # and of the two scalar arithmetic kernels.
        power_zero = {'mldsa_ntt_fixed_vs_random', 'mldsa_inverse_ntt_fixed_vs_random',
                      'mldsa_product_fixed_vs_random', 'mldsa_accumulate_fixed_vs_random',
                      'mldsa_row_product_fixed_vs_random', 'mldsa_montgomery_fixed_vs_random',
                      'mldsa_inverse_ntt_portable_fixed_vs_random'}
        for target, count in (('s390x-unknown-linux-gnu', 27), ('powerpc64le-unknown-linux-gnu', 20),
                              ('riscv64gc-unknown-linux-gnu', 27), ('x86_64-unknown-linux-gnu', 26)):
            selected = set(ci.replay_cases(cases, 'mldsa', target))
            required = {case['name'] for case in required_dudect_cases(manifest, target)
                        if case['primitive'] == 'signature.mldsa.secret_kernels'}
            self.assertEqual(selected, required)
            self.assertEqual(len(selected), count)
            self.assertTrue(dense <= selected)
            self.assertEqual(not power_zero & selected, target == 'powerpc64le-unknown-linux-gnu')
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'output'
            with patch.dict(os.environ, INPUT_ARCHITECTURES='s390x-linux,powerpc64le-linux,riscv64-linux',
                            DIAGNOSTIC_CASE='mldsa', GITHUB_RUN_ID='123', GITHUB_OUTPUT=str(output)), \
                 patch.object(sys, 'argv', ['ci.py', 'plan']):
                ci.main()
            values = dict(line.split('=', 1) for line in output.read_text().splitlines())
            targets = {row['target'] for row in json.loads(values['matrix'])['include']}
            self.assertEqual(targets, {'s390x-unknown-linux-gnu', 'powerpc64le-unknown-linux-gnu'})
            self.assertEqual(json.loads(values['riscv'])['target'], 'riscv64gc-unknown-linux-gnu')

    def test_power_diagnostic_preserves_target_bound_preparation(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'output'
            with patch.dict(os.environ, INPUT_ARCHITECTURES='powerpc64le-linux',
                            DIAGNOSTIC_CASE='mldsa_inverse_ntt_fixed_vs_random',
                            GITHUB_RUN_ID='123', GITHUB_OUTPUT=str(output)), patch.object(sys, 'argv', ['ci.py', 'plan']):
                ci.main()
            values = dict(line.split('=', 1) for line in output.read_text().splitlines())
            self.assertEqual(values['cross'], 'true')
            self.assertEqual(json.loads(values['builds']),
                             {'include': [{'target': 'powerpc64le-unknown-linux-gnu'}]})
            rows = json.loads(values['matrix'])['include']
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['target'], 'powerpc64le-unknown-linux-gnu')

    def test_native_diagnostic_measures_exact_cases_without_cross_builds(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'output'
            with patch.dict(os.environ, INPUT_ARCHITECTURES='aarch64-linux',
                            DIAGNOSTIC_CASE='mldsa_montgomery_dense_fixed_vs_random, mldsa_ntt_dense_fixed_vs_random',
                            GITHUB_RUN_ID='123', GITHUB_OUTPUT=str(output)), patch.object(sys, 'argv', ['ci.py', 'plan']):
                ci.main()
            values = dict(line.split('=', 1) for line in output.read_text().splitlines())
            self.assertEqual(values['cross'], 'false')
            [row] = json.loads(values['matrix'])['include']
            self.assertNotIn('target', row)
            self.assertEqual(row['diagnostic_cases'],
                             'mldsa_montgomery_dense_fixed_vs_random mldsa_ntt_dense_fixed_vs_random')

    def test_invalid_diagnostic_emits_no_runnable_matrix(self):
        for architectures, case, error in (
            ('powerpc64le-linux', 'mldsa_*', 'unknown CT diagnostic case'),
            ('x86_64-win', 'mldsa_inverse_ntt_fixed_vs_random', 'run on Linux platforms'),
            ('all', 'mldsa_inverse_ntt_fixed_vs_random', 'run on Linux platforms'),
            ('aarch64-linux', 'mldsa_ntt_fixed_vs_random,unknown_case', 'unknown CT diagnostic case'),
        ):
            with self.subTest(architectures=architectures, case=case), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary) / 'output'
                output.write_text('')
                with patch.dict(os.environ, INPUT_ARCHITECTURES=architectures, DIAGNOSTIC_CASE=case,
                                GITHUB_RUN_ID='123', GITHUB_OUTPUT=str(output)), patch.object(sys, 'argv', ['ci.py', 'plan']):
                    with self.assertRaisesRegex(ValueError, error):
                        ci.main()
                self.assertEqual(output.read_text(), '')

    def test_riscv_job_outlasts_required_case_budget(self):
        manifest = tomllib.loads((Path(__file__).resolve().parents[2] / 'ct.toml').read_text())
        cases = required_dudect_cases(manifest, 'riscv64gc-unknown-linux-gnu')
        longest_case = max(case.get('timeout_seconds', 300) for case in cases)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'output'
            with patch.dict(os.environ, INPUT_ARCHITECTURES='riscv64-linux',
                            DIAGNOSTIC_CASE='', GITHUB_RUN_ID='123', GITHUB_OUTPUT=str(output)), patch.object(sys, 'argv', ['ci.py', 'plan']):
                ci.main()
            values = dict(line.split('=', 1) for line in output.read_text().splitlines())
            self.assertEqual(values['native'], 'false')
            self.assertEqual(json.loads(values['matrix']), {'include': []})
            row = json.loads(values['riscv'])
            self.assertGreater(row['timeout'] * 60, longest_case)

    def test_one_many_all_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'output'
            for selection, count in (('x86_64-linux', 1), ('powerpc64le-linux', 1), ('s390x-linux', 1), ('x86_64-win,riscv64-linux', 2), ('all', 6)):
                output.write_text('')
                with patch.dict(os.environ, INPUT_ARCHITECTURES=selection,
                                DIAGNOSTIC_CASE='', GITHUB_RUN_ID='123', GITHUB_OUTPUT=str(output)), patch.object(sys, 'argv', ['ci.py', 'plan']):
                    ci.main()
                values = dict(line.split('=', 1) for line in output.read_text().splitlines())
                native = json.loads(values['matrix'])['include']
                self.assertEqual(values['native'], str(bool(native)).lower())
                self.assertNotIn('riscv64-linux', [row['platform'] for row in native])
                # RISC-V leaves the matrix for its dispatched run but keeps its plan row.
                rows = native + ([json.loads(values['riscv'])] if values['riscv'] else [])
                self.assertEqual(values['riscv'] != '', 'riscv' in selection or selection == 'all')
                self.assertEqual(len(rows), count)
                self.assertTrue(all(row['timeout'] == 360 for row in rows))
                expected_runners = {
                    'x86_64-linux': 'runs-on=123/runner=ct-x86_64-linux-intel/env=production',
                    'aarch64-linux': 'runs-on=123/runner=ct-aarch64-linux/env=production',
                    'x86_64-win': 'runs-on=123/runner=ct-x86_64-win-intel/env=production',
                    'riscv64-linux': 'ubuntu-24.04-riscv',
                    'powerpc64le-linux': 'ubuntu-24.04-ppc64le-p10',
                    's390x-linux': 'ubuntu-24.04-s390x',
                }
                self.assertEqual([row['runner'] for row in rows],
                                 [expected_runners[row['platform']] for row in rows])
                expected = {
                    'riscv64-linux': 'riscv64gc-unknown-linux-gnu',
                    'powerpc64le-linux': 'powerpc64le-unknown-linux-gnu',
                    's390x-linux': 's390x-unknown-linux-gnu',
                }
                builds = [{'target': expected[row['platform']]} for row in rows if row['platform'] in expected]
                self.assertEqual(json.loads(values['builds']), {'include': builds})
                self.assertEqual(values['cross'], str(bool(builds)).lower())
                self.assertEqual([row['target'] for row in rows if 'target' in row], [row['target'] for row in builds])


if __name__ == '__main__':
    unittest.main()
