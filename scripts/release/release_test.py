#!/usr/bin/env -S uv run python
"""Exercise the release preflight without forge writes."""
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import call, patch

import yaml

spec = importlib.util.spec_from_file_location('release', Path(__file__).with_name('release.py'))
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


class Release(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        subprocess.run(['git', 'init', '-q', str(self.root)], check=True)
        self.git('config', 'commit.gpgsign', 'false')
        self.git('config', 'user.name', 'Release Test')
        self.git('config', 'user.email', 'release@example.invalid')
        (self.root / 'Cargo.toml').write_text('[package]\nname="rscrypto"\nversion="1.2.3"\n')
        self.git('add', '.')
        self.git('commit', '-qm', 'source')
        self.sha = self.git('rev-parse', 'HEAD')
        self.enterContext(patch.object(release, 'ROOT', self.root))
        self.enterContext(patch.dict(os.environ, GITHUB_REF='refs/heads/main', GITHUB_SHA=self.sha, GITHUB_RUN_ID='7'))
        self.rustc = 'rustc nightly\ncommit-hash: ' + '1' * 40 + '\nhost: x86_64-unknown-linux-gnu'
        self.enterContext(patch.object(release, 'compiler', return_value=self.rustc))
        self.status_path = f'/commits/{self.sha}/statuses?per_page=100&page=1'
        self.mac_status = {'context': 'rscrypto/macos', 'state': 'success',
                           'description': release.macos_description(self.git('rev-parse', 'HEAD^{tree}'), self.rustc)}
        self.checks_path = f'/commits/{self.sha}/check-runs?per_page=100&page=1'
        self.riscv = {'name': 'riscv64-linux (tests)', 'status': 'completed', 'conclusion': 'success',
                      'details_url': 'https://github.com/example/fixture/actions/runs/5/job/1'}
        # The release job itself is still running; it never waits for its own run.
        self.own = {'name': 'release', 'status': 'in_progress', 'conclusion': None,
                    'details_url': 'https://github.com/example/fixture/actions/runs/7/job/2'}
        self.enterContext(patch.object(release.time, 'sleep'))

    def git(self, *args):
        return subprocess.check_output(['git', '-C', str(self.root), *args], text=True).strip()

    def test_macos_gate_binds_source_compiler_and_latest_result(self):
        for statuses in ([], [{**self.mac_status, 'state': state} for state in ('failure', 'success')],
                         [{**self.mac_status, 'state': 'pending'}],
                         [{**self.mac_status, 'description': release.macos_description('0' * 40, self.rustc)}],
                         [{**self.mac_status, 'description': release.macos_description(self.git('rev-parse', 'HEAD^{tree}'), self.rustc + '\nLLVM version: other')}],
                         [{**self.mac_status, 'context': 'unrelated'}]):
            with self.subTest(statuses=statuses), \
                 patch.object(release, 'github', return_value=statuses) as github, \
                 patch('sys.argv', ['release.py', 'preflight']), self.assertRaisesRegex(ValueError, 'Mac qualification'):
                release.main()
            github.assert_called_once_with(self.status_path)
        with patch.object(release, 'github', return_value=[self.mac_status]):
            release.require_macos(self.sha)
            # A matching compiler from a different host is valid; a changed distribution is not.
            with patch.object(release, 'compiler', return_value=self.rustc.replace('x86_64-unknown-linux-gnu', 'aarch64-apple-darwin')):
                release.require_macos(self.sha)
            with patch.object(release, 'compiler', return_value=self.rustc + '\nLLVM version: changed'), \
                 self.assertRaisesRegex(ValueError, 'compiler'):
                release.require_macos(self.sha)
        unrelated = [{'context': 'other', 'state': 'success'}] * 100
        with patch.object(release, 'github', side_effect=[unrelated, [self.mac_status]]) as github:
            release.require_macos(self.sha)
        self.assertEqual(github.call_args.args, (f'/commits/{self.sha}/statuses?per_page=100&page=2',))

    def test_preflight_requires_the_mac_and_a_finished_push_ci_with_riscv(self):
        with patch.object(release, 'github', side_effect=[[self.mac_status], {'check_runs': [self.riscv, self.own]}]) as github, \
             patch('sys.argv', ['release.py', 'preflight']):
            release.main()
        self.assertEqual(github.call_args_list, [call(self.status_path), call(self.checks_path)])

    def test_release_waits_for_push_ci_and_refuses_it_without_riscv(self):
        running = {**self.riscv, 'name': 'x86_64-linux', 'status': 'in_progress', 'conclusion': None}
        with patch.object(release, 'github', side_effect=[{'check_runs': [running, self.riscv]},
                                                          {'check_runs': [{**running, 'status': 'completed'}, self.riscv]}]) as github:
            release.wait_for_checks(self.sha)
        self.assertEqual(github.call_count, 2)
        # Push CI skips RISC-V when no runner starts it; cancelled, failed, or absent tests block the release.
        for checks in ([], [{**self.riscv, 'conclusion': state} for state in ('cancelled', 'failure', 'skipped')]):
            with self.subTest(checks=checks), patch.object(release, 'github', return_value={'check_runs': checks}), \
                 self.assertRaisesRegex(ValueError, 'RISC-V'):
                release.wait_for_checks(self.sha)
        with patch.object(release, 'github', return_value={'check_runs': [running, self.riscv]}), \
             self.assertRaisesRegex(ValueError, 'still run'):
            release.wait_for_checks(self.sha, minutes=2)
        # A large commit must not hide an unfinished check on the next page.
        with patch.object(release, 'github', side_effect=[{'check_runs': [self.riscv] * 100}, {'check_runs': [running]},
                                                          {'check_runs': [self.riscv] * 100}, {'check_runs': []}]):
            release.wait_for_checks(self.sha)

    def test_release_calls_the_full_fuzz_campaign_and_reruns_no_ci(self):
        root = Path(__file__).resolve().parents[2]
        workflow = yaml.load((root / '.github/workflows/fuzz.yml').read_text(), Loader=yaml.BaseLoader)
        inputs = workflow['on']['workflow_call']['inputs']
        self.assertEqual(inputs['campaign']['default'], 'smoke')
        self.assertGreaterEqual(int(inputs['duration']['default']), 120)
        self.assertNotIn('architectures', inputs)
        self.assertNotIn('targets', inputs)
        matrix = workflow['jobs']['fuzz']['strategy']['matrix']
        self.assertIn('["x86_64-linux","aarch64-linux"]', matrix['platform'])
        self.assertIn({'platform': 'x86_64-linux', 'task': 'miri'}, matrix['include'])
        self.assertNotIn('continue-on-error', workflow['jobs']['fuzz'])
        jobs = yaml.load((root / '.github/workflows/release.yml').read_text(), Loader=yaml.BaseLoader)['jobs']
        self.assertEqual(set(jobs), {'ct', 'fuzz', 'release'})
        self.assertEqual(jobs['fuzz'], {'uses': './.github/workflows/fuzz.yml'})
        self.assertEqual(set(jobs['release']['needs']), {'ct', 'fuzz'})
        steps = jobs['release']['steps']
        install = next(index for index, step in enumerate(steps)
                       if 'scripts/tooling/x86_64-linux.sh --ci-package' in step.get('run', ''))
        self.assertIn('>>"$GITHUB_ENV"', steps[install]['run'])
        preflight = next(index for index, step in enumerate(steps)
                         if 'scripts/release/release.py preflight' in step.get('run', ''))
        publish = next(index for index, step in enumerate(steps) if step.get('id') == 'release')
        self.assertLess(install, preflight)
        self.assertLess(preflight, publish)

    def test_wrong_ref_sha_and_dirty_checkout_are_rejected(self):
        self.assertEqual(release.candidate(), self.sha)
        for key, value in [('GITHUB_REF', 'refs/heads/feature'), ('GITHUB_SHA', '0' * 40)]:
            with self.subTest(key=key), patch.dict(os.environ, {key: value}), self.assertRaises(ValueError):
                release.candidate()
        (self.root / 'Cargo.toml').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'tracked changes'):
            release.candidate()

    def test_unknown_operation_is_rejected_before_forge_access(self):
        for operation in ('package', 'publish'):
            with self.subTest(operation=operation), patch.object(release, 'github') as github, \
                 patch('sys.argv', ['release.py', operation]), self.assertRaisesRegex(ValueError, 'usage'):
                release.main()
            github.assert_not_called()


if __name__ == '__main__':
    unittest.main()
