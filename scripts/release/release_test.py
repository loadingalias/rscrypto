#!/usr/bin/env -S uv run python
"""Exercise the release preflight without forge writes."""
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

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
        self.enterContext(patch.dict(os.environ, GITHUB_ACTIONS='true', GITHUB_REPOSITORY='loadingalias/rscrypto',
                                     GITHUB_REF='refs/heads/main', GITHUB_SHA=self.sha, GITHUB_RUN_ID='7',
                                     EXPECTED_SOURCE='', PREVIEW='false'))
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
        self.tip = {'object': {'sha': self.sha}}
        self.ci = {'id': 4, 'path': '.github/workflows/ci.yml', 'event': 'push', 'head_sha': self.sha,
                   'head_repository': {'full_name': 'loadingalias/rscrypto'}, 'head_branch': 'main',
                   'status': 'completed', 'conclusion': 'success'}
        self.child = {**self.ci, 'id': 5, 'path': '.github/workflows/riscv.yml',
                      'display_title': 'RISC-V tests  for run 4', 'event': 'workflow_dispatch'}
        self.qualification = {**self.child, 'path': '.github/workflows/qualify.yml',
                              'id': 6, 'html_url': 'https://example.com/runs/6', 'run_attempt': 2}
        lanes = ['x86_64-linux', 'aarch64-linux', 'x86_64-win', 'powerpc64le-linux', 's390x-linux',
                 'riscv64-linux-1-of-4', 'riscv64-linux-2-of-4', 'riscv64-linux-3-of-4', 'riscv64-linux-4-of-4']
        targets = ['powerpc64le-unknown-linux-gnu', 's390x-unknown-linux-gnu', 'riscv64gc-unknown-linux-gnu']
        names = ['ct / verdict', 'fuzz / fuzz (aarch64-linux)', 'fuzz / fuzz (x86_64-linux)',
                 'fuzz / miri (x86_64-linux)', *[f'ct / Prepare {t} CT' for t in targets],
                 *[f'ct / {lane} evidence (full)' for lane in lanes]]
        jobs = [dict(name=name, status='completed', conclusion='success', head_sha=self.sha, run_attempt=2) for name in names]
        files = ['fuzz-x86_64-linux', 'fuzz-aarch64-linux', *[f'{t}-ct-prepared' for t in targets],
                 *[f'ct-{lane}-reports' for lane in lanes[:3]], *[f'ct-{lane}-full.tar.gz' for lane in lanes[:3]],
                 *[f'ct-{lane}-reports.json' for lane in lanes[3:]],
                 *[f'ct-{lane}-measurements.tar.gz' for lane in lanes[3:]]]
        artifacts = [dict(name=name, expired=False, size_in_bytes=42, workflow_run={'id': 6, 'head_sha': self.sha})
                     for name in files]
        self.qualify_path = f'/actions/workflows/qualify.yml/runs?branch=main&event=workflow_dispatch&head_sha={self.sha}&per_page=1'
        self.api = {
            '/git/ref/heads/main': self.tip, self.status_path: [self.mac_status],
            self.checks_path: {'check_runs': [self.riscv, self.own]},
            f'/actions/workflows/ci.yml/runs?branch=main&event=push&head_sha={self.sha}&per_page=1': {'workflow_runs': [self.ci]},
            self.qualify_path: {'workflow_runs': [self.qualification]},
            '/actions/runs/5': self.child,
            '/actions/runs/6/attempts/2/jobs?per_page=100&page=1': {'jobs': jobs},
            '/actions/runs/6/artifacts?per_page=100&page=1': {'artifacts': artifacts},
        }
        self.enterContext(patch.object(release, 'github', side_effect=self.api.__getitem__))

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
                 self.assertRaisesRegex(ValueError, 'Mac qualification'):
                release.require_macos(self.sha)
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

    def invoke(self, *args):
        with patch('sys.argv', ['release.py', *args]):
            release.main()

    def test_preflight_requires_the_latest_exact_qualification_with_retained_evidence(self):
        self.invoke('preflight')
        for mismatch in ({'head_sha': 'wrong'}, {'head_branch': 'topic'}, {'head_repository': {'full_name': 'fork/repo'}},
                         {'path': '.github/workflows/ct.yml'}, {'event': 'push'}, {'conclusion': 'failure'},
                         {'status': 'in_progress', 'conclusion': None}):
            with self.subTest(mismatch=mismatch), patch.dict(self.qualification, mismatch), self.assertRaises(ValueError):
                release.require_qualification(self.sha)
        with patch.dict(self.api, {self.qualify_path: {'workflow_runs': []}}), self.assertRaisesRegex(ValueError, 'qualify-release'):
            release.require_qualification(self.sha)
        jobs = self.api['/actions/runs/6/attempts/2/jobs?per_page=100&page=1']['jobs']
        for job in jobs:
            with self.subTest(job=job['name']), patch.dict(job, conclusion='skipped'), self.assertRaisesRegex(ValueError, 'jobs'):
                release.require_qualification(self.sha)
        with patch.dict(jobs[0], run_attempt=1), self.assertRaisesRegex(ValueError, 'jobs'):
            release.require_qualification(self.sha)
        files = self.api['/actions/runs/6/artifacts?per_page=100&page=1']['artifacts']
        for change in ({'expired': True}, {'size_in_bytes': 0}, {'workflow_run': {'id': 6, 'head_sha': 'other'}},
                       {'workflow_run': {'id': 8, 'head_sha': self.sha}}):
            with patch.dict(files[-1], change), self.assertRaisesRegex(ValueError, 'retained evidence'):
                release.require_qualification(self.sha)

    def test_release_refuses_incomplete_ci_or_a_riscv_pass_from_another_run(self):
        with patch.dict(self.ci, conclusion='failure'), self.assertRaisesRegex(ValueError, 'push CI'):
            release.require_ci(self.sha)
        for check in ('cancelled', 'failure', 'skipped'):
            with patch.dict(self.riscv, conclusion=check), self.assertRaisesRegex(ValueError, 'RISC-V tests'):
                release.require_ci(self.sha)
        with patch.dict(self.child, display_title='RISC-V tests for run 2'), self.assertRaisesRegex(ValueError, 'RISC-V tests'):
            release.require_ci(self.sha)
        self.api[self.checks_path] = {'check_runs': [self.own] * 100}
        self.api[self.checks_path[:-1] + '2'] = {'check_runs': [self.riscv, {**self.riscv, 'status': 'queued'}]}
        with self.assertRaisesRegex(ValueError, 'Pending check'):
            release.require_ci(self.sha)

    def test_qualification_and_publication_dispatch_separately(self):
        with patch.object(release, 'dispatch') as dispatch:
            for state in ('queued', 'in_progress', 'completed'):
                with patch.dict(self.qualification, status=state):
                    self.invoke('qualify')
            dispatch.assert_not_called()
            with patch.dict(self.api, {self.qualify_path: {'workflow_runs': []}}):
                self.invoke('qualify')
                dispatch.assert_called_once_with('qualify.yml', self.sha)
                dispatch.reset_mock()
                with self.assertRaisesRegex(ValueError, 'qualify-release'):
                    self.invoke('publish', 'minor')
                dispatch.assert_not_called()
            self.invoke('publish', 'minor')
            dispatch.assert_called_once_with('release.yml', self.sha, '-f', 'bump=minor')

    def tagged_release(self, extra=None):
        (self.root / 'Cargo.toml').write_text('[package]\nname="rscrypto"\nversion="1.3.0"\n')
        if extra:
            with (self.root / extra).open('a') as target:
                target.write('[dependencies]\nother = "1"\n')
        self.git('add', '.')
        self.git('commit', '-qm', 'chore(release): rscrypto v1.3.0', '-m', 'Rail-Release-Crates: rscrypto@1.3.0')
        self.git('tag', '-a', 'v1.3.0', '-m', 'v1.3.0')
        head = self.git('rev-parse', 'HEAD')
        self.tip['object']['sha'] = os.environ['GITHUB_SHA'] = head
        return head

    def test_only_a_tagged_version_change_can_resume_and_never_in_a_preview(self):
        head = self.tagged_release()
        with patch.object(release, 'dispatch') as dispatch:
            self.invoke('publish', 'minor')
            dispatch.assert_called_once_with('release.yml', head, '-f', 'bump=minor')
        with self.assertRaisesRegex(ValueError, 'preview a tagged release'):
            self.invoke('preview', 'minor')
        with patch.dict(os.environ, PREVIEW='true'), self.assertRaisesRegex(ValueError, 'preview a tagged release'):
            self.invoke('preflight')
        self.git('tag', '-d', 'v1.3.0')
        with self.assertRaisesRegex(ValueError, 'tags differ'):
            self.invoke('preflight')

    def test_tagged_source_change_cannot_borrow_parent_qualification(self):
        self.tagged_release('lib.rs')
        with self.assertRaisesRegex(ValueError, 'Unexpected release change'):
            self.invoke('preflight')

    def test_tagged_dependency_change_cannot_borrow_parent_qualification(self):
        self.tagged_release('Cargo.toml')
        with self.assertRaisesRegex(ValueError, 'Unexpected release change'):
            self.invoke('preflight')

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
        qualify = yaml.load((root / '.github/workflows/qualify.yml').read_text(), Loader=yaml.BaseLoader)
        self.assertEqual(set(qualify['jobs']), {'ct', 'fuzz'})
        self.assertEqual(qualify['jobs']['fuzz']['uses'], './.github/workflows/fuzz.yml')
        self.assertNotIn('with', qualify['jobs']['fuzz'])
        self.assertEqual(qualify['jobs']['ct']['with'], {'architectures': 'all', 'require_riscv': 'true'})
        jobs = yaml.load((root / '.github/workflows/release.yml').read_text(), Loader=yaml.BaseLoader)['jobs']
        self.assertEqual(set(jobs), {'release'})
        steps = jobs['release']['steps']
        install = next(index for index, step in enumerate(steps)
                       if 'scripts/tooling/x86_64-linux.sh --ci-package' in step.get('run', ''))
        self.assertIn('>>"$GITHUB_ENV"', steps[install]['run'])
        preflight = next(index for index, step in enumerate(steps)
                         if 'scripts/release/release.py preflight' in step.get('run', ''))
        publish = next(index for index, step in enumerate(steps) if step.get('id') == 'release')
        self.assertLess(install, preflight)
        auth = next(index for index, step in enumerate(steps) if step.get('id') == 'auth')
        self.assertLess(preflight, auth)
        self.assertLess(auth, publish)
        self.assertEqual(steps[preflight]['env']['PREVIEW'], steps[publish]['with']['dry-run'])

    def test_wrong_ref_sha_and_dirty_checkout_are_rejected(self):
        self.assertEqual(release.candidate(), self.sha)
        for key, value in [('GITHUB_REF', 'refs/heads/feature'), ('GITHUB_SHA', '0' * 40), ('EXPECTED_SOURCE', '1' * 40)]:
            with self.subTest(key=key), patch.dict(os.environ, {key: value}), self.assertRaises(ValueError):
                release.candidate()
        with patch.dict(self.tip['object'], sha='other'), self.assertRaisesRegex(ValueError, 'tip'):
            release.candidate()
        (self.root / 'Cargo.toml').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'checkout has changes'):
            release.candidate()

    def test_unknown_operation_is_rejected_before_forge_access(self):
        for operation in ('package', 'publish'):
            with self.subTest(operation=operation), patch.object(release, 'github') as github, \
                 patch('sys.argv', ['release.py', operation]), self.assertRaisesRegex(ValueError, 'usage'):
                release.main()
            github.assert_not_called()


if __name__ == '__main__':
    unittest.main()
