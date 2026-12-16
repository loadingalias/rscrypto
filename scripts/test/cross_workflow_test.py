#!/usr/bin/env -S uv run python
"""Exercise shared preparation actions and protect their qualification boundaries."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[2]
ACTION = './.github/actions/cross-build/'
sys.path.insert(0, str(ROOT / 'scripts/bench'))
import ci as bench_ci  # noqa: E402
from ci_platforms import PLATFORMS  # noqa: E402


def read_yaml(path):
    return yaml.load((ROOT / path).read_text(), Loader=yaml.BaseLoader)


class CrossWorkflow(unittest.TestCase):
    def setUp(self):
        self.setup = read_yaml('.github/actions/cross-build/setup/action.yml')['runs']['steps']
        self.upload = read_yaml('.github/actions/cross-build/upload/action.yml')['runs']['steps']
        temporary = tempfile.TemporaryDirectory(prefix='cross workflow ')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / 'output'
        self.output.touch()
        self.env = {key: value for key, value in os.environ.items()
                    if key not in ('BASH_ENV', 'ENV') and not key.startswith('BASH_FUNC_')}
        self.env.update(GITHUB_OUTPUT=str(self.output), GITHUB_PATH=str(self.output))

    def execute(self, step, **env):
        return subprocess.run(['bash', '--noprofile', '--norc', '-eo', 'pipefail', '-c', step['run']],
                              cwd=self.root, env={**self.env, **env}, text=True, capture_output=True)

    def test_setup_preserves_target_and_stops_on_installation_failure(self):
        [install] = self.setup
        installer = self.root / 'scripts/tooling/x86_64-linux.sh'
        installer.parent.mkdir(parents=True)
        installer.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > arguments\nexit "${INSTALL_EXIT:-0}"\n')
        installer.chmod(0o755)
        for target in ('s390x-unknown-linux-gnu', 'target with spaces'):
            with self.subTest(target=target):
                self.output.write_text('')
                result = self.execute(install, TARGET=target)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual((self.root / 'arguments').read_text().splitlines(), ['--ci-cross-build', target])
                self.assertEqual(self.output.read_text(), str(Path.home() / '.cargo/bin') + '\n')
        self.output.write_text('')
        result = self.execute(install, TARGET='s390x-unknown-linux-gnu', INSTALL_EXIT='42')
        self.assertEqual(result.returncode, 42)
        self.assertEqual(self.output.read_text(), '')

    def test_upload_requires_both_files_and_keeps_consumer_names(self):
        require, upload = self.upload
        self.assertNotIn('if', upload)  # The transfer must require successful preparation.
        self.assertNotIn('continue-on-error', upload)
        self.assertEqual(upload['with'], {
            'name': '${{ steps.bundle.outputs.artifact }}',
            'path': '${{ steps.bundle.outputs.archive }}\ntarget/${{ inputs.target }}-tools.tar.gz\n',
            'if-no-files-found': 'error', 'retention-days': "${{ inputs.suite == 'ct' && 7 || 2 }}",
        })
        target = 'riscv64gc-unknown-linux-gnu'
        # Benchmark preparation transfers a directory with one sealed archive per catalog target.
        cases = [('tests', 'tests.tar.xz', 'tests.tar.xz', 'tests'), ('ct', 'ct.tar.gz', 'ct.tar.gz', 'ct-prepared'),
                 ('bench', 'bench', 'bench/sha2.tar.gz', 'bench-prepared'),
                 ('profile', 'profile.tar.gz', 'profile.tar.gz', 'profile-prepared')]
        (self.root / 'target').mkdir()
        tools = self.root / 'target' / f'{target}-tools.tar.gz'
        for suite, filename, prepared, artifact in cases:
            with self.subTest(suite=suite):
                archive = self.root / 'target' / f'{target}-{prepared}'
                archive.parent.mkdir(exist_ok=True)
                archive.write_bytes(b'prepared suite')
                tools.write_bytes(b'runner tools')
                self.output.write_text('')
                result = self.execute(require, TARGET=target, SUITE=suite)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.output.read_text(),
                                 f'archive=target/{target}-{filename}\nartifact={target}-{artifact}\n')
                for missing in (archive, tools):
                    missing.unlink()
                    self.output.write_text('')
                    result = self.execute(require, TARGET=target, SUITE=suite)
                    self.assertEqual(result.returncode, 1)
                    self.assertIn('Missing prepared artifact:', result.stderr)
                    self.assertEqual(self.output.read_text(), '')
                    missing.write_bytes(b'restored fixture')
        archive = self.root / 'target' / f'{target}-bench' / 'sha2.tar.gz'
        archive.write_bytes(b'prepared suite')
        self.output.write_text('')
        result = self.execute(require, TARGET=target, SUITE='bench', ARTIFACT='bench-prepared-riscv64-linux-hashes')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.output.read_text(),
                         f'archive=target/{target}-bench\nartifact=bench-prepared-riscv64-linux-hashes\n')
        self.output.write_text('')
        result = self.execute(require, TARGET=target, SUITE='unknown')
        self.assertEqual(result.returncode, 2)
        self.assertEqual(self.output.read_text(), '')

    def test_callers_keep_preparation_separate_from_native_qualification(self):
        bench_artifact = 'bench-prepared-${{ matrix.platform }}-${{ matrix.family }}'
        for filename, producer, consumer, suite, command, artifact in (
            ('ci', 'cross-build', 'native', 'tests', 'just test-cross prepare', '${{ matrix.target }}-tests'),
            ('ct', 'cross-build', 'ct', 'ct', 'just ct-full --target', '${{ matrix.target }}-ct-prepared'),
            ('bench', 'cross-build', 'bench', 'bench', 'scripts/lib/python.sh scripts/bench/ci.py prepare', bench_artifact),
            ('profile', 'prepare', 'capture', 'profile', 'scripts/lib/python.sh scripts/bench/profile_ci.py prepare',
             '${{ needs.plan.outputs.target }}-profile-prepared'),
        ):
            with self.subTest(workflow=filename):
                jobs = read_yaml(f'.github/workflows/{filename}.yml')['jobs']
                build, native = jobs[producer], jobs[consumer]
                target = '${{ needs.plan.outputs.target }}' if suite == 'profile' else '${{ matrix.target }}'
                steps = build['steps']
                setup, = [step for step in steps if step.get('uses') == ACTION + 'setup']
                upload, = [step for step in steps if step.get('uses') == ACTION + 'upload']
                prepare, = [step for step in steps if command in step.get('run', '')]
                self.assertEqual(setup['with'], {'target': target})
                expected = {'target': target, 'suite': suite}
                if suite == 'bench':
                    # One transfer per platform and primitive family; the default name would collide.
                    expected['artifact'] = bench_artifact
                self.assertEqual(upload['with'], expected)
                self.assertLess(steps.index(setup), steps.index(prepare))
                self.assertLess(steps.index(prepare), steps.index(upload))
                self.assertNotIn('if', setup)
                self.assertNotIn('if', upload)
                self.assertTrue(all('continue-on-error' not in step for step in (setup, prepare, upload)))
                self.assertIn('source "$HOME/.local/share/rscrypto-tooling/environment.sh"', prepare['run'])
                needs = native['needs']
                self.assertIn(producer, needs if isinstance(needs, list) else [needs])
                download, = [step for step in native['steps']
                             if step.get('uses', '').startswith('actions/download-artifact@')]
                self.assertEqual(download['with']['name'], artifact)
                self.assertNotIn('run-id', download['with'])
                if suite != 'profile':
                    # Each target is its own signal: one failure must not cancel the others.
                    self.assertEqual(build['strategy']['fail-fast'], 'false')
                    self.assertEqual(native['strategy']['fail-fast'], 'false')
                if suite in ('tests', 'ct'):
                    self.assertIn('just test-transfer', prepare['run'])

    def test_ct_shards_send_the_report_first_and_keep_only_native_measurements(self):
        identify, report, package, archive = read_yaml(ACTION + 'measurements/action.yml')['runs']['steps']
        root = self.root / 'target/ct/riscv64gc-unknown-linux-gnu/release'
        keep = ['ct-report.json', 'ct-report.md', 'full/logs/command.log', 'memcheck/result.json',
                'dudect/runs/transferred-1/cases/test/dudect-raw.csv', 'dudect/runs/transferred-1/shared/prepared.json']
        for name in [*keep, 'import-1/original/shared/binary', 'artifacts/kernel', 'dudect/runs/transferred-1/shared/binary']:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        for shard in (1, 2):
            lane = f'riscv64-linux-{shard}-of-4'
            for step, upload in ((identify, report), (package, archive)):
                # Match Linux tar on macOS, where tar also stores Finder metadata by default.
                result = self.execute(step, LANE=lane, COPYFILE_DISABLE='1')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(upload['with']['archive'], 'false')
                self.assertEqual(upload['with']['if-no-files-found'], 'error')
                path = self.root / upload['with']['path'].replace('${{ inputs.lane }}', lane)
                if step is identify:
                    self.assertEqual(path.name, f'ct-{lane}-reports.json')
                    self.assertEqual(path.read_text(), 'ct-report.json')
                else:
                    self.assertEqual(path.name, f'ct-{lane}-measurements.tar.gz')
                    with tarfile.open(path) as bundle:
                        files = {row.name for row in bundle if row.isfile()}
                    self.assertEqual(files, {f'ct/riscv64gc-unknown-linux-gnu/release/{name}' for name in keep})

    def test_cross_execution_evidence_has_distinct_target_filenames(self):
        ci = read_yaml('.github/workflows/ci.yml')
        native = ci['jobs']['native']
        riscv = read_yaml('.github/workflows/riscv.yml')
        cases = [(ci, native, row['target']) for row in native['strategy']['matrix']['include'] if 'target' in row]
        cases.append((riscv, riscv['jobs']['execute'], riscv['env']['TARGET']))
        results = self.root / 'target/cross-results'
        results.mkdir(parents=True)
        names = set()
        for workflow, job, target in cases:
            with self.subTest(target=target):
                pack, = [step for step in job['steps'] if step.get('name') == 'Package cross-compiled execution evidence']
                upload, = [step for step in job['steps'] if step.get('name') == 'Retain cross-compiled execution evidence']
                payload = f'{{"target": "{target}"}}\n'.encode()
                (results / 'summary.json').write_bytes(payload)
                environment = {**workflow.get('env', {}), **job.get('env', {}), **pack.get('env', {})}
                result = self.execute(pack, TARGET=environment['TARGET'].replace('${{ matrix.target }}', target))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(upload['with']['archive'], 'false')
                path = upload['with']['path'].replace('${{ matrix.target }}', target).replace('${{ env.TARGET }}', target)
                archive = self.root / path
                # Raw upload ignores `name`: the filename is the discoverable artifact identity.
                self.assertEqual(archive.name, f'{target}-results.tar.gz')
                self.assertNotIn(archive.name, names)
                names.add(archive.name)
                with tarfile.open(archive) as evidence:
                    self.assertEqual(evidence.extractfile('cross-results/summary.json').read(), payload)

    def test_no_leg_judges_stack_measurements_and_the_stack_job_waits_for_all(self):
        # No leg judges its own measurements, and each leg uploads them. One job judges all of them.
        ci = read_yaml('.github/workflows/ci.yml')
        riscv = read_yaml('.github/workflows/riscv.yml')
        native = ci['jobs']['native']
        measuring = [*ci['jobs']['native']['steps'], *riscv['jobs']['execute']['steps']]
        commands = [step['run'] for step in measuring if 'run' in step]
        self.assertTrue([command for command in commands if 'just stack-worker' in command])
        for command in commands:
            for line in command.splitlines():
                if 'stack-allowances' in line or 'stack-worker' in line or 'painted.py' in line:
                    self.assertNotIn('--check', line)
        self.assertNotIn('stack', [row['platform'] for row in native['strategy']['matrix']['include']])
        upload, = [step for step in native['steps'] if step.get('name') == 'Retain painted-stack measurements']
        self.assertTrue(upload['if'].startswith('!cancelled() && (matrix.target ||'), upload['if'])
        child, = [step for step in riscv['jobs']['execute']['steps']
                  if step.get('name') == 'Retain painted-stack measurements']
        self.assertEqual((child['if'], child['with']['name']),
                         ("${{ !cancelled() && inputs.suite == 'tests' }}", 'stack-paint-${{ env.PLATFORM }}'))
        stack = ci['jobs']['stack']
        # It runs after a failed leg too, so that the verdict names each absent report.
        self.assertEqual((stack['needs'], stack['if']), (['native', 'riscv64-linux'], '${{ !cancelled() }}'))
        self.assertEqual(ci['jobs']['riscv64-linux']['outputs'],
                         {'run-id': '${{ steps.execute.outputs.run-id }}',
                          'skipped': '${{ steps.execute.outputs.skipped }}'})
        check, = [step for step in stack['steps'] if step.get('name') == 'Check owned stack bounds against their budgets']
        self.assertEqual(check['if'], '${{ !cancelled() }}')
        # The judge writes this run's measured libc allowances; the bounds compose exactly those.
        self.assertIn('--allowances target/stack-paint/allowances.json', check['run'])

    def test_stack_judgement_expects_every_measuring_leg_and_names_an_unjudged_riscv_run(self):
        ci = read_yaml('.github/workflows/ci.yml')
        judge, = [step for step in ci['jobs']['stack']['steps'] if step.get('name', '').startswith('Judge painted')]
        legs = {'x86_64-linux': 'x86_64-unknown-linux-gnu', 'aarch64-linux': 'aarch64-unknown-linux-gnu',
                'x86_64-win': 'x86_64-pc-windows-msvc'}
        rows = ci['jobs']['native']['strategy']['matrix']['include']
        measured = [row.get('target') or legs[row['platform']] for row in rows
                    if 'target' in row or row['platform'] in legs]
        riscv = 'riscv64gc-unknown-linux-gnu'
        tooling = self.root / '.local/share/rscrypto-tooling/environment.sh'
        tooling.parent.mkdir(parents=True)
        tooling.write_text('')
        python = self.root / 'scripts/lib/python.sh'
        python.parent.mkdir(parents=True)
        python.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > arguments\nexit "${JUDGE_EXIT:-0}"\n')
        python.chmod(0o755)
        # A native leg uploads flat reports. A cross leg keeps its `run-*/stack-paint/` path in the artifact.
        reports = ['target/stack-paint/judged/run-a/stack-paint/stack-worker-b.json',
                   'target/stack-paint/judged/stack-worker-a.json']
        for report in reports:
            (self.root / report).parent.mkdir(parents=True, exist_ok=True)
            (self.root / report).write_text('{}')
        summary = self.root / 'summary'
        fork = 'a pull request from a fork cannot dispatch the RISC-V run'
        late = 'no RISC-V runner started within 30 minutes'
        cases = [({}, True, None), ({'RISCV_SKIPPED': 'true'}, False, late),
                 ({'RISCV_SKIPPED': 'true', 'REQUIRE_RISCV': 'true'}, True, None),
                 ({'FORK_PULL_REQUEST': 'true'}, False, fork),
                 ({'FORK_PULL_REQUEST': 'true', 'REQUIRE_RISCV': 'true'}, True, None)]
        for env, judged, reason in cases:
            with self.subTest(env=env):
                summary.write_text('')
                result = self.execute(judge, HOME=str(self.root), GITHUB_STEP_SUMMARY=str(summary),
                                      **{'FORK_PULL_REQUEST': 'false', 'REQUIRE_RISCV': '', 'RISCV_SKIPPED': '', **env})
                self.assertEqual(result.returncode, 0, result.stderr)
                expected = [*measured, riscv] if judged else measured
                arguments = (self.root / 'arguments').read_text().splitlines()
                self.assertEqual(arguments[:2], ['scripts/stack/painted.py', 'judge'])
                self.assertEqual(sorted(arguments[2:4]), reports)
                self.assertEqual(arguments[-2:], ['--allowances', 'target/stack-paint/allowances.json'])
                self.assertEqual(sorted(arguments[4:-2]), sorted(f'--expect={target}' for target in expected))
                if reason:
                    message = f'The {riscv} painted-stack reports were not judged: {reason}.'
                    self.assertIn(f'::notice title=RISC-V stack not judged::{message}', result.stdout)
                    self.assertEqual(summary.read_text(), message + '\n')
                else:
                    self.assertNotIn('not judged', result.stdout + summary.read_text())
        result = self.execute(judge, HOME=str(self.root), GITHUB_STEP_SUMMARY=str(summary), JUDGE_EXIT='1')
        self.assertEqual(result.returncode, 1)

    def test_bench_form_matches_planner_inputs(self):
        workflow = read_yaml('.github/workflows/bench.yml')
        inputs = workflow['on']['workflow_dispatch']['inputs']
        self.assertEqual(set(inputs), bench_ci.INPUTS)
        self.assertEqual([name for name in inputs if inputs[name]['type'] == 'boolean'],
                         [*bench_ci.PLATFORMS, 'quick'])
        self.assertEqual([name for name in bench_ci.PLATFORMS if inputs[name].get('default') == 'true'],
                         ['x86_64-linux'])
        self.assertEqual(workflow['env']['DISPATCH_INPUTS'], '${{ toJSON(inputs) }}')
        self.assertEqual(workflow['jobs']['plan']['outputs']['request'], '${{ steps.plan.outputs.request }}')
        for job, label in (('cross-build', 'Prepare ${{ matrix.platform }} / ${{ matrix.family }}'),
                           ('bench', 'Measure ${{ matrix.name }} / ${{ matrix.family }}')):
            with self.subTest(job=job):
                self.assertEqual(workflow['jobs'][job]['name'], label)
                self.assertEqual(workflow['jobs'][job]['env']['FAMILY'], '${{ matrix.family }}')
                # Enter-VsDevShell keeps only the first line of toJSON's multi-line request.
                self.assertEqual(workflow['jobs'][job]['env']['DISPATCH_INPUTS'], '${{ needs.plan.outputs.request }}')
                self.assertEqual(workflow['jobs'][job]['timeout-minutes'], '${{ matrix.timeout }}')
                # RunsOn ignores max-parallel when it starts hosts; the planner's job count bounds them.
                self.assertNotIn('max-parallel', workflow['jobs'][job]['strategy'])
                runs = [step['run'] for step in workflow['jobs'][job]['steps'] if 'scripts/bench/ci.py' in step.get('run', '')]
                self.assertTrue(runs)
                # Every family command names its family; evidence packing names only its archive.
                self.assertTrue(all('$FAMILY' in run or '$env:FAMILY' in run or 'ci.py evidence' in run for run in runs))
                self.assertTrue(all('${{' not in run for run in runs))

    def test_bench_scorecard_reads_only_this_attempts_measurements(self):
        jobs = read_yaml('.github/workflows/bench.yml')['jobs']
        score = jobs['score']
        self.assertEqual(score['needs'], ['plan', 'bench'])
        self.assertEqual(score['env']['DISPATCH_INPUTS'], '${{ needs.plan.outputs.request }}')
        # RunsOn starts one host per label, so no two jobs may share one; hosted runners have no such host.
        labels = [job['runs-on'] for job in jobs.values() if str(job.get('runs-on', '')).startswith('runs-on=')]
        self.assertEqual(len(labels), len(set(labels)))
        download, = [step for step in score['steps'] if 'download-artifact' in step.get('uses', '')]
        self.assertEqual(download['with']['pattern'], 'bench-*-${{ github.run_id }}-${{ github.run_attempt }}.tar.gz')
        run, = [step['run'] for step in score['steps'] if 'scripts/bench/ci.py score' in step.get('run', '')]
        self.assertIn(download['with']['path'], run)
        self.assertIn('$GITHUB_STEP_SUMMARY', run)

    def test_bench_rescore_validates_source_and_starts_no_measurement_plan(self):
        jobs = read_yaml('.github/workflows/bench.yml')['jobs']
        self.assertEqual(jobs['plan']['if'], "inputs.rescore == ''")
        rescore = jobs['rescore']
        self.assertEqual(rescore['if'], "inputs.rescore != ''")
        self.assertEqual(rescore['permissions'], {'contents': 'read', 'actions': 'read'})
        source, = [step for step in rescore['steps'] if step.get('id') == 'source']
        download, = [step for step in rescore['steps'] if 'download-artifact' in step.get('uses', '')]
        self.assertLess(rescore['steps'].index(source), rescore['steps'].index(download))
        self.assertIn('ci.py rescore-source', source['run'])
        self.assertEqual(download['with']['run-id'], '${{ steps.source.outputs.run }}')
        self.assertEqual(download['with']['pattern'],
                         'bench-*-${{ steps.source.outputs.run }}-${{ steps.source.outputs.attempt }}.tar.gz')
        self.assertFalse(any('ci.py run ' in step.get('run', '') or 'ci.py measure ' in step.get('run', '')
                             for step in rescore['steps']))

    def test_bench_evidence_is_one_raw_archive_per_job(self):
        jobs = read_yaml('.github/workflows/bench.yml')['jobs']
        bench = jobs['bench']
        self.assertEqual(bench['env']['EVIDENCE'],
                         'bench-${{ matrix.name }}-${{ matrix.family }}-${{ github.run_id }}-${{ github.run_attempt }}.tar.gz')
        steps = bench['steps']
        packs = [step for step in steps if 'scripts/bench/ci.py evidence target/bench' in step.get('run', '')]
        upload, = [step for step in steps if step.get('name') == 'Retain benchmark evidence']
        # Both operating systems pack after any outcome, before the upload; zipped uploads crashed on RISC-V.
        self.assertEqual(len(packs), 2)
        self.assertTrue(all(step['if'].startswith('${{ always() && runner.os ==') for step in packs))
        self.assertTrue(all(steps.index(step) < steps.index(upload) for step in packs))
        self.assertEqual(upload['if'], '${{ always() }}')
        self.assertEqual(upload['with'], {'path': 'target/${{ env.EVIDENCE }}', 'archive': 'false',
                                          'if-no-files-found': 'warn', 'retention-days': '30'})
        windows, = [step for step in steps if step.get('name') == 'Install tooling and measure (Windows)']
        self.assertIn('$env:GITHUB_PATH', windows['run'])
        # The archive omits the transferred binaries that the preparation artifact keeps for as long.
        preparation, = [step for step in jobs['cross-build']['steps']
                        if step.get('name') == 'Retain benchmark preparation evidence']
        self.assertEqual(preparation['with']['path'], 'target/bench/preparation/')
        self.assertEqual(preparation['with']['retention-days'], upload['with']['retention-days'])

    def test_largest_bench_run_fits_its_vcpu_budget_with_one_label_per_job(self):
        # The two RunsOn stacks share the Ohio account. Reserve 15 x 16 Spot vCPUs for preparation
        # and 25 x 8 On-Demand vCPUs for measurement. Other workflows use the remaining capacity.
        budget = {'spot': 240, 'on-demand': 200}
        runners = read_yaml('.github/runs-on.yml')['runners']
        jobs = read_yaml('.github/workflows/bench.yml')['jobs']
        benches = bench_ci.load_catalog()['benches']
        # Every Criterion target that CI can run, on every platform.
        names = [name for name, bench in benches.items() if 'family' in bench and 'external' not in bench]
        inputs = {'benchmarks': ','.join(names), **{name: True for name in bench_ci.PLATFORMS}}
        measurements, builds, _ = bench_ci.plan(inputs, '42')
        for job, rows in (('cross-build', builds['include']), ('bench', measurements['include'])):
            with self.subTest(job=job):
                labels = [re.sub(r'\$\{\{ (?:github\.run_id|matrix\.(\w+)) \}\}',
                                 lambda match: row[match[1]] if match[1] else '42', jobs[job]['runs-on'])
                          for row in rows]
                hosted = [label for label in labels if label.startswith('runs-on=')]
                self.assertTrue(hosted)
                # RunsOn starts a host for every queued job, and a shared label lets one job take another's host.
                self.assertEqual(len(hosted), len(set(hosted)))
                demand = dict.fromkeys(budget, 0)
                for label in hosted:
                    runner = runners[re.fullmatch(r'runs-on=[^/]+/runner=([^/]+)/env=production', label)[1]]
                    demand['on-demand' if runner['spot'] == 'false' else 'spot'] += int(runner['cpu'])
                for pool, vcpus in demand.items():
                    self.assertLessEqual(vcpus, budget[pool], pool)

    def test_every_release_aws_runner_is_explicitly_on_demand(self):
        runners = yaml.safe_load((ROOT / '.github/runs-on.yml').read_text())['runners']
        release = read_yaml('.github/workflows/qualify.yml')
        # Execute CT's production planner: its matrix is not written in workflow YAML.
        subprocess.run([sys.executable, str(ROOT / 'scripts/ct/ci.py'), 'plan'], check=True,
                       env={**self.env, 'INPUT_ARCHITECTURES': release['jobs']['ct']['with']['architectures'],
                            'DIAGNOSTIC_CASE': '', 'REQUIRE_RISCV': 'true', 'GITHUB_RUN_ID': '42'}, capture_output=True, text=True)
        outputs = dict(line.split('=', 1) for line in self.output.read_text().splitlines())
        ct_rows = json.loads(outputs['matrix'])['include']
        # RISC-V is dispatched by CI and CT rather than called as a reusable workflow.
        pending = ['.github/workflows/release.yml', '.github/workflows/qualify.yml', '.github/workflows/riscv.yml']
        visited, labels = set(), set()
        while pending:
            path = pending.pop()
            if path in visited:
                continue
            visited.add(path)
            for name, job in read_yaml(path)['jobs'].items():
                if 'uses' in job:
                    self.assertTrue(job['uses'].startswith('./.github/workflows/'), job['uses'])
                    pending.append(job['uses'].removeprefix('./'))
                    continue
                label = job['runs-on']
                if path == '.github/workflows/fuzz.yml':
                    # Miri, and one fuzz profile for each architecture of the release campaign.
                    self.assertIn("matrix.task == 'miri' && 'miri' || format('fuzz-{0}', matrix.platform)", label)
                    labels.update(f'runs-on=fuzz/runner={profile}/env=production'
                                  for profile in ('miri', 'fuzz-x86_64-linux', 'fuzz-aarch64-linux'))
                    continue
                if label == '${{ matrix.runner }}':
                    matrix = job['strategy']['matrix']
                    if isinstance(matrix, dict):
                        rows = matrix['include']
                    else:
                        self.assertEqual((path, name), ('.github/workflows/ct.yml', 'ct'))
                        rows = ct_rows
                    labels.update(row['runner'] for row in rows)
                else:
                    labels.add(label)
        native_labels = {'ubuntu-24.04', 'windows-11-arm', *(runner for runner, _ in PLATFORMS.values()
                                                           if not runner.startswith('measure-'))}
        profiles = set()
        for label in labels:
            if label in native_labels:
                continue
            match = re.fullmatch(r'runs-on=[^/]+/runner=([^/]+)/env=production', label)
            self.assertIsNotNone(match, f'Unresolved or overridden Release runner: {label}')
            profiles.add(match[1])
        self.assertTrue(profiles)
        for profile in sorted(profiles):
            with self.subTest(profile=profile):
                self.assertIs(runners[profile].get('spot'), False,
                              f'Release runner {profile} must explicitly disable Spot')

    def test_ct_preparation_failure_keeps_diagnostics_out_of_transfer(self):
        jobs = read_yaml('.github/workflows/ct.yml')['jobs']
        steps = jobs['cross-build']['steps']
        prepare, = [step for step in steps if 'just ct-full --target' in step.get('run', '')]
        failure, = [step for step in steps if step.get('name') == 'Retain failed CT preparation evidence']
        self.assertLess(steps.index(prepare), steps.index(failure))
        self.assertEqual(failure['if'], 'failure()')
        self.assertNotIn('continue-on-error', prepare)
        self.assertEqual(failure['with']['path'], 'target/ct/${{ matrix.target }}/release/')
        self.assertEqual(failure['with']['name'],
                         '${{ matrix.target }}-ct-preparation-failure-${{ github.run_attempt }}')
        download, = [step for step in jobs['ct']['steps']
                     if step.get('uses', '').startswith('actions/download-artifact@')]
        self.assertNotEqual(failure['with']['name'], download['with']['name'])
        transfer, = [step for step in steps if step.get('uses') == ACTION + 'upload']
        self.assertNotIn('if', transfer)  # Failed preparation cannot produce a qualified transfer.

    def test_riscv_executes_its_callers_artifacts_in_a_dispatched_run_releases_require(self):
        child = read_yaml('.github/workflows/riscv.yml')
        execute = child['jobs']['execute']
        self.assertEqual(child['env']['TARGET'], 'riscv64gc-unknown-linux-gnu')
        self.assertEqual(execute['runs-on'], 'ubuntu-24.04-riscv')
        # Run 38501560929 failed to start: a dispatched '120' is not a number.
        self.assertEqual(child['on']['workflow_dispatch']['inputs']['timeout_minutes']['type'], 'string')
        self.assertEqual(execute['timeout-minutes'], '${{ fromJSON(inputs.timeout_minutes) }}')
        self.assertEqual(execute['permissions'], {'contents': 'read', 'actions': 'read'})
        self.assertEqual(execute['steps'][0]['with']['ref'], '${{ inputs.sha }}')
        download, = [step for step in execute['steps']
                     if step.get('uses', '').startswith('actions/download-artifact@')]
        self.assertEqual(download['with']['run-id'], '${{ inputs.run_id }}')
        # The names cross-build/upload gives the tests and CT bundles.
        self.assertEqual(download['with']['name'],
                         "${{ env.TARGET }}-${{ inputs.suite == 'ct' && 'ct-prepared' || 'tests' }}")
        ci_rows = read_yaml('.github/workflows/ci.yml')['jobs']['native']['strategy']['matrix']['include']
        self.assertNotIn('riscv64-linux', [row['platform'] for row in ci_rows])
        for filename, suite in (('ci', 'tests'), ('ct', 'ct')):
            with self.subTest(workflow=filename):
                workflow = read_yaml(f'.github/workflows/{filename}.yml')
                self.assertEqual(workflow['permissions'], {'contents': 'read'})
                # Only the dispatching job, which builds nothing, may change Actions state.
                writers = [name for name, job in workflow['jobs'].items()
                           if job.get('permissions', {}).get('actions') == 'write']
                self.assertEqual(writers, ['riscv64-linux'])
                proxy = workflow['jobs']['riscv64-linux']
                self.assertEqual(proxy['runs-on'], 'ubuntu-24.04')
                install, start, stop = proxy['steps'][1:]
                # The pinned uv runs the dispatcher; the token never reaches its installation.
                self.assertEqual(install['run'], 'scripts/tooling/uv.sh x86_64-linux >>"$GITHUB_PATH"')
                self.assertNotIn('env', install)
                self.assertIn('scripts/lib/dispatched_run.py run --workflow riscv.yml', start['run'])
                self.assertIn(f'--input suite={suite}', start['run'])
                self.assertEqual(start['env']['QUEUE_MINUTES'],
                                 "${{ inputs.require_riscv && '0' || '30' }}" if suite == 'tests' else '30')
                self.assertEqual(stop['if'], 'always()')
                self.assertIn('scripts/lib/dispatched_run.py cancel', stop['run'])
                self.assertEqual(workflow['on']['workflow_dispatch']['inputs']['require_riscv']['default'], 'false')
        ct = read_yaml('.github/workflows/qualify.yml')['jobs']['ct']
        self.assertEqual(ct['with']['require_riscv'], 'true')
        self.assertEqual(ct['permissions'], {'contents': 'read', 'actions': 'write'})


if __name__ == '__main__':
    unittest.main()
