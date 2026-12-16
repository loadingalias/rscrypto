#!/usr/bin/env -S uv run python
"""Select native CT evidence lanes, and decide a run from their reports."""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
from ci_platforms import RISCV_CT_SHARDS, ct_lane, ct_target, platforms
from cross_build import TARGETS
from manifest import primitive_supports_physical_timing, replay_cases, required_dudect_cases
from provenance import load_toml


def main():
    if sys.argv[1:] == ['plan']:
        case_name = os.environ.get('DIAGNOSTIC_CASE', '')
        selected_primitives = []
        if case_name:
            ct = load_toml(Path(__file__).resolve().parents[2] / 'ct.toml')
            cases = {row['name']: row for row in ct['dudect_case']}
            primitives = {row['id']: row for row in ct['primitive']}
            selected_primitives = [primitives[cases[name]['primitive']]
                                   for name in replay_cases(cases, case_name)]
        matrix = platforms(os.environ['INPUT_ARCHITECTURES'], os.environ['GITHUB_RUN_ID'], runner_prefix='ct')
        builds = []
        for row in matrix['include']:
            row['timeout'] = 360
            target = ct_target(row['platform'])
            if case_name:
                if not row['platform'].endswith('-linux'):
                    raise ValueError('CT diagnostic cases run on Linux platforms')
                if any(not primitive_supports_physical_timing(primitive, target)
                       for primitive in selected_primitives):
                    raise ValueError(f'CT diagnostic case {case_name} does not support {target}')
                if target not in TARGETS:
                    # Native rows measure through ct-full; cross rows replay sealed archives.
                    row['diagnostic_cases'] = ' '.join(replay_cases(cases, case_name, target))
            if target in TARGETS:
                row['target'] = target
                builds.append({'target': target})
        # Only optional runs need a separate workflow to enforce the queue deadline.
        # Required shards stay in this matrix. GitHub can then rerun one failed job directly.
        riscv = None
        for row in matrix['include'].copy():
            if row['platform'] != 'riscv64-linux':
                continue
            matrix['include'].remove(row)
            shards = [''] if case_name else RISCV_CT_SHARDS
            if os.environ.get('REQUIRE_RISCV') == 'true':
                matrix['include'].extend(dict(row, shard=shard) for shard in shards)
            else:
                riscv = dict(row, shards=shards)
        for row in matrix['include']:
            row['lane'] = ct_lane(row['platform'], row.get('shard'))
        with Path(os.environ['GITHUB_OUTPUT']).open('a', encoding='utf-8') as output:
            output.write('matrix=' + json.dumps(matrix, separators=(',', ':')) + '\n')
            output.write('native=' + str(bool(matrix['include'])).lower() + '\n')
            output.write('riscv=' + (json.dumps(riscv, separators=(',', ':')) if riscv else '') + '\n')
            output.write('cross=' + str(bool(builds)).lower() + '\n')
            output.write('builds=' + json.dumps({'include': builds}, separators=(',', ':')) + '\n')
        return
    if sys.argv[1:2] == ['verdict'] and len(sys.argv) == 3:
        matrix = json.loads(os.environ['MATRIX'])
        status = verdict(Path(sys.argv[2]), matrix['include'], os.environ.get('RISCV_RESULT', ''), os.environ['GITHUB_SHA'])
        raise SystemExit(status)
    raise ValueError('usage: scripts/ct/ci.py plan | verdict DIRECTORY')


def verdict(directory, lanes, riscv_result, sha):
    """Check the exact reports for each matrix job, including both ARM64 targets."""
    rows = []
    shards = []
    for lane in lanes:
        name, platform = lane['lane'], lane['platform']
        targets = [ct_target(platform)]
        if platform == 'aarch64-linux':
            targets.append('aarch64-unknown-linux-musl')
        # A single matching artifact can download directly into the destination.
        if lane.get('target'):
            paths = [p for p in directory.rglob(f'ct-{name}-reports.json') if p.is_file()]
        else:
            root = directory if len(lanes) == 1 else directory / f'ct-{name}-reports'
            paths = list(root.rglob('ct-report.json'))
        reports = [json.loads(path.read_text()) for path in paths]
        if sorted(r['target'] for r in reports) != targets:
            rows.append((name, 'fail', f'expected one report per target: {targets}'))
            continue
        for report in reports:
            timing = report['dudect']
            complete = (report['kind'] == 'rscrypto.ct.full-report' and report['profile'] == 'release'
                        and report['git_commit'] == sha and report['git_dirty'] is False
                        and report['evidence_complete'] is True and bool(report['provenance_sha256'])
                        and timing['gate'] == 'required' and timing['smoke'] is False
                        and timing['filter'] is None and not timing['filter_tokens']
                        and timing['shard'] == lane.get('shard'))
            passed = complete and report['status'] == 'pass' and report['failure_count'] == 0
            rows.append((f"{name} ({report['target']})", 'pass' if passed else 'fail',
                         f"{report['failure_count']} failure(s), evidence complete and matched: {complete}"))
            if lane.get('shard'):
                shards.append(report)
    if shards:
        ct = load_toml(Path(__file__).resolve().parents[2] / 'ct.toml')
        expected = required_dudect_cases(ct, 'riscv64gc-unknown-linux-gnu')
        cases = [case for report in shards for case in report['dudect']['cases']]
        if (sorted(r['dudect']['shard'] or '' for r in shards) != list(RISCV_CT_SHARDS)
                or len({r['provenance_sha256'] for r in shards}) != 1
                or sorted(c['name'] for c in cases) != sorted(c['name'] for c in expected)
                or any(c['status'] != 'pass' for c in cases)):
            rows.append(('riscv64-linux', 'fail', 'required shards, shared build or timing coverage differ'))
    if riscv_result:
        # The RISC-V run reports through its dispatching job; skipped means no runner started it.
        rows.append(('riscv64-linux', {'success': 'pass', 'skipped': 'skipped'}.get(riscv_result, 'fail'),
                     f'dispatched run: {riscv_result}'))
    table = ['| Platform | Verdict | Detail |', '| --- | --- | --- |', *(f'| {a} | {b} | {c} |' for a, b, c in rows)]
    print('\n'.join(table))
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with Path(os.environ['GITHUB_STEP_SUMMARY']).open('a', encoding='utf-8') as summary:
            summary.write('## Constant-time verdict\n\n' + '\n'.join(table) + '\n')
    return 0 if rows and all(state in ('pass', 'skipped') for _, state, _ in rows) else 1


if __name__ == '__main__':
    main()
