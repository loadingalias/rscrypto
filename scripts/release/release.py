#!/usr/bin/env -S uv run python
"""Qualify one main commit, then verify its retained evidence before publication."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/check'))
sys.path.insert(0, str(ROOT / 'scripts/lib'))
from qualified import MACOS_CONTEXT, compiler, macos_description
from ci_platforms import PLATFORMS, RISCV_CT_SHARDS, ct_lane, ct_target
from cross_build import TARGETS

REPO = 'loadingalias/rscrypto'
CRATES = {'rscrypto': 'Cargo.toml', 'rscrypto-rustls': 'rscrypto-rustls/Cargo.toml'}


def run(*command):
    return subprocess.check_output(command, cwd=ROOT, text=True).strip()


def github(path):
    endpoint = f'repos/{REPO}{path}'
    if not os.environ.get('GITHUB_ACTIONS'):
        return json.loads(run('gh', 'api', endpoint))
    request = urllib.request.Request(
        f'https://api.github.com/{endpoint}',
        headers={'Authorization': f'Bearer {os.environ["GH_TOKEN"]}', 'Accept': 'application/vnd.github+json'})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def pages(path, key=None):
    page = 1
    while True:
        response = github(f'{path}?per_page=100&page={page}')
        batch = response[key] if key else response
        yield from batch
        if len(batch) < 100:
            return
        page += 1


def candidate():
    sha = run('git', 'rev-parse', 'HEAD')
    if os.environ.get('GITHUB_ACTIONS'):
        if os.environ['GITHUB_REPOSITORY'] != REPO or os.environ['GITHUB_REF'] != 'refs/heads/main':
            raise ValueError('Release must be dispatched on main')
        if sha != os.environ['GITHUB_SHA'] or sha != (os.environ.get('EXPECTED_SOURCE') or sha):
            raise ValueError('Checkout differs from the requested commit')
    elif run('git', 'branch', '--show-current') != 'main':
        raise ValueError('Release requires main')
    if run('git', 'status', '--porcelain'):
        raise ValueError('Release checkout has changes')
    if github('/git/ref/heads/main')['object']['sha'] != sha:
        raise ValueError('Release requires the current tip of origin/main')
    return sha


def release_source(head):
    """A pushed release can reuse only its single parent's qualification.

    Check the tags and version-only projection before allowing any reuse. A release
    trailer on a commit with changed code, tooling or dependencies grants nothing.
    """
    trailer = run('git', 'log', '-1', '--format=%(trailers:key=Rail-Release-Crates,valueonly)', head)
    tags = set(run('git', 'tag', '--points-at', head, '--list', 'v[0-9]*', 'rscrypto-rustls-v[0-9]*').splitlines())
    if not trailer and not tags:
        return head
    versions = {}
    for entry in trailer.split():
        name, _, version = entry.partition('@')
        if name not in CRATES or name in versions or not re.fullmatch(r'\d+\.\d+\.\d+', version):
            raise ValueError('Invalid release trailer')
        versions[name] = version
    expected = {('v' if name == 'rscrypto' else 'rscrypto-rustls-v') + v for name, v in versions.items()}
    if not expected or tags != expected:
        raise ValueError('Release tags differ from the release trailer')
    parents = run('git', 'log', '-1', '--format=%P', head).split()
    if len(parents) != 1:
        raise ValueError('A release commit must have one parent')
    source = parents[0]
    for path in run('git', 'diff', '--no-renames', '--name-only', source, head).splitlines():
        if path.startswith('.changes/') or path in ('CHANGELOG.md', 'rscrypto-rustls/CHANGELOG.md'):
            continue
        if path not in (*CRATES.values(), 'Cargo.lock', 'fuzz/Cargo.lock', 'tools/Cargo.lock'):
            raise ValueError(f'Unexpected release change in {path}')
        before = tomllib.loads(run('git', 'show', f'{source}:{path}'))
        after = tomllib.loads(run('git', 'show', f'{head}:{path}'))
        if path.endswith('.lock'):
            for package in before['package']:
                if package['name'] in versions and 'source' not in package:
                    package['version'] = versions[package['name']]
        else:
            package = before['package']
            if package['name'] in versions:
                package['version'] = versions[package['name']]
            if path == CRATES['rscrypto-rustls'] and 'rscrypto' in versions:
                before['dependencies']['rscrypto']['version'] = versions['rscrypto']
        if before != after:
            raise ValueError(f'Unexpected release change in {path}')
    for name, version in versions.items():
        if tomllib.loads((ROOT / CRATES[name]).read_text())['package']['version'] != version:
            raise ValueError(f'Release version mismatch for {name}')
    return source


def require_macos(sha):
    expected = macos_description(run('git', 'rev-parse', f'{sha}^{{tree}}'), compiler())
    # GitHub returns newest statuses first. Never fall back to an older success.
    for status in pages(f'/commits/{sha}/statuses'):
        if status['context'].casefold() == MACOS_CONTEXT.casefold():
            if status['state'] != 'success' or status['description'] != expected:
                raise ValueError('The latest Mac qualification did not pass for this tree and compiler')
            return
    raise ValueError('Missing Mac qualification. Run just qualify-macos on the physical Mac and wait for its status')


def latest(sha, workflow, event):
    runs = github(f'/actions/workflows/{workflow}/runs?branch=main&event={event}&head_sha={sha}&per_page=1')
    if not runs['workflow_runs']:
        return None
    row = runs['workflow_runs'][0]
    if (row['head_sha'] != sha or row['head_branch'] != 'main' or row['event'] != event
            or row['head_repository']['full_name'] != REPO or row['path'] != '.github/workflows/' + workflow):
        raise ValueError(f'Wrong source or workflow for {workflow}')
    return row


def passed(row):
    return row and row['status'] == 'completed' and row['conclusion'] == 'success'


def require_qualification(sha):
    row = latest(sha, 'qualify.yml', 'workflow_dispatch')
    if not row:
        raise ValueError(f'No release qualification for {sha}. Run just qualify-release')
    if not passed(row):
        raise ValueError(f'Qualification {row["id"]} is {row["conclusion"] or row["status"]}. '
                         'For a failed run, rerun only its failed jobs')
    # The workflow has no selectors. Require every measurement, including all
    # four RISC-V jobs, even if GitHub considers a skipped workflow successful.
    jobs = {'ct / verdict', 'fuzz / fuzz (x86_64-linux)', 'fuzz / fuzz (aarch64-linux)', 'fuzz / miri (x86_64-linux)'}
    artifacts = {'fuzz-x86_64-linux', 'fuzz-aarch64-linux'}
    for target in TARGETS:
        jobs.add(f'ct / Prepare {target} CT')
        artifacts.add(f'{target}-ct-prepared')
    for platform in PLATFORMS:
        for shard in (RISCV_CT_SHARDS if platform == 'riscv64-linux' else ('',)):
            lane = ct_lane(platform, shard)
            jobs.add(f'ct / {lane} evidence (full)')
            cross = ct_target(platform) in TARGETS
            artifacts.add(f'ct-{lane}-reports.json' if cross else f'ct-{lane}-reports')
            artifacts.add(f'ct-{lane}-measurements.tar.gz' if cross else f'ct-{lane}-full.tar.gz')
    base = f'/actions/runs/{row["id"]}'
    for job in pages(base + f'/attempts/{row["run_attempt"]}/jobs', 'jobs'):
        if passed(job) and job['head_sha'] == sha and job['run_attempt'] == row['run_attempt']:
            jobs.discard(job['name'])
    if jobs:
        raise ValueError(f'Qualification lacks successful jobs: {sorted(jobs)}')
    for artifact in pages(base + '/artifacts', 'artifacts'):
        owner = artifact['workflow_run']
        if owner['id'] == row['id'] and owner['head_sha'] == sha and not artifact['expired'] and artifact['size_in_bytes'] > 0:
            artifacts.discard(artifact['name'])
    if artifacts:
        raise ValueError(f'Qualification lacks retained evidence: {sorted(artifacts)}')
    return row['id']


def require_ci(sha):
    ci = latest(sha, 'ci.yml', 'push')
    if not passed(ci):
        raise ValueError('The latest push CI on the release source must pass')
    # CI can skip an unavailable runner. Require its actual child workflow.
    own = f'/actions/runs/{os.environ.get("GITHUB_RUN_ID")}/'
    riscv = False
    for check in pages(f'/commits/{sha}/check-runs', 'check_runs'):
        url = check.get('details_url') or ''
        if own in url:
            continue
        if check['status'] != 'completed':
            raise ValueError(f'Pending check: {check["name"]}. Wait for it before publishing')
        if check['name'] == 'riscv64-linux (tests)' and passed(check):
            match = re.search(r'/actions/runs/(\d+)/job/', url)
            if match:
                child = github('/actions/runs/' + match[1])
                if (passed(child) and child['head_sha'] == sha and child['path'] == '.github/workflows/riscv.yml'
                        and child['event'] == 'workflow_dispatch' and child['head_branch'] == 'main'
                        and child['head_repository']['full_name'] == REPO
                        and child['display_title'].split() == ['RISC-V', 'tests', 'for', 'run', str(ci['id'])]):
                    riscv = True
    if not riscv:
        raise ValueError('Missing RISC-V tests. Rerun the riscv64-linux job of the push CI')


def dispatch(workflow, head, *args):
    subprocess.run(['gh', 'workflow', 'run', workflow, '--repo', REPO, '--ref', 'main',
                    '-f', f'source={head}', *args], cwd=ROOT, check=True)


def main():
    match sys.argv[1:]:
        case ['preflight'] | ['qualify'] | ['preview' | 'publish', _]:
            operation = sys.argv[1]
        case _:
            raise ValueError('usage: release.py preflight | qualify | preview BUMP | publish BUMP')
    head = candidate()
    source = release_source(head)
    if operation == 'qualify':
        if source != head:
            raise ValueError('This commit already has release tags. Use just release to resume')
        existing = latest(head, 'qualify.yml', 'workflow_dispatch')
        if existing:
            print(f'Qualification already exists: {existing["html_url"]} ({existing["conclusion"] or existing["status"]})')
            return
        dispatch('qualify.yml', head)
        return

    # Cargo Rail 0.32.0 can try to publish during a dry run after the atomic tag push.
    if operation == 'preview' or os.environ.get('PREVIEW') == 'true':
        if source != head:
            raise ValueError('Cannot preview a tagged release. Use just release to finish publication')
        if operation == 'preview':
            result = subprocess.run(['cargo', 'rail', 'release', *CRATES, '--bump', sys.argv[2], '--dry-run'], cwd=ROOT)
            if result.returncode not in (0, 1):
                raise SystemExit(result.returncode)
            return

    require_macos(source)
    qualification = require_qualification(source)
    require_ci(source)
    print(f'Release source {source} passed Mac qualification, push CI with RISC-V and qualification {qualification}')
    if operation == 'publish':
        dispatch('release.yml', head, '-f', f'bump={sys.argv[2]}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, subprocess.CalledProcessError, urllib.error.URLError) as error:
        raise SystemExit(f'Release failed: {error}') from error
