#!/usr/bin/env -S uv run python
"""Read the tooling catalog and install its verified, platform-specific archives."""
from __future__ import annotations

import hashlib
import json
import re
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / '.config/tooling.toml'
NATIVE_SOURCE_PLATFORMS = ('riscv64-linux', 's390x-linux', 'powerpc64le-linux')
PROFILING_PLATFORMS = ('aarch64-linux', 'x86_64-linux')
PLATFORMS = (*PROFILING_PLATFORMS, 'aarch64-win', 'x86_64-win', *NATIVE_SOURCE_PLATFORMS)
# The Apple Silicon workstation pins only the uv that runs Python and the zig that cross-links review binaries.
MACOS = 'aarch64-macos'
# Pinned downloads retry transient server and network failures, waiting 2 s and doubling up to 32 s,
# so an intermittent upstream outage gets about a minute before the job fails.
DOWNLOAD_ATTEMPTS = 6


def read(path=CATALOG):
    with Path(path).open('rb') as stream:
        return tomllib.load(stream)


def rust_channel():
    return read(ROOT / 'rust-toolchain.toml')['toolchain']['channel']


def transient(error):
    """Whether a failed download may succeed later: an HTTP 5xx, another URL error, or a timeout."""
    if isinstance(error, urllib.error.HTTPError):
        return error.code >= 500
    return isinstance(error, (urllib.error.URLError, TimeoutError))


def download(url, destination, checksum):
    if not url.startswith('https://') or len(checksum) != 64:
        raise ValueError(f'invalid pinned download: {url}')
    request = urllib.request.Request(url, headers={'User-Agent': 'rscrypto-tooling'})
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=120) as response, Path(destination).open('wb') as output:
                if not response.url.startswith('https://'):
                    raise ValueError('download redirected away from HTTPS')
                digest = hashlib.sha256()
                while block := response.read(1024 * 1024):
                    digest.update(block)
                    output.write(block)
            break
        except OSError as error:
            # No partial file or open error response survives a failed attempt.
            Path(destination).unlink(missing_ok=True)
            if isinstance(error, urllib.error.HTTPError):
                error.close()
            if attempt == DOWNLOAD_ATTEMPTS or not transient(error):
                raise OSError(f'download failed after {attempt} attempt(s): {url}: {error}') from error
            print(f'tooling: {url}: {error}; retrying ({attempt}/{DOWNLOAD_ATTEMPTS})', file=sys.stderr)
            time.sleep(2**attempt)
    if digest.hexdigest() != checksum.lower():
        Path(destination).unlink()
        raise ValueError(f'checksum mismatch: {url}')


def unpack(archive, destination):
    destination = Path(destination)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                resolved = (destination / member.filename).resolve()
                if not resolved.is_relative_to(destination.resolve()):
                    raise ValueError(f'archive path escapes destination: {member.filename}')
            bundle.extractall(destination)
            if os.name != 'nt':
                for member in bundle.infolist():
                    mode = (member.external_attr >> 16) & 0o777
                    if mode and not member.is_dir():
                        (destination / member.filename).chmod(mode)
    else:
        with tarfile.open(archive) as bundle:
            bundle.extractall(destination, filter='data')


def install_archive(name, asset, prefix):
    """Keep complete tool distributions; their adjacent libraries are required."""
    prefix = Path(prefix)
    destination = prefix / name / asset['sha256'][:16]
    receipt = destination / '.rscrypto-installed'
    if not receipt.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
            stage = Path(temporary)
            archive = stage / 'download'
            download(asset['url'], archive, asset['sha256'])
            unpack(archive, stage / 'unpacked')
            contents = stage / 'unpacked'
            children = list(contents.iterdir())
            if len(children) == 1 and children[0].is_dir():
                contents = children[0]
            if destination.exists():
                shutil.rmtree(destination)
            shutil.move(str(contents), destination)
            receipt.write_text(asset['sha256'] + '\n')
    return destination


def version_report(name):
    """Return the first line that the tool selected by PATH prints for its version."""
    if name == 'ripgrep':
        command = ['rg', '--version']
    elif name.startswith('cargo-'):
        command = ['cargo', name.removeprefix('cargo-'), '--version']
    else:
        command = [name, '--version']
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return ''
    lines = (result.stdout or result.stderr).strip().splitlines()
    return lines[0] if result.returncode == 0 and lines else ''


def require(data, names):
    """Refuse installed tools whose reported version differs from the catalog pin."""
    errors = []
    for name in names:
        version = data['cargo'].get(name) or data['versions'][name]
        report = version_report(name)
        if not re.search(r'(?<![\d.])' + re.escape(version) + r'(?![\d.])', report):
            errors.append(f'{name} {version} is required by .config/tooling.toml; found {report or "no working executable"}.')
    if errors:
        raise ValueError('\n'.join(errors))


def validate(data):
    if not isinstance(data['ci-compat']['workers'], int) or data['ci-compat']['workers'] < 1:
        raise ValueError('ci-compat: workers must be a positive integer')
    if any(asset not in data['x86_64-linux']['assets'] for asset in data['ci-compat']['assets']):
        raise ValueError('ci-compat: missing pinned archive')
    if any(asset not in data['x86_64-linux']['assets'] for asset in data['ci-stack']['assets']):
        raise ValueError('ci-stack: missing pinned archive')
    if not data['ci-stack']['targets'] or any(not target.endswith('-unknown-linux-gnu') for target in data['ci-stack']['targets']):
        raise ValueError('ci-stack: targets must be Linux GNU targets')
    if set(data['ci-cross-build'].get('assets', [])) != set(data['ci-cross-build']['cargo']) \
            or any(asset not in data['x86_64-linux']['assets'] for asset in data['ci-cross-build']['assets']):
        raise ValueError('ci-cross-build: every Cargo tool requires a pinned archive')
    for profile, required in (('ci', {'just', 'cargo-nextest'}),
                              ('ci-cross-build', {'just', 'cargo-nextest'}),
                              ('ci-cross-run', set()),
                              ('ci-policy', {'cargo-deny', 'cargo-audit'}),
                              ('ci-compat', {'just', 'cargo-nextest'}),
                              ('ci-fuzz', {'just', 'cargo-fuzz'}),
                              ('ci-ct', {'just', 'cargo-nextest'}),
                              ('ci-miri', {'just'}),
                              ('ci-package', {'just'}),
                              ('ci-stack', {'just'}),
                              ('ci-bench', {'just'})):
        if set(data[profile]['cargo']) != required:
            raise ValueError(f'{profile}: incorrect CI tool set')
        if any(tool not in data['cargo'] for tool in data[profile]['cargo']):
            raise ValueError(f'{profile}: missing Cargo tool version')
    cross_run = data['ci-cross-run']
    if not re.fullmatch(r'[a-z0-9][a-z0-9+.-]*', cross_run.get('perf-package', '')):
        raise ValueError('ci-cross-run: invalid perf package')
    perf_source = cross_run.get('perf-source', {})
    if set(perf_source) != {'version', 'url', 'sha256', 'packages'} \
            or not re.fullmatch(r'\d+\.\d+\.\d+', perf_source.get('version', '')) \
            or not perf_source.get('url', '').startswith('https://cdn.kernel.org/') \
            or not re.fullmatch(r'[0-9a-f]{64}', perf_source.get('sha256', '')) \
            or not perf_source.get('packages') \
            or any(not re.fullmatch(r'[a-z0-9][a-z0-9+.-]*', package) for package in perf_source.get('packages', [])):
        raise ValueError('ci-cross-run: invalid pinned perf source')
    valgrind = data['ci-memcheck']['valgrind']
    if set(valgrind) != {'version', 'url', 'sha256', 'packages'} \
            or not re.fullmatch(r'\d+\.\d+\.\d+', valgrind['version']) \
            or valgrind['url'] != f'https://sourceware.org/pub/valgrind/valgrind-{valgrind["version"]}.tar.bz2' \
            or not re.fullmatch(r'[0-9a-f]{64}', valgrind['sha256']) \
            or any(not re.fullmatch(r'[a-z0-9][a-z0-9+.-]*', package) for package in valgrind['packages']):
        raise ValueError('ci-memcheck: invalid pinned Valgrind source')
    if not re.fullmatch(r'\d+\.\d+\.\d+\n', (ROOT / '.python-version').read_text()):
        raise ValueError('.python-version must hold one exact Python version')
    proof = data['ci-ct-proof']
    if not re.fullmatch(r'git\+https://github\.com/ocaml/opam-repository\.git#[0-9a-f]{40}', proof['opam-repository']):
        raise ValueError('ci-ct-proof: opam repository requires an exact commit')
    if not re.fullmatch(r'ocaml-base-compiler\.\d+\.\d+\.\d+', proof['compiler']):
        raise ValueError('ci-ct-proof: compiler requires an exact version')
    if len(proof['opam']) != 3 or any(not re.fullmatch(name + r'\.\d+\.\d+\.\d+', value)
            for name, value in zip(('binsec', 'bitwuzla', 'unisim_archisec'), proof['opam'])):
        raise ValueError('ci-ct-proof: engine, solver and decoder require exact versions')
    for platform in PLATFORMS:
        config = data[platform]
        if 'miri' in config['components']:
            raise ValueError(f'{platform}: Miri belongs to the ci-miri profile')
        required = {'cargo-nextest', 'just', 'ripgrep', 'cargo-audit', 'cargo-deny'}
        if not required <= set(config['cargo']):
            raise ValueError(f'{platform}: missing check/test/bench tools')
        for tool in config['cargo']:
            if tool not in data['cargo']:
                raise ValueError(f'{platform}: no version for {tool}')
        assets = config['assets']
        if 'rustup' not in assets:
            raise ValueError(f'{platform}: missing native rustup archive')
        # Every installer starts from the pinned uv archive, which provides Python.
        if f'/{data["versions"]["uv"]}/' not in assets.get('uv', {}).get('url', ''):
            raise ValueError(f'{platform}: the uv asset must be uv {data["versions"]["uv"]}')
        nextest = assets.get('cargo-nextest')
        pin = data['cargo']['cargo-nextest']
        if nextest and f'/cargo-nextest-{pin}/cargo-nextest-{pin}-{config["rust-host"]}.' not in nextest['url']:
            raise ValueError(f'{platform}: cargo-nextest archive must match pinned {pin}')
        if platform == 'x86_64-win' and 'nasm' not in assets:
            raise ValueError(f'{platform}: missing NASM for native dependency assembly')
        if platform == 'x86_64-win' and 'strawberry-perl' not in assets:
            raise ValueError(f'{platform}: missing native Perl for vendored OpenSSL builds')
        if platform not in NATIVE_SOURCE_PLATFORMS:
            required_archives = {'cargo-binstall', 'cmake', 'llvm'}
            if platform != 'aarch64-win':
                required_archives.add('cargo-rail')
            if not required_archives <= assets.keys():
                raise ValueError(f'{platform}: missing native tool archives')
        for name, asset in assets.items():
            if not asset['url'].startswith('https://') or not __import__('re').fullmatch('[0-9a-f]{64}', asset['sha256']):
                raise ValueError(f'{platform}: invalid {name} asset')
        profiling = {'samply', 'gungraun-runner'}
        packages = set(data['linux']['packages']) | set(config.get('packages', [])) if platform.endswith('-linux') else set()
        if platform in PROFILING_PLATFORMS:
            if not profiling <= set(config['cargo']) or not {'valgrind', 'linux-tools-generic'} <= packages:
                raise ValueError(f'{platform}: incomplete profiling tools')
        elif profiling & set(config['cargo']) or {'valgrind', 'linux-tools-generic'} & packages:
            raise ValueError(f'{platform}: profiling is not enabled')
        if platform in NATIVE_SOURCE_PLATFORMS and not {'cmake', 'clang', 'libclang-dev'} <= packages:
            raise ValueError(f'{platform}: missing native build prerequisites')
    assets = data[MACOS]['assets']
    if set(assets) != {'uv', 'zig'}:
        raise ValueError(f'{MACOS}: pins exactly uv and zig')
    for name, asset in assets.items():
        version = data['versions'][name]
        if not asset['url'].startswith('https://') or f'/{version}/' not in asset['url'] \
                or not re.fullmatch('[0-9a-f]{64}', asset['sha256']):
            raise ValueError(f'{MACOS}: the {name} asset must be a verified {name} {version}')


def main():
    data = read()
    command, *args = sys.argv[1:]
    if command == 'get':
        value = data
        for key in args:
            value = value[key]
        if isinstance(value, list):
            for item in value:
                print(item)
        elif isinstance(value, dict):
            print(json.dumps(value))
        else:
            print(value)
    elif command == 'json':
        print(json.dumps(data))
    elif command == 'rust-channel':
        print(rust_channel())
    elif command == 'require':
        require(data, args)
    elif command == 'validate':
        validate(data)
        print('Tooling catalog passed')
    elif command == 'install-archive':
        platform, name, prefix = args
        print(install_archive(name, data[platform]['assets'][name], prefix))
    elif command == 'install-archives':
        platform, prefix = args
        for name, asset in data[platform]['assets'].items():
            # The installers acquire rustup and uv before they read the catalog.
            if name in ('rustup', 'uv'):
                continue
            directory = install_archive(name, asset, prefix)
            print(f'{name}\t{directory}')
    elif command == 'download':
        platform, name, destination = args
        asset = data[platform]['assets'][name]
        download(asset['url'], destination, asset['sha256'])
    elif command == 'download-entry':
        section, name, destination = args
        asset = data[section][name]
        download(asset['url'], destination, asset['sha256'])
    else:
        raise ValueError(f'unknown catalog operation: {command}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError) as error:
        sys.exit(f'tooling: {error}')
