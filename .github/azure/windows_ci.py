"""Run the Windows job in a disposable Azure deployment stack, or reap expired stacks."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import tempfile
import time


HERE = Path(__file__).resolve().parent
REGIONS = {'x64': 'eastus', 'arm64': 'westus3'}
OWNER = 'rscrypto-windows-ci'
RUN_NAME = re.compile(r'rscrypto-win-[1-9][0-9]*-[1-9][0-9]*')
SUBSCRIPTION = os.environ.get('AZURE_SUBSCRIPTION_ID', '')


def az(*args, output=False):
    command = ['az', *args, '--subscription', SUBSCRIPTION, '--only-show-errors', '-o', 'json' if output else 'none']
    result = subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE)
    return json.loads(result.stdout) if output else None


def runner_group(region):
    group = f'rg-dm-runners-rscrypto-{region}'
    if not az('group', 'exists', '-n', group, output=True):
        return None
    if az('group', 'show', '-n', group, '--query', 'tags.managedBy', output=True) != 'dev-machines-windows-ci':
        raise RuntimeError(f'{group} is not a dev-machines Windows CI resource group')
    return group


def owned(obj, name):
    tags = obj.get('tags') or {}
    return bool(RUN_NAME.fullmatch(name)) and tags.get('managedBy') == OWNER and tags.get('run') == name


def cleanup(group, name):
    # Only the stack owns the VM, NIC and IP. Its OS disk has deleteOption=Delete.
    stacks = az('stack', 'group', 'list', '-g', group, output=True)
    for stack in stacks:
        if stack['name'] == name:
            if not owned(stack, name):
                raise RuntimeError(f'Refusing to delete a stack with different ownership: {name}')
            az('stack', 'group', 'delete', '-g', group, '-n', name, '--action-on-unmanage', 'deleteResources', '--yes')
    # Azure can leave resources from a failed stack creation outside the stack.
    resources = az('resource', 'list', '-g', group, output=True)
    for kind, suffix in [('Microsoft.Compute/virtualMachines', ''), ('Microsoft.Network/networkInterfaces', '-nic'),
                         ('Microsoft.Network/publicIPAddresses', '-ip')]:
        for resource in resources:
            if resource['type'].lower() == kind.lower() and resource['name'] == name + suffix and owned(resource, name):
                az('resource', 'delete', '--ids', resource['id'])
    # Azure can detach the implicitly created OS disk after a partial deployment.
    disks = az('disk', 'list', '-g', group, '--query', '[].{name:name,id:id,managedBy:managedBy,tags:tags}', output=True)
    for disk in disks:
        if disk['name'] == name + '-os' and not disk['managedBy'] and owned(disk, name):
            az('disk', 'delete', '--ids', disk['id'], '--yes')
    pending = [r['name'] for r in az('resource', 'list', '-g', group, output=True)
               if owned(r, name) or (r['type'].lower() == 'microsoft.compute/disks' and r['name'] == name + '-os')]
    if pending:
        raise RuntimeError(f'Cleanup requires attention in {group}: {pending}')


def reap():
    for arch, region in REGIONS.items():
        if not os.environ.get(f'WINDOWS_{arch.upper()}_IMAGE_ID'):
            continue
        group = runner_group(region)
        if not group:
            continue
        resources = az('stack', 'group', 'list', '-g', group, output=True) + az('resource', 'list', '-g', group, output=True)
        names = set()
        for obj in resources:
            tags = obj.get('tags') or {}
            name = tags.get('run', '')
            if owned(obj, name) and int(tags['expiresAt']) <= time.time():
                names.add(name)
        for name in sorted(names):
            print(f'Removing expired {group}/{name}', flush=True)
            cleanup(group, name)


def secret_json(directory, name, data):
    # The caller owns the 0700 temporary directory. Azure receives only a path on argv.
    path = directory / name
    path.write_text(json.dumps(data), encoding='utf-8')
    path.chmod(0o600)
    return '@' + str(path)


def run(arch):
    region = REGIONS[arch]
    group = runner_group(region)
    if not group:
        raise RuntimeError(f'Run dev-machine azure-ci-setup for {region} first')
    if arch == 'arm64' and os.environ.get('WINDOWS_CLIENT_LICENSE') != 'true':
        raise RuntimeError('Confirm Windows client hosting rights before selecting ARM64')
    image = os.environ.get(f'WINDOWS_{arch.upper()}_IMAGE_ID', '')
    prefix = (f'/subscriptions/{SUBSCRIPTION}/resourceGroups/rg-dm-images-{region}/providers/Microsoft.Compute/'
              f'galleries/DevMachines/images/rscrypto-windows-{arch}/versions/')
    if not re.fullmatch(re.escape(prefix) + r'[0-9]+\.[0-9]+\.[0-9]+', image, re.IGNORECASE):
        raise ValueError(f'Select an exact {arch} version from the dedicated CI gallery')
    cache_identity = os.environ.get(f'WINDOWS_{arch.upper()}_CACHE_IDENTITY', '')
    cache_hash = hashlib.sha256(f'{SUBSCRIPTION}/{region}/rscrypto'.encode()).hexdigest()[:16]
    expected_identity = (f'/subscriptions/{SUBSCRIPTION}/resourceGroups/rg-dm-cache-{region}/providers/'
                         f'Microsoft.ManagedIdentity/userAssignedIdentities/cache-{cache_hash}-{arch}')
    if cache_identity.lower() != expected_identity.lower():
        raise ValueError('Connect the repository cache identity before launching a Windows VM')
    head = os.environ['GITHUB_SHA']
    revision = os.environ.get('WINDOWS_TEST_SHA') or head
    name = f"rscrypto-win-{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    if not RUN_NAME.fullmatch(name) or not re.fullmatch('[0-9a-f]{40}', revision):
        raise ValueError('Invalid GitHub run identity')
    if revision != head:
        ancestry = subprocess.check_output(['gh', 'api', f'repos/loadingalias/rscrypto/compare/{revision}...{head}',
                                            '--jq', '.status'], text=True).strip()
        if ancestry not in {'ahead', 'identical'}:
            raise ValueError('The requested test revision is not on the dispatched main branch')
    tags = {'managedBy': OWNER, 'run': name, 'expiresAt': str(int(time.time()) + 9000)}
    password = secrets.token_urlsafe(32) + 'aA1!'
    params = {'name': name, 'computerName': 'ci' + hashlib.sha256(name.encode()).hexdigest()[:13],
              'arch': arch, 'imageId': image, 'cacheIdentityId': cache_identity, 'password': password, 'tags': tags}
    url = (f'/subscriptions/{SUBSCRIPTION}/resourceGroups/{group}/providers/Microsoft.Compute/virtualMachines/'
           f'{name}/runCommands/ci?api-version=2024-11-01')
    body = {'location': region, 'properties': {
        'source': {'script': (HERE / 'windows-task.ps1').read_text()},
        'parameters': [{'name': 'Revision', 'value': revision},
                       {'name': 'Platform', 'value': 'aarch64-win' if arch == 'arm64' else 'x86_64-win'},
                       {'name': 'CacheMode', 'value': 'warm' if os.environ.get('VERIFY_WARM') == 'true' else 'populate'},
                       {'name': 'JobProgram', 'value': base64.b64encode((HERE / 'windows-job.ps1').read_bytes()).decode('ascii')}],
        'protectedParameters': [{'name': 'JobPassword', 'value': secrets.token_hex(24) + 'aA1!'}],
        'timeoutInSeconds': 4500, 'asyncExecution': True}}
    started = time.monotonic()
    print(f'{revision} on {image}', flush=True)
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        try:
            az('stack', 'group', 'create', '-g', group, '-n', name, '--deny-settings-mode', 'none',
               '--action-on-unmanage', 'deleteResources', '--template-file', str(HERE / 'windows-vm.json'), '--yes',
               '--tags', *(f'{k}={v}' for k, v in tags.items()),
               '--parameters', secret_json(directory, 'vm.json', {k: {'value': v} for k, v in params.items()}))
            ready = time.monotonic()
            print(f'VM provisioned in {ready - started:.0f}s', flush=True)
            disk_id = f'/subscriptions/{SUBSCRIPTION}/resourceGroups/{group}/providers/Microsoft.Compute/disks/{name}-os'
            az('tag', 'update', '--resource-id', disk_id, '--operation', 'Merge',
               '--tags', *(f'{k}={v}' for k, v in tags.items()))
            az('rest', '--method', 'put', '--url', url, '--body', secret_json(directory, 'command.json', body))
            while time.monotonic() - ready < 4800:
                props = az('rest', '--method', 'get', '--url', url + '&$expand=instanceView',
                           '--query', 'properties', output=True)
                view = props.get('instanceView') or {}
                state = (view.get('executionState') or '').lower()
                if state in {'succeeded', 'failed', 'timedout', 'canceled', 'cancelled'} or props.get('provisioningState') == 'Failed':
                    # The API returns the tail of stdout and stderr. Keep guest text out of Actions command parsing.
                    token = secrets.token_hex(24)
                    print(f'::stop-commands::{token}', flush=True)
                    print(view.get('output') or '', view.get('error') or '', view.get('executionMessage') or '', sep='\n', flush=True)
                    print(f'::{token}::', flush=True)
                    print(f'Guest {state}, exit={view.get("exitCode")}, {time.monotonic() - ready:.0f}s', flush=True)
                    if state != 'succeeded' or view.get('exitCode') != 0:
                        raise RuntimeError('Windows CI failed')
                    return
                time.sleep(15)
            raise TimeoutError('Windows CI exceeded its execution deadline')
        finally:
            cleanup(group, name)
            print(f'VM and network resources removed after {time.monotonic() - started:.0f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['x64', 'arm64', 'reap'])
    action = parser.parse_args().action
    if not re.fullmatch(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', SUBSCRIPTION):
        raise SystemExit('Set AZURE_SUBSCRIPTION_ID to the dedicated CI subscription')
    if action == 'reap':
        reap()
    else:
        run(action)
