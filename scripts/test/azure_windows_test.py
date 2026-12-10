"""A successful ARM deployment can still contain a failed Windows test."""
import importlib.util
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

FILE = Path(__file__).resolve().parents[2] / '.github/azure/windows_ci.py'
spec = importlib.util.spec_from_file_location('windows_ci', FILE)
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


class AzureWindows(unittest.TestCase):
    subscription = '11111111-1111-1111-1111-111111111111'
    image = (f'/subscriptions/{subscription}/resourceGroups/rg-dm-images-eastus/providers/Microsoft.Compute/'
             'galleries/DevMachines/images/rscrypto-windows-x64/versions/1.2.3')
    cache_identity = (f'/subscriptions/{subscription}/resourceGroups/rg-dm-cache-eastus/providers/'
                      'Microsoft.ManagedIdentity/userAssignedIdentities/cache-3346920957f1d042-x64')

    def test_guest_failure_fails_the_run_and_deletes_only_its_stack(self):
        stack = {'name': 'rscrypto-win-123-1', 'tags': {'managedBy': ci.OWNER, 'run': 'rscrypto-win-123-1'}}
        deleted = []
        password = None

        def azure(*args, output=False):
            nonlocal password
            if args[:2] == ('group', 'exists'):
                return True
            if args[:2] == ('group', 'show'):
                return 'dev-machines-windows-ci'
            if args[:3] == ('stack', 'group', 'create'):
                parameters = json.loads(Path(args[args.index('--parameters') + 1][1:]).read_text())
                password = parameters['password']['value']
                return
            if args[:2] == ('tag', 'update'):
                return
            if args[:3] == ('rest', '--method', 'put'):
                command = json.loads(Path(args[args.index('--body') + 1][1:]).read_text())
                properties = command['properties']
                credential, = properties.pop('protectedParameters')
                self.assertEqual(credential['name'], 'JobPassword')
                self.assertTrue(credential['value'])
                self.assertNotEqual(credential['value'], password)
                self.assertNotIn(credential['value'], json.dumps(properties))
                self.assertNotIn(password, json.dumps(properties))
                return
            if args[:3] == ('rest', '--method', 'get'):
                return {'provisioningState': 'Succeeded', 'instanceView': {'executionState': 'Failed', 'exitCode': 17}}
            if args[:3] == ('stack', 'group', 'list'):
                return [stack, {'name': 'another-stack', 'tags': {}}]
            if args[:3] == ('stack', 'group', 'delete'):
                deleted.append(args[args.index('-n') + 1])
                return
            if args[:2] in (('resource', 'list'), ('disk', 'list')):
                return []
            self.fail(f'Unexpected Azure operation: {args[:3]}')

        env = {'GITHUB_RUN_ID': '123', 'GITHUB_RUN_ATTEMPT': '1', 'GITHUB_SHA': 'a' * 40,
               'WINDOWS_X64_IMAGE_ID': self.image, 'WINDOWS_X64_CACHE_IDENTITY': self.cache_identity}
        with patch.dict(os.environ, env), patch.object(ci, 'SUBSCRIPTION', self.subscription), patch.object(ci, 'az', azure):
            with self.assertRaisesRegex(RuntimeError, 'Windows CI failed'):
                ci.run('x64')
        self.assertEqual(deleted, ['rscrypto-win-123-1'])

    def test_unlicensed_arm_and_images_outside_ci_cannot_allocate(self):
        for arch, version in [('arm64', self.image), ('x64', self.image.replace('rg-dm-images-eastus', 'rg-rebased-signing')),
                              ('x64', self.image.replace('1.2.3', 'latest'))]:
            with self.subTest(arch=arch, version=version), patch.object(ci, 'SUBSCRIPTION', self.subscription), \
                    patch.object(ci, 'runner_group', return_value='rg-dm-runners-rscrypto-eastus'), patch.object(ci, 'az') as azure, \
                    patch.dict(os.environ, {f'WINDOWS_{arch.upper()}_IMAGE_ID': version, 'WINDOWS_CLIENT_LICENSE': ''}):
                with self.assertRaises((ValueError, RuntimeError)):
                    ci.run(arch)
                azure.assert_not_called()


if __name__ == '__main__':
    unittest.main()
