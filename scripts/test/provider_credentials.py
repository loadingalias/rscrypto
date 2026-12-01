#!/usr/bin/env -S uv run python
"""Generate independent TLS credential/signature fixtures with OpenSSL 4.0.3.

The output must be a new directory. Keys and randomized signatures are fresh;
this reproduces the fixture contracts, not their pinned bytes.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/lib'))
import openssl_peer


def generate(openssl, output, profile):
    version = subprocess.check_output([openssl, 'version'], text=True).strip()
    if not version.startswith('OpenSSL 4.0.3 '):
        raise ValueError('fixture generation requires OpenSSL 4.0.3')
    if output.with_suffix('.commands.json').exists():
        raise ValueError('command provenance output already exists')
    output.mkdir(parents=True, exist_ok=False)
    commands = []
    with tempfile.TemporaryDirectory(prefix='provider-credentials-') as temporary:
        work = Path(temporary)

        def run(*args):
            commands.append(['openssl', *args])
            subprocess.run([openssl, *args], cwd=work, check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        def refuse(reason, *args):
            commands.append(['openssl', *args])
            result = subprocess.run([openssl, *args], cwd=work, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode == 0 or reason not in result.stdout:
                raise ValueError(f'OpenSSL must refuse with {reason!r}: {result.stdout}')

        (work / 'message.txt').write_bytes(b'rscrypto-rustls signature adapter fixture')
        profiles = [
            ('p256', 'EC', ['-pkeyopt', 'ec_paramgen_curve:P-256']),
            ('p384', 'EC', ['-pkeyopt', 'ec_paramgen_curve:P-384']),
            ('ed25519', 'ED25519', []),
            ('rsa3072', 'RSA', ['-pkeyopt', 'rsa_keygen_bits:3072']),
        ]
        if profile == 'mldsa':
            profiles = [(f'mldsa{size}', f'ML-DSA-{size}', []) for size in (44, 65, 87)]
        if profile == 'rsa2048':
            profiles = [('rsa2048', 'RSA', ['-pkeyopt', 'rsa_keygen_bits:2048'])]
        if profile == 'tls-bench':
            profiles += [(f'mldsa{size}', f'ML-DSA-{size}', []) for size in (44, 65, 87)]
            profiles = [(kind + '-chain', algorithm, options) for kind, algorithm, options in profiles]
            profiles += [('rsa4096', 'RSA', ['-pkeyopt', 'rsa_keygen_bits:4096'])]
        if profile == 'crl':
            revocation_lists(run, refuse, work)
            profiles = []
        for kind, algorithm, options in profiles:
            chain = kind.endswith('-chain')
            roles = ('root', 'intermediate', 'leaf') if chain else ('root', 'leaf')
            for serial, role in enumerate(roles, 1):
                root = role == 'root'
                ca = role != 'leaf'
                run('genpkey', '-algorithm', algorithm, *options,
                    '-out', f'{kind}-{role}-key.pem')
                args = ['req', '-new', '-x509', '-key', f'{kind}-{role}-key.pem',
                        '-subj', f'/CN=rscrypto provider test {kind} {role}',
                        '-set_serial', str(serial),
                        '-not_before', '20260101000000Z', '-not_after', '20360101000000Z',
                        '-addext', f'basicConstraints=critical,CA:TRUE,pathlen:{int(root and chain)}' if ca
                        else 'basicConstraints=critical,CA:FALSE',
                        '-addext', 'keyUsage=critical,keyCertSign,cRLSign' if ca
                        else 'keyUsage=critical,digitalSignature',
                        '-out', f'{kind}-{role}.pem']
                if not root:
                    issuer = 'intermediate' if chain and not ca else 'root'
                    args += ['-CA', f'{kind}-{issuer}.pem', '-CAkey', f'{kind}-{issuer}-key.pem']
                if not ca:
                    args += ['-addext', 'subjectAltName=DNS:localhost',
                             '-addext', 'extendedKeyUsage=serverAuth,clientAuth']
                run(*args)
                run('x509', '-in', f'{kind}-{role}.pem', '-outform', 'DER',
                    '-out', f'{kind}-{role}.der')
            key = f'{kind}-leaf-key.pem'
            run('pkcs8', '-topk8', '-nocrypt', '-in', key, '-outform', 'DER',
                '-out', f'{kind}-leaf-key.der')
            for purpose in ('sslserver', 'sslclient'):
                intermediates = ['-untrusted', f'{kind}-intermediate.pem'] if chain else []
                run('verify', '-CAfile', f'{kind}-root.pem', '-purpose', purpose,
                    *intermediates, f'{kind}-leaf.pem')
            if profile == 'tls-bench':
                continue
            run('pkey', '-in', key, '-pubout', '-outform', 'DER', '-out', f'{kind}-spki.der')
            if kind in ('p256', 'p384'):
                run('ec', '-in', key, '-outform', 'DER', '-out', f'{kind}-sec1.der')
                for digest in ('sha256', 'sha384'):
                    run('dgst', '-' + digest, '-sign', key, '-out', f'{kind}-{digest}.sig',
                        'message.txt')
            elif kind == 'ed25519' or kind.startswith('mldsa'):
                run('pkeyutl', '-sign', '-inkey', key, '-rawin', '-in', 'message.txt',
                    '-out', f'{kind}.sig')
                if kind.startswith('mldsa'):
                    run('pkey', '-in', key, '-provparam', 'ml-dsa.output_formats=seed-only',
                        '-outform', 'DER', '-out', f'{kind}-leaf-seed-key.der')
                    run('pkeyutl', '-sign', '-inkey', key, '-rawin', '-in', 'message.txt',
                        '-pkeyopt', 'context-string:wrong context', '-out', f'{kind}-context.sig')
            else:
                run('rsa', '-in', key, '-traditional', '-outform', 'DER',
                    '-out', f'{kind}-pkcs1.der')
                run('rsa', '-in', key, '-RSAPublicKey_out', '-outform', 'DER',
                    '-out', f'{kind}-public.der')
                for digest in ('sha256', 'sha384', 'sha512'):
                    for padding in ('pkcs1', 'pss'):
                        options = ['-sigopt', 'rsa_padding_mode:' + padding]
                        if padding == 'pss':
                            options += ['-sigopt', 'rsa_pss_saltlen:digest']
                        run('dgst', '-' + digest, '-sign', key, *options,
                            '-out', f'{kind}-{padding}-{digest}.sig', 'message.txt')
        for path in sorted(work.iterdir()):
            if path.suffix in ('.der', '.sig') or (path.name == 'message.txt' and profile not in ('tls-bench', 'crl')):
                shutil.copyfile(path, output / path.name)
    (output / 'SHA256SUMS').write_text(''.join(
        hashlib.sha256(path.read_bytes()).hexdigest() + '  ' + path.name + '\n'
        for path in sorted(output.iterdir())))
    # Keep command provenance outside the fixture payload inventory.
    output.with_suffix('.commands.json').write_text(json.dumps(
        {'openssl': version, 'commands': commands}, indent=2) + '\n')


def revocation_lists(run, refuse, work):
    """A P-256 root, an intermediate, two leaves with one key, and four lists that the two CAs sign."""
    ca_options = {
        'root': ('critical,CA:TRUE,pathlen:1', 'critical,keyCertSign,cRLSign'),
        'intermediate': ('critical,CA:TRUE,pathlen:0', 'critical,keyCertSign,cRLSign'),
    }
    for role in ('root', 'intermediate', 'leaf'):
        run('genpkey', '-algorithm', 'EC', '-pkeyopt', 'ec_paramgen_curve:P-256', '-out', f'crl-{role}-key.pem')
    certificates = [('root', 'root', None, 1), ('intermediate', 'intermediate', 'root', 2),
                    ('leaf', 'leaf', 'intermediate', 3), ('revoked-leaf', 'leaf', 'intermediate', 4)]
    for name, key, issuer, serial in certificates:
        args = ['req', '-new', '-x509', '-key', f'crl-{key}-key.pem',
                '-subj', f'/CN=rscrypto provider test crl {name}', '-set_serial', str(serial),
                '-not_before', '20260101000000Z', '-not_after', '20360101000000Z',
                '-out', f'crl-{name}.pem']
        if name in ca_options:
            constraints, usage = ca_options[name]
            args += ['-addext', 'basicConstraints=' + constraints, '-addext', 'keyUsage=' + usage]
        else:
            args += ['-addext', 'basicConstraints=critical,CA:FALSE',
                     '-addext', 'keyUsage=critical,digitalSignature',
                     '-addext', 'subjectAltName=DNS:localhost',
                     '-addext', 'extendedKeyUsage=serverAuth,clientAuth']
        if issuer:
            args += ['-CA', f'crl-{issuer}.pem', '-CAkey', f'crl-{issuer}-key.pem']
        run(*args)
        run('x509', '-in', f'crl-{name}.pem', '-outform', 'DER', '-out', f'crl-{name}.der')
    run('pkcs8', '-topk8', '-nocrypt', '-in', 'crl-leaf-key.pem', '-outform', 'DER', '-out', 'crl-leaf-key.der')

    # Each revoked certificate enters its issuer's database as revoked on 2026-01-01,
    # because `openssl ca -revoke` records the current time.
    revoked = {'root': ('02', 'intermediate'), 'intermediate': ('04', 'revoked-leaf')}

    def authority(role):
        (work / f'{role}-index.txt').write_text('')
        (work / f'{role}-crlnumber').write_text('01\n')
        (work / f'{role}.cnf').write_text(
            f'[ca]\ndefault_ca = authority\n[authority]\ndatabase = {role}-index.txt\n'
            f'crlnumber = {role}-crlnumber\ndefault_md = sha256\ncrl_extensions = extensions\n'
            '[extensions]\nauthorityKeyIdentifier = keyid:always\n')
        return ['-config', f'{role}.cnf', '-cert', f'crl-{role}.pem', '-keyfile', f'crl-{role}-key.pem']

    def issue(role, name, next_update='20360101000000Z'):
        run('ca', *authority_args[role], '-gencrl', '-crl_lastupdate', '20260101000000Z',
            '-crl_nextupdate', next_update, '-out', f'crl-{name}.crl.pem')
        run('crl', '-in', f'crl-{name}.crl.pem', '-outform', 'DER', '-out', f'crl-{name}.crl.der')

    def revoke(role):
        serial, name = revoked[role]
        (work / f'{role}-index.txt').write_text(
            f'R\t360101000000Z\t260101000000Z\t{serial}\tunknown\t/CN=rscrypto provider test crl {name}\n')

    authority_args = {role: authority(role) for role in ('root', 'intermediate')}
    issue('root', 'root')
    revoke('root')
    issue('root', 'root-revokes-intermediate')
    revoke('intermediate')
    issue('intermediate', 'intermediate')
    issue('intermediate', 'intermediate-expired', next_update='20260601000000Z')

    # Check each list at the tests' time, 2026-10-22 UTC.
    def verify(leaf, *lists):
        return ['verify', '-attime', '1792627200', '-crl_check_all', '-CAfile', 'crl-root.pem',
                '-untrusted', 'crl-intermediate.pem',
                *[arg for name in lists for arg in ('-CRLfile', f'crl-{name}.crl.pem')], f'crl-{leaf}.pem']
    run(*verify('leaf', 'root', 'intermediate'))
    refuse('certificate revoked', *verify('revoked-leaf', 'root', 'intermediate'))
    refuse('certificate revoked', *verify('leaf', 'root-revokes-intermediate', 'intermediate'))
    refuse('unable to get certificate CRL', *verify('leaf', 'intermediate'))
    refuse('CRL has expired', *verify('leaf', 'root', 'intermediate-expired'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--openssl', help='OpenSSL 4.0.3 binary; default: the repository-built peer')
    parser.add_argument('--profile', choices=('classical', 'mldsa', 'rsa2048', 'tls-bench', 'crl'), default='classical')
    args = parser.parse_args()
    generate(args.openssl or str(openssl_peer.binary()), args.output, args.profile)


if __name__ == '__main__':
    main()
