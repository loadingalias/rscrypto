param(
    [Parameter(Mandatory)][ValidateSet('x86_64-win', 'aarch64-win')][string]$Platform,
    [switch]$RequireBakedTools
)
$ErrorActionPreference = 'Stop'
if ($Platform -eq 'x86_64-win') { & ./scripts/tooling/windows_download_test.ps1 }
$installer = "./scripts/tooling/$Platform.ps1"
if ($RequireBakedTools) {
    & $installer -Ci | Tee-Object -Variable receipt | Out-Host
    if (-not ($receipt -match '^Tooling fingerprint [0-9a-f]{64} matches;')) {
        throw 'The job account did not find the baked installer fingerprint.'
    }
} else {
    & $installer -Ci
}
$expected = if ($Platform -eq 'aarch64-win') { 'aarch64-pc-windows-msvc' } else { 'x86_64-pc-windows-msvc' }
$compiler = rustc -vV
if ($LASTEXITCODE -ne 0 -or $compiler -notcontains "host: $expected") {
    throw "Expected native $expected rustc. Got $compiler"
}
Write-Output "Windows CI: $expected as $([Security.Principal.WindowsIdentity]::GetCurrent().Name)"
if ($Platform -eq 'aarch64-win') {
    just test --release -- -p rscrypto --target $expected --test ed25519_rfc8032_vectors --test os_entropy_smoke
    exit $LASTEXITCODE
}
just stack-worker --all-configurations --output target/stack-paint/evidence
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $env:RSCRYPTO_BASH scripts/check/check.sh native
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
just test --all --release
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
just test --all --release --portable
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git diff --exit-code HEAD
exit $LASTEXITCODE
