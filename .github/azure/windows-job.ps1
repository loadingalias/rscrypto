param(
    [Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{40}$')][string]$Revision,
    [Parameter(Mandatory)][ValidateSet('x86_64-win', 'aarch64-win')][string]$Platform
)
$ErrorActionPreference = 'Stop'
if ([Environment]::UserName -ne 'azureuser') { throw 'The test must run as the provisioned job user.' }
$env:CARGO_RAIL_CACHE = 'off'
$work = Join-Path $env:TEMP 'rscrypto'
New-Item -ItemType Directory $work | Out-Null
Set-Location $work
git init --quiet
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git -c core.longpaths=true fetch --quiet --depth=1 https://github.com/loadingalias/rscrypto.git $Revision
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git -c core.longpaths=true checkout --quiet --detach FETCH_HEAD
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ((git rev-parse HEAD) -ne $Revision) { throw 'The checked-out revision differs from the dispatched revision.' }
& ./scripts/check/windows-ci.ps1 -Platform $Platform -RequireBakedTools
exit $LASTEXITCODE
