param(
    [Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{40}$')][string]$Revision,
    [Parameter(Mandatory)][ValidateSet('x86_64-win', 'aarch64-win')][string]$Platform,
    [Parameter(Mandatory)][ValidateSet('warm', 'populate')][string]$CacheMode
)
$ErrorActionPreference = 'Stop'
if ([Environment]::UserName -ne 'ciworker') { throw 'The test must run as the CI job user.' }
$sid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$profilePath = Get-ItemPropertyValue "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\ProfileList\$sid" -Name ProfileImagePath
if ($env:USERPROFILE -ne [Environment]::ExpandEnvironmentVariables($profilePath)) { throw 'The Windows job user profile is not loaded.' }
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
& ./scripts/check/windows-ci.ps1 -Platform $Platform -RequireBakedTools -RequireWarmCache:($CacheMode -eq 'warm')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $env:DEV_MACHINE_WINDOWS_CACHE -Phase finish
exit $LASTEXITCODE
