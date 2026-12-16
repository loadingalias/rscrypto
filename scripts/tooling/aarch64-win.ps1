param([string]$Command, [string]$Selected, [switch]$Ci, [ValidateSet('dev', 'ci')][string]$Operation)
$ErrorActionPreference = 'Stop'
# -Operation names the operation as the Linux installers do; -Ci is its shorthand.
if ($Operation -eq 'ci') { $Ci = $true }
$fingerprint = $Command -eq 'fingerprint'
if ($args.Count -ne 0 -or (-not $fingerprint -and ($Command -or $Selected))) {
    throw 'Usage: scripts/tooling/aarch64-win.ps1 [-Ci|-Operation <dev|ci>] | fingerprint [<operation>]'
}
& "$PSScriptRoot/windows.ps1" -Platform aarch64-win -Ci:$Ci -Fingerprint:$fingerprint -Selected $Selected
if ($fingerprint) { exit $LASTEXITCODE }
