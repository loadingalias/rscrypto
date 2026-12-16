param([string]$Command, [string]$Selected, [switch]$Ci, [switch]$CiBench, [switch]$CiCt,
    [ValidateSet('dev', 'ci', 'ci-bench', 'ci-ct')][string]$Operation)
$ErrorActionPreference = 'Stop'
# -Operation names the operation as the Linux installers do; the switches are its shorthand.
switch ($Operation) { 'ci' { $Ci = $true } 'ci-bench' { $CiBench = $true } 'ci-ct' { $CiCt = $true } }
$fingerprint = $Command -eq 'fingerprint'
if ($args.Count -ne 0 -or (-not $fingerprint -and ($Command -or $Selected))) {
    throw 'Usage: scripts/tooling/x86_64-win.ps1 [-Ci|-CiBench|-CiCt|-Operation <dev|ci|ci-bench|ci-ct>] | fingerprint [<operation>]'
}
& "$PSScriptRoot/windows.ps1" -Platform x86_64-win -Ci:$Ci -CiBench:$CiBench -CiCt:$CiCt -Fingerprint:$fingerprint -Selected $Selected
if ($fingerprint) { exit $LASTEXITCODE }
