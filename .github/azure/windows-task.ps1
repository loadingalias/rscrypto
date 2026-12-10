param(
    [Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{40}$')][string]$Revision,
    [Parameter(Mandatory)][ValidateSet('x86_64-win','aarch64-win')][string]$Platform,
    [Parameter(Mandatory)][ValidateSet('warm','populate')][string]$CacheMode,
    [Parameter(Mandatory)][string]$JobProgram,
    [Parameter(Mandatory)][string]$JobPassword
)
$ErrorActionPreference = 'Stop'
$name = 'rscrypto-ci-' + [Guid]::NewGuid().ToString('N')
$dir = Join-Path $env:ProgramData $name
$job = Join-Path $dir 'job.ps1'
$log = Join-Path $dir 'job.log'
$registered = $false
$account = $null
New-Item -ItemType Directory -Path $dir | Out-Null
try {
    & icacls.exe $dir /inheritance:r /grant:r '*S-1-5-32-544:(OI)(CI)F' '*S-1-5-18:(OI)(CI)F' | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Cannot protect the job directory.' }
    [IO.File]::WriteAllBytes($job, [Convert]::FromBase64String($JobProgram))
    $ps = Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $arg = '/d /s /c ""{0}" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "{1}" -Revision {2} -Platform {3} -CacheMode {4} > "{5}" 2>&1"' -f $ps,$job,$Revision,$Platform,$CacheMode,$log
    $action = New-ScheduledTaskAction -Execute (Join-Path $env:WINDIR 'System32\cmd.exe') -Argument $arg -WorkingDirectory $dir
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 72)
    $account = New-LocalUser -Name 'ciworker' -Password (ConvertTo-SecureString $JobPassword -AsPlainText -Force)
    Add-LocalGroupMember -SID 'S-1-5-32-544' -Member $account
    Register-ScheduledTask -TaskName $name -Action $action -Settings $settings -User "$env:COMPUTERNAME\ciworker" -Password $JobPassword -RunLevel Highest | Out-Null
    $registered = $true
    $JobPassword = $null
    Start-ScheduledTask -TaskName $name
    $deadline = (Get-Date).AddMinutes(74)
    do {
        Start-Sleep -Seconds 3
        $status = (Get-ScheduledTask -TaskName $name).State
        $info = Get-ScheduledTaskInfo -TaskName $name
        if ((Get-Date) -gt $deadline) { throw 'The Windows job exceeded its time limit.' }
    } until ($info.LastRunTime.Year -gt 2000 -and $status -notin @('Running','Queued') -and $info.LastTaskResult -ne 0x41301)
    if (Test-Path $log) {
        Get-Content $log -Tail 30
        Select-String -Path $log -Pattern '^Tooling fingerprint .* matches;', '^Windows CI:', '^Cargo downloads:', '^sccache:' | ForEach-Object { $_.Line }
    }
    if ($info.LastTaskResult -ne 0) { throw "Job account exited with status $($info.LastTaskResult)." }
    Write-Output 'The Windows job passed as ciworker.'
} finally {
    if ($registered) {
        Stop-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
        Unregister-ScheduledTask -TaskName $name -Confirm:$false
    }
    if ($account) { Remove-LocalUser -SID $account.SID }
    Remove-Item -Recurse -Force $dir
}
