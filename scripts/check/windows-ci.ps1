param([Parameter(Mandatory)][ValidateSet('x86_64-win', 'aarch64-win')][string]$Platform)
$ErrorActionPreference = 'Stop'
if ($Platform -eq 'aarch64-win') {
    $expected = 'aarch64-pc-windows-msvc'
    if ((Get-CimInstance Win32_Processor | Select-Object -First 1).Architecture -ne 12) {
        throw 'The Windows ARM64 runtime tests require Arm hardware.'
    }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.ARM64 -property installationPath
    if ($LASTEXITCODE -ne 0 -or -not $vs) { throw 'The hosted image lacks the Visual Studio ARM64 toolset.' }
    $vc = (Get-Content (Join-Path $vs 'VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt') -Raw).Trim()
    $tools = Join-Path $vs "VC\Tools\MSVC\$vc"
    $linker = Join-Path $tools 'bin\Hostarm64\arm64\link.exe'
    if (-not (Test-Path $linker)) { throw "Missing native ARM64 linker at $linker" }
    $kits = Get-ItemPropertyValue 'HKLM:\SOFTWARE\Microsoft\Windows Kits\Installed Roots' -Name KitsRoot10
    $sdk = Get-ChildItem (Join-Path $kits 'Lib') -Directory | Where-Object {
        (Test-Path (Join-Path $_.FullName 'um\arm64\kernel32.lib')) -and (Test-Path (Join-Path $_.FullName 'ucrt\arm64\ucrt.lib'))
    } | Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
    if (-not $sdk) { throw 'The hosted image lacks the Windows SDK ARM64 libraries.' }
    $env:LIB = (Join-Path $tools 'lib\arm64'), (Join-Path $sdk.FullName 'um\arm64'), (Join-Path $sdk.FullName 'ucrt\arm64') -join ';'
    $env:CARGO_TARGET_AARCH64_PC_WINDOWS_MSVC_LINKER = $linker
    $channel = (Select-String -Path rust-toolchain.toml -Pattern '^\s*channel\s*=\s*"([^"]+)"').Matches[0].Groups[1].Value
    $env:RUSTUP_TOOLCHAIN = "$channel-$expected"
    rustup toolchain install $env:RUSTUP_TOOLCHAIN --profile minimal --no-self-update
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Output "Native Visual Studio $vc linker at $linker"
} else {
    $expected = 'x86_64-pc-windows-msvc'
    & ./scripts/tooling/windows_download_test.ps1
    & ./scripts/tooling/x86_64-win.ps1 -Ci
}
$compiler = rustc -vV
if ($LASTEXITCODE -ne 0 -or $compiler -notcontains "host: $expected") {
    throw "Expected native $expected rustc. Got $compiler"
}
Write-Output "Windows CI: $expected as $([Security.Principal.WindowsIdentity]::GetCurrent().Name)"
if ($Platform -eq 'aarch64-win') {
    cargo test --locked --release --manifest-path tools/Cargo.toml -p rscrypto-windows-runtime-tests --target $expected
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
