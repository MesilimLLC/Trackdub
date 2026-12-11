#Requires -Version 7.0
<#
.SYNOPSIS
    Bootstrap an isolated Python venv with Microsoft's winml-cli.

.DESCRIPTION
    Uses uv to create %LOCALAPPDATA%\Trackdub\tools\winml-cli-env. PyPI winml-cli 0.5.0
    requires Python >=3.11,<3.12, so the default is cpython-3.11-windows-x86_64-none on
    x64 hosts and cpython-3.11-windows-arm64-none on Windows ARM64 hosts (a native ARM64
    interpreter is required to load ARM64 EP DLLs such as QNN for the on-device perf
    workflow; an emulated x64 Python cannot). The package version is pinned by default
    (-WinmlCliVersion 0.5.0) so reruns reproduce the verified environment. Pass
    -WinmlCliSource/ -WinmlCliRef for an unreleased upstream build instead of PyPI.

    If a venv already exists but was not created with the requested -PythonSpec, the
    script fails fast and tells you to rerun with -Force rather than silently keeping
    the old interpreter. Never touches the shipping app or system Python.

.PARAMETER Force
    Recreate the venv from scratch.

.PARAMETER PythonSpec
    uv Python spec. Default: architecture-appropriate cpython-3.11 (windows-arm64 on
    Windows ARM64 hosts, windows-x86_64 otherwise).

.PARAMETER WinmlCliVersion
    Pinned PyPI winml-cli version (default: 0.5.0). Ignored when -WinmlCliSource is set.

.PARAMETER WinmlCliSource
    Explicit package source for winml-cli (e.g. a git URL/ref for unreleased upstream).
    When set, -WinmlCliVersion is ignored and the source is installed as-is.

.PARAMETER WinmlCliRef
    Git ref appended to -WinmlCliSource when it looks like a repository URL.

.EXAMPLE
    .\tools\winml\Bootstrap-WinmlCliVenv.ps1
    .\tools\winml\Bootstrap-WinmlCliVenv.ps1 -Force
    .\tools\winml\Bootstrap-WinmlCliVenv.ps1 -PythonSpec cpython-3.14-windows-x86_64-none -WinmlCliSource https://github.com/microsoft/winml-cli -WinmlCliRef main -Force
#>
[CmdletBinding()]
param(
    [switch] $Force,
    [string] $PythonSpec,
    [string] $WinmlCliVersion = '0.5.0',
    [string] $WinmlCliSource,
    [string] $WinmlCliRef
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

. (Join-Path $PSScriptRoot 'WinmlCommon.ps1')

function Get-DefaultPythonSpec {
    $processArch = [System.Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture.ToString()
    if ($processArch -eq 'Arm64') { return 'cpython-3.11-windows-arm64-none' }
    return 'cpython-3.11-windows-x86_64-none'
}

function Test-PythonSpecCompatible {
    param([Parameter(Mandatory)] [string] $Spec, [Parameter(Mandatory)] [string] $Version)

    # PyPI winml-cli 0.5.0 declares Requires-Python >=3.11,<3.12. Fail fast instead of
    # letting uv resolve an interpreter that can never install the pinned package.
    if ($Spec -match '3\.14' -and $Version -eq '0.5.0' -and -not $WinmlCliSource) {
        throw "PythonSpec '$Spec' is incompatible with pinned winml-cli $Version (Requires-Python >=3.11,<3.12). Use the default 3.11 spec, or pass -WinmlCliSource for an unreleased upstream build."
    }
    if ($Spec -notmatch '3\.11' -and $Version -eq '0.5.0' -and -not $WinmlCliSource) {
        throw "PythonSpec '$Spec' does not look like Python 3.11, which pinned winml-cli $Version requires (>=3.11,<3.12). Pass an explicit -WinmlCliSource for other interpreters."
    }
}

function Test-ExistingVenvMatchesSpec {
    param([Parameter(Mandatory)] [string] $PythonExe, [Parameter(Mandatory)] [string] $Spec)

    if (-not (Test-Path -LiteralPath $PythonExe)) { return $false }
    $existingSpec = (& $PythonExe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')") -join ' '
    $wantsArm64 = $Spec -match 'arm64'
    $probe = @'
import platform, sys
print(platform.machine().lower())
'@
    $existingArch = (& $PythonExe -c $probe) -join ' '
    if ($wantsArm64 -and $existingArch -notmatch 'arm64') { return $false }
    if (-not $wantsArm64 -and $existingArch -match 'arm64') { return $false }
    if ($Spec -match '3\.(\d+)' -and $existingSpec -notmatch "3\.$($Matches[1])") { return $false }
    return $true
}

$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv) {
    throw 'uv not found on PATH. Install uv (https://docs.astral.sh/uv/) or run tools/dev/Fetch-WinNativeDeps.ps1.'
}

if (-not $PythonSpec) { $PythonSpec = Get-DefaultPythonSpec }
Test-PythonSpecCompatible -Spec $PythonSpec -Version $WinmlCliVersion

$venvPath = Resolve-WinmlVenvPath
$pythonExe = Get-WinmlPythonPath -VenvPath $venvPath
$winmlExe = Get-WinmlExecutablePath -VenvPath $venvPath

if ($Force -and (Test-Path -LiteralPath $venvPath)) {
    Write-Host "Removing existing winml-cli venv at $venvPath (-Force)..."
    Remove-Item -Recurse -Force -LiteralPath $venvPath
}

if (Test-Path -LiteralPath $pythonExe) {
    if (-not (Test-ExistingVenvMatchesSpec -PythonExe $pythonExe -Spec $PythonSpec)) {
        throw "Existing venv at $venvPath was not created with requested PythonSpec '$PythonSpec'. Rerun with -Force to recreate it."
    }
    Write-Host "winml-cli venv already exists at $venvPath (matches PythonSpec '$PythonSpec')."
}
else {
    Write-Host "Creating venv ($PythonSpec) at $venvPath..."
    & $uv.Source venv $venvPath --python $PythonSpec
    if ($LASTEXITCODE -ne 0) {
        throw "uv venv failed with exit code $LASTEXITCODE."
    }
}

if ($WinmlCliSource) {
    $packageSpec = $WinmlCliSource
    if ($WinmlCliRef -and $packageSpec -match '^(https?://|git@)' -and $packageSpec -notmatch '@') {
        $packageSpec = "${packageSpec}@${WinmlCliRef}"
    }
    Write-Host "Installing winml-cli from source: $packageSpec..."
    & $uv.Source pip install --python $pythonExe $packageSpec
    if ($LASTEXITCODE -ne 0) {
        throw "uv pip install winml-cli (source) failed with exit code $LASTEXITCODE."
    }
}
else {
    Write-Host "Installing pinned winml-cli==$WinmlCliVersion[audio]..."
    & $uv.Source pip install --python $pythonExe "winml-cli[audio]==$WinmlCliVersion"
    if ($LASTEXITCODE -ne 0) {
        throw "uv pip install winml-cli==$WinmlCliVersion failed with exit code $LASTEXITCODE."
    }
}

if (-not (Test-Path -LiteralPath $winmlExe)) {
    throw "winml.exe not found at expected path: $winmlExe"
}

Write-Host ""
Write-Host "Verifying winml --help:"
& $winmlExe --help
if ($LASTEXITCODE -ne 0) {
    throw "winml --help failed with exit code $LASTEXITCODE."
}

Write-Host ""
Write-Host "Registered devices & execution providers (winml sys --list-device --list-ep):"
& $winmlExe sys --list-device --list-ep
if ($LASTEXITCODE -ne 0) {
    throw "winml sys --list-device --list-ep failed with exit code $LASTEXITCODE."
}

Write-Host ""
Write-Host "winml-cli ready at: $winmlExe"
