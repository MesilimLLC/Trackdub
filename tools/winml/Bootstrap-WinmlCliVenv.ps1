#Requires -Version 7.0
<#
.SYNOPSIS
    Bootstrap an isolated Python x64 venv with Microsoft's winml-cli.

.DESCRIPTION
    Uses uv to create %LOCALAPPDATA%\Trackdub\tools\winml-cli-env with an x64 Python
    interpreter (default: cpython-3.11-windows-x86_64-none, matching PyPI winml-cli 0.5.0's
    Requires-Python <3.12,>=3.11; pass -PythonSpec cpython-3.14-windows-x86_64-none for
    unreleased upstream main). The x64 spec works on both x64 and Windows on Arm.
    Never touches the shipping app or system Python.

.PARAMETER Force
    Recreate the venv from scratch.

.PARAMETER PythonSpec
    uv Python spec (default: cpython-3.11-windows-x86_64-none).

.EXAMPLE
    .\tools\winml\Bootstrap-WinmlCliVenv.ps1
    .\tools\winml\Bootstrap-WinmlCliVenv.ps1 -Force
#>
[CmdletBinding()]
param(
    [switch] $Force,
    [string] $PythonSpec = 'cpython-3.11-windows-x86_64-none'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

. (Join-Path $PSScriptRoot 'WinmlCommon.ps1')

$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv) {
    throw 'uv not found on PATH. Install uv (https://docs.astral.sh/uv/) or run tools/dev/Fetch-WinNativeDeps.ps1.'
}

$venvPath = Resolve-WinmlVenvPath
$pythonExe = Get-WinmlPythonPath -VenvPath $venvPath
$winmlExe = Get-WinmlExecutablePath -VenvPath $venvPath

if ($Force -and (Test-Path -LiteralPath $venvPath)) {
    Write-Host "Removing existing winml-cli venv at $venvPath (-Force)..."
    Remove-Item -Recurse -Force -LiteralPath $venvPath
}

if (-not (Test-Path -LiteralPath $pythonExe)) {
    Write-Host "Creating x64 venv ($PythonSpec) at $venvPath..."
    & $uv.Source venv $venvPath --python $PythonSpec
    if ($LASTEXITCODE -ne 0) {
        throw "uv venv failed with exit code $LASTEXITCODE."
    }
}
else {
    Write-Host "winml-cli venv already exists at $venvPath."
}

Write-Host "Installing/updating winml-cli[audio]..."
& $uv.Source pip install --python $pythonExe --upgrade "winml-cli[audio]"
if ($LASTEXITCODE -ne 0) {
    throw "uv pip install winml-cli failed with exit code $LASTEXITCODE."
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
