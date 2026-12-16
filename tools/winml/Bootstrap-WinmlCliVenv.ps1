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
    uv Python spec. Default: host-architecture cpython-3.11 (windows-arm64 on Windows ARM64
    hosts, even from an emulated x64 PowerShell; windows-x86_64 otherwise).

.PARAMETER WinmlCliVersion
    Pinned PyPI winml-cli version (default: 0.5.0). Ignored when -WinmlCliSource is set.

.PARAMETER WinmlCliSource
    Explicit package source for winml-cli (e.g. a git URL/ref for unreleased upstream).
    When set, -WinmlCliVersion is ignored and the source is installed as-is.

.PARAMETER WinmlCliRef
    Git ref for a repository -WinmlCliSource. https, ssh, scp-style (git@host:path) and git+
    URLs are normalized to a uv VCS requirement (git+<url>@<ref>).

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

function ConvertTo-UvVcsRequirement {
    param([Parameter(Mandatory)] [string] $Source, [string] $Ref)

    # A direct wheel/sdist URL is installed as-is; only repository URLs become VCS requirements.
    if (-not $Ref -and $Source -match '(?i)\.(whl|zip|tar\.gz|tgz)([?#].*)?$') { return $Source }

    $spec = $Source
    if ($spec -match '^git@([^:]+):(.+)$') {
        $spec = "git+ssh://git@$($Matches[1])/$($Matches[2])"
    }
    elseif ($spec -match '^(https?|ssh)://') {
        $spec = "git+$spec"
    }

    if (-not $Ref) { return $spec }
    if ($spec -notmatch '^git\+') {
        throw "-WinmlCliRef needs a Git repository -WinmlCliSource (https, ssh, scp-style or git+ URL); got '$Source'."
    }
    $repository = $spec -replace '#.*$', ''
    $suffix = $spec.Substring($repository.Length)
    $pathPart = ($repository -replace '^git\+[a-z]+://', '') -replace '^[^/]*/', ''
    if ($pathPart -match '@') {
        throw "-WinmlCliSource '$Source' already names a ref; drop -WinmlCliRef or the ref in the URL."
    }
    return "${repository}@${Ref}${suffix}"
}

function Write-WinmlBootstrapMarker {
    param([Parameter(Mandatory)] [string] $VenvPath, [bool] $Complete)
    # Everything needed to recreate this environment, so a repair replays the same build.
    $version = if ($WinmlCliSource) { $null } else { $WinmlCliVersion }
    $identity = Get-WinmlPythonIdentity -PythonExe (Get-WinmlPythonPath -VenvPath $VenvPath)
    [pscustomobject]@{
        python_spec       = $PythonSpec
        python_version    = $identity.version
        python_arch       = $identity.arch
        winml_cli_version = $version
        winml_cli_source  = $WinmlCliSource
        winml_cli_ref     = $WinmlCliRef
        complete          = $Complete
    } | ConvertTo-Json | Set-Content -LiteralPath (Get-WinmlBootstrapMarkerPath -VenvPath $VenvPath) -Encoding UTF8
}

$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv) {
    throw 'uv not found on PATH. Install uv (https://docs.astral.sh/uv/) or run tools/dev/Fetch-WinNativeDeps.ps1.'
}

if (-not $PythonSpec) { $PythonSpec = Get-WinmlDefaultPythonSpec }
$PythonSpec = ConvertTo-WinmlPythonSpec -Spec $PythonSpec
Test-PythonSpecCompatible -Spec $PythonSpec -Version $WinmlCliVersion

$venvPath = Resolve-WinmlVenvPath
$pythonExe = Get-WinmlPythonPath -VenvPath $venvPath
$winmlExe = Get-WinmlExecutablePath -VenvPath $venvPath

if ($Force -and (Test-Path -LiteralPath $venvPath)) {
    Assert-WinmlVenvDeletable -VenvPath $venvPath
    Write-Host "Removing existing winml-cli venv at $venvPath (-Force)..."
    Remove-Item -Recurse -Force -LiteralPath $venvPath
}

if (Test-Path -LiteralPath $pythonExe) {
    if (-not (Test-WinmlPythonMatchesSpec -PythonExe $pythonExe -Spec $PythonSpec)) {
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

# Record what was requested before installing, so a failed install is retried with the same
# interpreter and source instead of being repaired with the defaults.
Write-WinmlBootstrapMarker -VenvPath $venvPath -Complete $false

if ($WinmlCliSource) {
    $packageSpec = ConvertTo-UvVcsRequirement -Source $WinmlCliSource -Ref $WinmlCliRef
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

Write-WinmlBootstrapMarker -VenvPath $venvPath -Complete $true

Write-Host ""
Write-Host "winml-cli ready at: $winmlExe"
