[CmdletBinding()]
param(
    [ValidateSet("win-x64", "linux-x64", "osx-x64")]
    [string]$RuntimeIdentifier = "win-x64",
    [string]$Configuration = "Release",
    [string]$TargetFramework = "net11.0",
    [string]$OutputRoot,
    [switch]$Deploy,
    [string]$SshKey,
    [string]$JumpHost,
    [string]$TargetHost,
    [string]$RemoteDir,
    [string]$RemoteZip
)

$ErrorActionPreference = "Stop"

$scriptRoot = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
$RepoRoot = (Resolve-Path (Join-Path $scriptRoot "..\..")).Path

if (-not $OutputRoot) {
    $OutputRoot = Join-Path ([System.IO.Path]::GetTempPath()) "trackdub-dnnl-$RuntimeIdentifier"
}

$OutputRoot = [System.IO.Path]::GetFullPath($OutputRoot)
$zip = "$OutputRoot.zip"

$nativeDir = Join-Path $RepoRoot "src\Trackdub.OnnxRuntime.Dnnl.Native\runtimes\$RuntimeIdentifier\native"
if (-not (Test-Path $nativeDir)) {
    throw "DNNL native directory not found: $nativeDir. Run Build-OnnxRuntimeDnnlNativePackage.ps1 first."
}

if ($RuntimeIdentifier -eq "win-x64") {
    $required = @(
        "onnxruntime.dll",
        "onnxruntime_providers_shared.dll",
        "onnxruntime_providers_dnnl.dll",
        "dnnl.dll"
    )
    foreach ($name in $required) {
        if (-not (Test-Path (Join-Path $nativeDir $name))) {
            throw "Missing DNNL native asset: $(Join-Path $nativeDir $name). Build Trackdub.OnnxRuntime.Dnnl.Native first."
        }
    }
}
elseif (-not (Get-ChildItem -LiteralPath $nativeDir -File -ErrorAction SilentlyContinue)) {
    throw "DNNL native directory is empty: $nativeDir"
}

if (Test-Path -LiteralPath $OutputRoot) {
    Remove-Item -LiteralPath $OutputRoot -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null

$publishArgs = @(
    "publish",
    "src/Trackdub.Cli/Trackdub.Cli.csproj",
    "-c", $Configuration,
    "-f", $TargetFramework,
    "-r", $RuntimeIdentifier,
    "--self-contained", "true",
    "-p:TrackdubOrtRuntimeFlavor=Dnnl",
    "-m:1",
    "-v", "q",
    "-o", $OutputRoot
)

Push-Location $RepoRoot
try {
    & dotnet @publishArgs
    if ($LASTEXITCODE -ne 0) {
        throw "dotnet publish DNNL flavor failed with exit code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}

$zip = "$OutputRoot.zip"
if (Test-Path $zip) { Remove-Item -LiteralPath $zip -Force }
Compress-Archive -Path (Join-Path $OutputRoot "*") -DestinationPath $zip -Force

Write-Output "DNNL publish output: $OutputRoot"
Write-Output "DNNL publish zip: $zip"

if (-not $Deploy) {
    return
}

if (-not $SshKey -or -not $JumpHost -or -not $TargetHost) {
    throw "-Deploy requires -SshKey, -JumpHost, and -TargetHost."
}

function Assert-SafeRemotePath([string]$Name, [string]$Value) {
    if ([string]::IsNullOrWhiteSpace($Value)) {
        throw "-Deploy requires -RemoteDir and -RemoteZip."
    }
    if ($Value -match '[&|;<>^"`$%]') {
        throw "$Name contains characters that are not allowed in a remote CMD path."
    }
}

function Assert-SafeSshTarget([string]$Name, [string]$Value) {
    if ($Value.StartsWith("-") -or $Value -match '[\s&|;<>^"`$%]') {
        throw "$Name is not a valid SSH target."
    }
}

Assert-SafeSshTarget "JumpHost" $JumpHost
Assert-SafeSshTarget "TargetHost" $TargetHost
Assert-SafeRemotePath "RemoteDir" $RemoteDir
Assert-SafeRemotePath "RemoteZip" $RemoteZip

$sshOpts = @(
    "-o", "BatchMode=yes",
    "-o", "IdentitiesOnly=yes",
    # Deployment requires a pre-registered host key in known_hosts.
    "-o", "StrictHostKeyChecking=yes",
    "-i", $SshKey,
    "-J", $JumpHost
)

& scp @sshOpts $zip "${TargetHost}:$RemoteZip"
if ($LASTEXITCODE -ne 0) {
    throw "scp DNNL zip failed with exit code $LASTEXITCODE."
}

$remoteCommand = "if not exist `"$RemoteDir`" mkdir `"$RemoteDir`" & tar -xf `"$RemoteZip`" -C `"$RemoteDir`" & `"$RemoteDir\Trackdub.Cli.exe`" providers list"

& ssh @sshOpts $TargetHost $remoteCommand
if ($LASTEXITCODE -ne 0) {
    throw "Remote DNNL deploy/providers list failed with exit code $LASTEXITCODE."
}
