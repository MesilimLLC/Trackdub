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
$RepoRoot = (Resolve-Path ([System.IO.Path]::Combine($scriptRoot, "..", ".."))).Path

if (-not $OutputRoot) {
    $OutputRoot = Join-Path ([System.IO.Path]::GetTempPath()) "trackdub-dnnl-$RuntimeIdentifier"
}

$OutputRoot = $PSCmdlet.GetUnresolvedProviderPathFromPSPath($OutputRoot)
$outputRootPathRoot = [System.IO.Path]::GetPathRoot($OutputRoot)
if ($OutputRoot.Length -gt $outputRootPathRoot.Length) {
    $OutputRoot = $OutputRoot.TrimEnd([char[]]@([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar))
}
if ([string]::IsNullOrWhiteSpace($OutputRoot)) {
    throw "-OutputRoot is invalid."
}
$zip = "$OutputRoot.zip"

$nativeDir = [System.IO.Path]::Combine([System.IO.Path]::Combine($RepoRoot, "src", "Trackdub.OnnxRuntime.Dnnl.Native", "runtimes"), $RuntimeIdentifier, "native")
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

if (Test-Path -LiteralPath $OutputRoot -PathType Leaf) {
    throw "-OutputRoot exists and is not a directory: $OutputRoot"
}

$outputRootMarker = Join-Path $OutputRoot ".trackdub-dnnl-publish"
if (Test-Path -LiteralPath $OutputRoot) {
    $resolvedOutputRoot = (Resolve-Path -LiteralPath $OutputRoot).Path
    $resolvedOutputRoot = $resolvedOutputRoot.TrimEnd([char[]]@([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar))
    $pathRoot = [System.IO.Path]::GetPathRoot($resolvedOutputRoot)
    $homeFull = [System.IO.Path]::GetFullPath($HOME)
    $repoFull = [System.IO.Path]::GetFullPath($RepoRoot)
    if ($resolvedOutputRoot -eq $pathRoot -or $resolvedOutputRoot -eq $homeFull) {
        throw "-OutputRoot must not be a filesystem root or the home directory."
    }
    if ($resolvedOutputRoot -eq $repoFull -or $repoFull.StartsWith($resolvedOutputRoot + [System.IO.Path]::DirectorySeparatorChar)) {
        throw "-OutputRoot must not be or contain the repository."
    }
    if (-not (Test-Path -LiteralPath $outputRootMarker -PathType Leaf)) {
        throw "-OutputRoot exists but is not a previous DNNL publish directory. Choose another path or delete it manually."
    }
    Remove-Item -LiteralPath $OutputRoot -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null
New-Item -ItemType File -Force -Path $outputRootMarker | Out-Null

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
$archiveInputs = @(Get-ChildItem -LiteralPath $OutputRoot -Force |
    Where-Object { $_.Name -ne ".trackdub-dnnl-publish" } |
    ForEach-Object { $_.FullName })
if ($archiveInputs.Count -eq 0) {
    throw "Publish output is empty: $OutputRoot"
}
Compress-Archive -LiteralPath $archiveInputs -DestinationPath $zip -Force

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
    if ($Value -match '[&|;<>^"`$%!\x00-\x1F\x7F]') {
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
