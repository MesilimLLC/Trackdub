<#
.SYNOPSIS
    Upload one portable benchmark run folder to Azure Blob Storage with scoped SAS auth,
    strict no-overwrite protection, local SHA256SUMS.txt generation, and post-upload
    remote checksum verification.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$RunDir,
    [string]$RunId = "",
    [string]$StorageUrl = $env:TRACKDUB_EVIDENCE_STORAGE_URL,
    [string]$SasToken = $(if ($env:TRACKDUB_EVIDENCE_SAS_TOKEN) { $env:TRACKDUB_EVIDENCE_SAS_TOKEN } else { $env:TRACKDUB_EVIDENCE_SAS }),
    [string]$GpuSlug = "cpu",
    [string]$KitVersion = "dev",
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not (Test-Path -Path $RunDir -PathType Container)) {
    throw "RunDir must point to an existing directory: $RunDir"
}

$resolvedRunDir = (Resolve-Path -Path $RunDir).Path

if ([string]::IsNullOrWhiteSpace($RunId)) {
    $ts = (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
    $hostBytes = [System.Text.Encoding]::UTF8.GetBytes($env:COMPUTERNAME)
    $hostHash = ([System.BitConverter]::ToString([System.Security.Cryptography.SHA256]::HashData($hostBytes))).Replace("-", "").ToLowerInvariant().Substring(0, 8)
    $osSlug = if ($IsWindows) { "windows" } elseif ($IsLinux) { "linux" } elseif ($IsMacOS) { "macos" } else { "unknown" }
    $archSlug = [System.Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture.ToString().ToLowerInvariant()
    $gpuClean = ($GpuSlug.ToLowerInvariant() -replace '[^a-z0-9-]', '-').Trim('-')
    if ([string]::IsNullOrWhiteSpace($gpuClean)) { $gpuClean = "cpu" }
    $shortId = [Guid]::NewGuid().ToString("N").Substring(0, 8)
    $RunId = "$ts-$hostHash-$osSlug-$archSlug-$gpuClean-$KitVersion-$shortId"
}

if (-not [string]::IsNullOrWhiteSpace($StorageUrl) -and $StorageUrl.Contains("?")) {
    $parts = $StorageUrl.Split("?", 2)
    $StorageUrl = $parts[0]
    if ([string]::IsNullOrWhiteSpace($SasToken)) { $SasToken = $parts[1] }
}
$StorageUrl = if ($null -eq $StorageUrl) { "" } else { $StorageUrl.TrimEnd("/") }
$SasToken = if ($null -eq $SasToken) { "" } else { $SasToken.TrimStart("?") }

if ([string]::IsNullOrWhiteSpace($StorageUrl) -or $StorageUrl.Contains("<account>")) {
    throw "Set -StorageUrl or TRACKDUB_EVIDENCE_STORAGE_URL to a real Azure Blob container URL."
}
if ([string]::IsNullOrWhiteSpace($SasToken)) {
    throw "Set -SasToken or TRACKDUB_EVIDENCE_SAS_TOKEN (scoped read/create/write, no delete/overwrite)."
}

$jsonFiles = @(Get-ChildItem -Path $resolvedRunDir -Recurse -Filter "*.json" -File | Sort-Object FullName)
if ($jsonFiles.Count -eq 0) {
    throw "No .json evidence files found in $resolvedRunDir"
}

$checksumLines = foreach ($f in $jsonFiles) {
    $rel = [System.IO.Path]::GetRelativePath($resolvedRunDir, $f.FullName).Replace("\", "/")
    $hash = (Get-FileHash -Path $f.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash  $rel"
}
$sumsPath = Join-Path $resolvedRunDir "SHA256SUMS.txt"
Set-Content -Path $sumsPath -Value ($checksumLines | Sort-Object) -Encoding UTF8

$destBase = "$StorageUrl/runs/$RunId"
Write-Host "Run ID: $RunId"
Write-Host "Destination (SAS redacted): $destBase/"
Write-Host "Local files checksummed: $($jsonFiles.Count) JSON file(s)"

if ($DryRun) {
    Write-Host "DRY RUN: Verified local SHA256SUMS.txt; skipping remote HEAD check, upload, and remote verification."
    exit 0
}

if (-not (Get-Command azcopy -ErrorAction SilentlyContinue)) {
    throw "azcopy is required for upload and remote verification."
}

# Strict no-overwrite check via HEAD request.
$headUrl = "$destBase/SHA256SUMS.txt?$SasToken"
try {
    $null = Invoke-WebRequest -Method Head -Uri $headUrl -UseBasicParsing -ErrorAction Stop
    throw "Remote run already exists at $destBase/SHA256SUMS.txt (no-overwrite enforced)."
}
catch {
    $resp = $_.Exception.Response
    if ($null -eq $resp -or [int]$resp.StatusCode -ne 404) {
        if ($_.Exception.Message -like "*already exists*") { throw }
        $status = if ($null -ne $resp) { [int]$resp.StatusCode } else { "unknown" }
        throw "Unexpected HTTP status ($status) checking $destBase/SHA256SUMS.txt"
    }
}

& azcopy copy (Join-Path $resolvedRunDir "*") "$destBase/?$SasToken" `
    --recursive `
    --overwrite=false `
    --put-md5 `
    --check-length=true `
    --include-pattern="*.json;SHA256SUMS.txt"
if ($LASTEXITCODE -ne 0) {
    throw "azcopy upload failed with exit code $LASTEXITCODE"
}

$verifyDir = Join-Path ([System.IO.Path]::GetTempPath()) ("trackdub-verify-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $verifyDir -Force | Out-Null
try {
    & azcopy copy "$destBase/*?$SasToken" "$verifyDir/" --recursive --check-length=true
    if ($LASTEXITCODE -ne 0) {
        throw "azcopy verification download failed with exit code $LASTEXITCODE"
    }

    $remoteSums = Get-Content -Path (Join-Path $verifyDir "SHA256SUMS.txt")
    foreach ($line in $remoteSums) {
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        $parts = $line -split '\s+', 2
        $expected = $parts[0].ToLowerInvariant()
        $rel = $parts[1].Trim()
        $actualFile = Join-Path $verifyDir $rel
        if (-not (Test-Path $actualFile)) {
            throw "Remote verification failed: missing file $rel"
        }
        $actual = (Get-FileHash -Path $actualFile -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $expected) {
            throw "Remote verification failed: SHA-256 mismatch for $rel (expected $expected, got $actual)"
        }
    }
    Write-Host "Uploaded and remotely verified: $destBase/"
}
finally {
    if (Test-Path $verifyDir) {
        Remove-Item -Path $verifyDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
