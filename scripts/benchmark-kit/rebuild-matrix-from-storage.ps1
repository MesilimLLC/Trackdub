<#
.SYNOPSIS
    Sync multi-machine evidence runs from Azure Blob Storage (or use -LocalRunsDir),
    verify every run's SHA256SUMS.txt, rebuild the single canonical compatibility matrix,
    and optionally upload the matrix snapshot with --overwrite=false.
#>
[CmdletBinding()]
param(
    [string]$OutputDir = "./matrix-out",
    [string]$LocalRunsDir = "",
    [string]$StorageUrl = $env:TRACKDUB_EVIDENCE_STORAGE_URL,
    [string]$SasToken = $(if ($env:TRACKDUB_EVIDENCE_SAS_TOKEN) { $env:TRACKDUB_EVIDENCE_SAS_TOKEN } else { $env:TRACKDUB_EVIDENCE_SAS }),
    [string]$GitSha = "",
    [switch]$UploadMatrix
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$exe = Join-Path $PSScriptRoot "Trackdub.Benchmarks.DevHost.exe"
$dll = Join-Path $PSScriptRoot "Trackdub.Benchmarks.DevHost.dll"
if (-not (Test-Path $exe) -and -not (Test-Path $dll)) {
    throw "Trackdub.Benchmarks.DevHost not found in $PSScriptRoot"
}

if ([string]::IsNullOrWhiteSpace($GitSha)) {
    $GitSha = try { (& git rev-parse --short HEAD 2>$null).Trim() } catch { "nogit" }
    if ([string]::IsNullOrWhiteSpace($GitSha)) { $GitSha = "nogit" }
}

if (-not [string]::IsNullOrWhiteSpace($StorageUrl) -and $StorageUrl.Contains("?")) {
    $parts = $StorageUrl.Split("?", 2)
    $StorageUrl = $parts[0]
    if ([string]::IsNullOrWhiteSpace($SasToken)) { $SasToken = $parts[1] }
}
$StorageUrl = if ($null -eq $StorageUrl) { "" } else { $StorageUrl.TrimEnd("/") }
$SasToken = if ($null -eq $SasToken) { "" } else { $SasToken.TrimStart("?") }

$tempRoot = ""
try {
    if (-not [string]::IsNullOrWhiteSpace($LocalRunsDir)) {
        $runsDir = (Resolve-Path -Path $LocalRunsDir).Path
    }
    else {
        if ([string]::IsNullOrWhiteSpace($StorageUrl) -or $StorageUrl.Contains("<account>")) {
            throw "Set -StorageUrl or TRACKDUB_EVIDENCE_STORAGE_URL."
        }
        if ([string]::IsNullOrWhiteSpace($SasToken)) {
            throw "Set -SasToken or TRACKDUB_EVIDENCE_SAS_TOKEN."
        }
        if (-not (Get-Command azcopy -ErrorAction SilentlyContinue)) {
            throw "azcopy is required to sync runs from storage."
        }
        $tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("trackdub-runs-" + [Guid]::NewGuid().ToString("N"))
        $runsDir = Join-Path $tempRoot "runs"
        New-Item -ItemType Directory -Path $runsDir -Force | Out-Null
        & azcopy sync "$StorageUrl/runs/?$SasToken" $runsDir --recursive
        if ($LASTEXITCODE -ne 0) { throw "azcopy sync failed with exit code $LASTEXITCODE" }
    }

    $sumsFiles = @(Get-ChildItem -Path $runsDir -Recurse -Filter "SHA256SUMS.txt" -File | Sort-Object FullName)
    foreach ($sf in $sumsFiles) {
        $dir = $sf.DirectoryName
        foreach ($line in (Get-Content -Path $sf.FullName)) {
            if ([string]::IsNullOrWhiteSpace($line)) { continue }
            $parts = $line -split '\s+', 2
            $expected = $parts[0].ToLowerInvariant()
            $rel = $parts[1].Trim()
            $target = Join-Path $dir $rel
            if (-not (Test-Path $target)) { throw "Missing checksummed file: $target" }
            $actual = (Get-FileHash -Path $target -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actual -ne $expected) { throw "SHA-256 mismatch for $target" }
        }
    }
    Write-Host "Verified $($sumsFiles.Count) run directory checksum file(s)."

    New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
    if (Test-Path $exe) {
        & $exe catalog-matrix --evidence-dir $runsDir --output-dir $OutputDir
    }
    else {
        & dotnet $dll catalog-matrix --evidence-dir $runsDir --output-dir $OutputDir
    }
    if ($LASTEXITCODE -ne 0) { throw "catalog-matrix failed with exit code $LASTEXITCODE" }

    if ($UploadMatrix) {
        if ([string]::IsNullOrWhiteSpace($StorageUrl) -or $StorageUrl.Contains("<account>")) {
            throw "Set -StorageUrl or TRACKDUB_EVIDENCE_STORAGE_URL for -UploadMatrix."
        }
        if ([string]::IsNullOrWhiteSpace($SasToken)) {
            throw "Set -SasToken or TRACKDUB_EVIDENCE_SAS_TOKEN for -UploadMatrix."
        }
        if (-not (Get-Command azcopy -ErrorAction SilentlyContinue)) {
            throw "azcopy is required for -UploadMatrix."
        }
        $ts = (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
        $dest = "$StorageUrl/matrices/$ts-$GitSha"
        & azcopy copy (Join-Path $OutputDir "compatibility-matrix.*") "$dest/?$SasToken" --overwrite=false --put-md5 --check-length=true
        if ($LASTEXITCODE -ne 0) { throw "azcopy matrix upload failed with exit code $LASTEXITCODE" }
        Write-Host "Matrix snapshot uploaded: $dest/"
    }
}
finally {
    if (-not [string]::IsNullOrWhiteSpace($tempRoot) -and (Test-Path $tempRoot)) {
        Remove-Item -Path $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
