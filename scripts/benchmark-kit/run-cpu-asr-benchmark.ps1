<#
.SYNOPSIS
Noninteractive, idempotent, bounded portable CPU ASR benchmark bootstrap (Windows).
Runs without a Trackdub source checkout or .NET SDK.
#>
param(
    [string]$Model = "whisper-tiny",
    [string]$Variant = "",
    [ValidateSet("smoke", "quick", "full")]
    [string]$Profile = "quick",
    [string]$OutputDir = ".\results",
    [string]$ModelCacheDir = ".\model-cache",
    [string]$FixturePath = "",
    [string]$FixtureSha256 = "16352ac5560f521531351ab44febc794b9f937e73b10725b0306cf5c6addf5a7",
    [string]$EvalManifestPath = "",
    [string]$MirrorBaseUrl = "",
    [switch]$Acquire,
    [int]$TimeoutSeconds = 600,
    [int]$MaxCacheGb = 20
)

$ErrorActionPreference = "Stop"
$KitDir = $PSScriptRoot
$RunnerExe = Join-Path $KitDir "Trackdub.Benchmarks.DevHost.exe"
if (-not (Test-Path $RunnerExe)) {
    throw "Runner executable not found at $RunnerExe"
}

if ([string]::IsNullOrWhiteSpace($FixturePath)) {
    $FixturePath = Join-Path $KitDir "fixtures\source.wav"
}
if ([string]::IsNullOrWhiteSpace($EvalManifestPath)) {
    $EvalManifestPath = Join-Path $KitDir "fixtures\eval-manifest.json"
}

New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
New-Item -ItemType Directory -Path $ModelCacheDir -Force | Out-Null

# Enforce storage budget before attempting any model download.
if ($Acquire) {
    $cacheBytes = (Get-ChildItem -Path $ModelCacheDir -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
    if (-not $cacheBytes) { $cacheBytes = 0 }
    $maxBytes = [int64]$MaxCacheGb * 1GB
    if ($cacheBytes -ge $maxBytes) {
        throw "Model cache ($cacheBytes bytes) already meets or exceeds MaxCacheGb ($MaxCacheGb GB). Refusing download."
    }
}

$previousMirror = $env:TRACKDUB_MODEL_MIRROR_BASE_URL
try {
    if (-not [string]::IsNullOrWhiteSpace($MirrorBaseUrl)) {
        # Never print MirrorBaseUrl because it may carry a scoped SAS query token.
        $env:TRACKDUB_MODEL_MIRROR_BASE_URL = $MirrorBaseUrl
        Write-Host "Using configured private mirror override (URL redacted)."
    }

    Write-Host "Step 1/3: Probing host hardware and runtime..."
    & $RunnerExe probe --output (Join-Path $OutputDir "probe.json") --format both
    if ($LASTEXITCODE -ne 0) {
        throw "probe failed with exit code $LASTEXITCODE"
    }

    Write-Host "Step 2/3: Running CPU ASR benchmark ($Model, profile=$Profile)..."
    $benchArgs = @(
        "asr-bench", $FixturePath,
        "--output", $OutputDir,
        "--model", $Model,
        "--provider", "cpu",
        "--profile", $Profile,
        "--sha256", $FixtureSha256,
        "--fixture-id", "cloud-poc-en-v1",
        "--fixture-license", "CC0-1.0",
        "--source-language", "en",
        "--model-cache-directory", $ModelCacheDir,
        "--timeout-seconds", $TimeoutSeconds.ToString()
    )
    if (-not [string]::IsNullOrWhiteSpace($Variant)) {
        $benchArgs += @("--variant", $Variant)
    }
    if (Test-Path $EvalManifestPath) {
        $benchArgs += @("--quality-eval-set", $EvalManifestPath)
    }
    if ($Acquire) {
        $benchArgs += "--acquire"
    }

    & $RunnerExe @benchArgs
    $benchExit = $LASTEXITCODE

    Write-Host "Step 3/3: Generating compatibility matrix..."
    & $RunnerExe catalog-matrix --evidence-dir $OutputDir --output-dir (Join-Path $OutputDir "catalog")
    if ($LASTEXITCODE -ne 0) {
        throw "catalog-matrix failed with exit code $LASTEXITCODE"
    }

    exit $benchExit
}
finally {
    $env:TRACKDUB_MODEL_MIRROR_BASE_URL = $previousMirror
}
