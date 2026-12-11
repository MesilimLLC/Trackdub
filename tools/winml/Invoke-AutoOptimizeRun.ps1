#Requires -Version 7.0
<#
.SYNOPSIS
    Stage an isolated run directory and baseline artifacts for the auto-optimize skill.

.DESCRIPTION
    Verifies the target EP is registered on this machine via `winml sys --list-ep`, creates
    build/winml-autoopt/<model-slug>/<ep>/<timestamp>-<guid>/ with run_context.json, and
    captures baseline inspect/analyze/(perf) outputs for the auto-optimize skill loop.
    Native exit codes are checked after every winml invocation; a failed baseline step
    fails the script instead of staging a directory that looks successful.

.EXAMPLE
    .\tools\winml\Invoke-AutoOptimizeRun.ps1 -ModelId InsightFace/scrfd-500m -TargetEp qnn
    .\tools\winml\Invoke-AutoOptimizeRun.ps1 -ModelId onnx-community/silero-vad -TargetEp cpu
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string] $ModelId,

    [Parameter(Mandatory = $true)]
    [ValidateSet('qnn', 'openvino', 'vitisai', 'dml', 'cpu')]
    [string] $TargetEp,

    [string] $Component,
    [string] $Goal = 'latency',
    [string] $OutputRoot = 'build/winml-autoopt',
    [switch] $SkipPerfBaseline
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

. (Join-Path $PSScriptRoot 'WinmlCommon.ps1')

function Test-EpRegistered {
    param(
        [Parameter(Mandatory)] [string] $SysOutput,
        [Parameter(Mandatory)] [string] $Ep
    )

    # Exact EP identifier lines only: a line such as "QNN provider not available" must
    # not satisfy registration. Escape the EP so future values with regex
    # metacharacters (e.g. trt+rtx, openvino.gpu) cannot silently mismatch.
    $escaped = [Regex]::Escape($Ep)
    foreach ($line in ($SysOutput -split "`r?`n")) {
        if ($line -match "(?i)^\s*$escaped\b" -and $line -notmatch '(?i)not available|not registered|unavailable') {
            return $true
        }
        if ($line -match "(?i)\b$escaped\b\s*[:=]") { return $true }
    }
    return $false
}

function Invoke-WinmlStep {
    param(
        [Parameter(Mandatory)] [string] $WinmlExe,
        [Parameter(Mandatory)] [string[]] $StepArgs,
        [Parameter(Mandatory)] [string] $LogPath,
        [Parameter(Mandatory)] [string] $StepName
    )

    $output = & $WinmlExe @StepArgs 2>&1
    $exitCode = $LASTEXITCODE
    ($output | ForEach-Object { "$_" }) | Set-Content -LiteralPath $LogPath -Encoding UTF8
    if ($exitCode -ne 0) {
        throw "winml $StepName failed with exit code $exitCode. See $LogPath."
    }
    return $exitCode
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$winmlExe = Ensure-WinmlEnvironment
$models = @(Get-TrackdubNonGenerativeModels -RepoRoot $RepoRoot -Wave All -ModelIdFilter @($ModelId))
if ($models.Count -eq 0) {
    throw "Model '$ModelId' is not in Trackdub's non-generative winml-cli scope."
}

$m = $models[0]
$compRel = if ($Component) { $Component } else { $m.benchmark_entry }
$compFull = Join-Path $m.cache_dir ($compRel -replace '/', '\')
if (-not (Test-Path -LiteralPath $compFull)) {
    throw "Model component not found in cache: $compFull`nDownload with: dotnet run --project src/Trackdub.Tools -- ingest --model $ModelId"
}

$sysEpOutput = (& $winmlExe sys --list-ep 2>&1) -join "`n"
$sysEpExit = $LASTEXITCODE
if ($sysEpExit -ne 0) {
    throw "winml sys --list-ep failed with exit code $sysEpExit. Output:`n$sysEpOutput"
}
$epRegistered = Test-EpRegistered -SysOutput $sysEpOutput -Ep $TargetEp
if (-not $epRegistered -and -not $SkipPerfBaseline) {
    throw "Target EP '$TargetEp' is not registered on this host (winml sys --list-ep). Run on target hardware or pass -SkipPerfBaseline for static staging only."
}

$modelSlug = $ModelId -replace '[^a-zA-Z0-9._-]', '_'
$timestamp = (Get-Date).ToUniversalTime().ToString('yyyyMMdd-HHmmss')
$resolvedRoot = if ([System.IO.Path]::IsPathRooted($OutputRoot)) { $OutputRoot } else { Join-Path $RepoRoot $OutputRoot }

# Collision-resistant run directory: one-second timestamps alone would let two runs in
# the same UTC second share (and overwrite) a directory.
$runDir = $null
for ($attempt = 0; $attempt -lt 5 -and -not $runDir; $attempt++) {
    $runId = "$timestamp-$([Guid]::NewGuid().ToString('N').Substring(0, 8))"
    $candidate = Join-Path $resolvedRoot "$modelSlug\$TargetEp\$runId"
    if (-not (Test-Path -LiteralPath $candidate)) {
        New-Item -ItemType Directory -Path $candidate | Out-Null
        $runDir = $candidate
    }
}
if (-not $runDir) { throw "Could not create a unique run directory under $resolvedRoot." }

$sha256 = (Get-FileHash -LiteralPath $compFull -Algorithm SHA256).Hash.ToLowerInvariant()
$winmlVer = (& $winmlExe --version 2>&1) -join ' '
if ($LASTEXITCODE -ne 0) { throw "winml --version failed with exit code $LASTEXITCODE." }

$context = [pscustomobject]@{
    timestamp_utc    = (Get-Date).ToUniversalTime().ToString('o')
    model_id         = $ModelId
    component        = $compRel
    model_path       = $compFull
    model_sha256     = $sha256
    target_ep        = $TargetEp
    ep_registered    = $epRegistered
    goal             = $Goal
    winml_exe        = $winmlExe
    winml_version    = $winmlVer
    run_dir          = $runDir
    sys_list_ep      = $sysEpOutput
}
$context | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $runDir 'run_context.json') -Encoding UTF8

Write-Host "Capturing baseline ONNX metadata & winml analyze in $runDir..."
$pythonExe = Get-WinmlPythonPath
$onnxProbe = @'
import sys, onnx
m = onnx.load(sys.argv[1], load_external_data=False)
opsets = ", ".join(f"{o.domain or 'ai.onnx'}:{o.version}" for o in m.opset_import)
print(f"opsets: {opsets}")
print(f"nodes: {len(m.graph.node)}")
'@
$inspectOutput = & $pythonExe -c $onnxProbe $compFull 2>&1
$inspectExit = $LASTEXITCODE
($inspectOutput | ForEach-Object { "$_" }) | Set-Content -LiteralPath (Join-Path $runDir 'baseline_inspect.txt') -Encoding UTF8
if ($inspectExit -ne 0) {
    throw "Baseline ONNX metadata probe failed with exit code $inspectExit. See baseline_inspect.txt in $runDir."
}

$analyzeHelp = (& $winmlExe analyze --help 2>&1) -join "`n"
if ($LASTEXITCODE -ne 0) { throw "winml analyze --help failed with exit code $LASTEXITCODE." }
$analyzeArgs = @('analyze', '-m', $compFull)
if ($analyzeHelp -match '--check-optim') { $analyzeArgs += '--check-optim' }
if ($analyzeHelp -match '(^|\s)--ep(\s|,|=)') { $analyzeArgs += @('--ep', $TargetEp) }
Invoke-WinmlStep -WinmlExe $winmlExe -StepArgs $analyzeArgs -LogPath (Join-Path $runDir 'baseline_analyze.txt') -StepName 'analyze' | Out-Null

if (-not $SkipPerfBaseline) {
    $perfHelp = (& $winmlExe perf --help 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { throw "winml perf --help failed with exit code $LASTEXITCODE." }
    $perfArgs = @('perf', '-m', $compFull)
    if ($perfHelp -match '(^|\s)--ep(\s|,|=)') { $perfArgs += @('--ep', $TargetEp) }
    if ($perfHelp -match '(^|\s)-o(\s|,)' -or $perfHelp -match '--output') {
        $perfArgs += @('--output-dir', (Join-Path $runDir 'baseline_perf'))
    }
    Invoke-WinmlStep -WinmlExe $winmlExe -StepArgs $perfArgs -LogPath (Join-Path $runDir 'baseline_perf.txt') -StepName 'perf' | Out-Null
}

Write-Host "Staged auto-optimize run directory: $runDir"
