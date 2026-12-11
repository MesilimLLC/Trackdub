#Requires -Version 7.0
<#
.SYNOPSIS
    Stage an isolated run directory and baseline artifacts for the auto-optimize skill.

.DESCRIPTION
    Verifies the target EP is registered on this machine via `winml sys --list-ep`, creates
    build/winml-autoopt/<model-slug>/<ep>/<timestamp>/ with run_context.json, and captures
    baseline inspect/analyze/(perf) outputs for the auto-optimize skill loop.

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
$epRegistered = $sysEpOutput -match "(?i)\b$TargetEp"
if (-not $epRegistered -and -not $SkipPerfBaseline) {
    throw "Target EP '$TargetEp' is not registered on this host (winml sys --list-ep). Run on target hardware or pass -SkipPerfBaseline for static staging only."
}

$modelSlug = $ModelId -replace '[^a-zA-Z0-9._-]', '_'
$runId = (Get-Date).ToUniversalTime().ToString('yyyyMMdd-HHmmss')
$resolvedRoot = if ([System.IO.Path]::IsPathRooted($OutputRoot)) { $OutputRoot } else { Join-Path $RepoRoot $OutputRoot }
$runDir = Join-Path $resolvedRoot "$modelSlug\$TargetEp\$runId"
New-Item -ItemType Directory -Force -Path $runDir | Out-Null

$sha256 = (Get-FileHash -LiteralPath $compFull -Algorithm SHA256).Hash.ToLowerInvariant()
$winmlVer = (& $winmlExe --version 2>&1) -join ' '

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
(& $pythonExe -c $onnxProbe $compFull 2>&1) | Set-Content -LiteralPath (Join-Path $runDir 'baseline_inspect.txt') -Encoding UTF8

$analyzeHelp = (& $winmlExe analyze --help 2>&1) -join "`n"
$analyzeArgs = @('analyze', '-m', $compFull)
if ($analyzeHelp -match '--check-optim') { $analyzeArgs += '--check-optim' }
if ($analyzeHelp -match '(^|\s)--ep(\s|,|=)') { $analyzeArgs += @('--ep', $TargetEp) }
(& $winmlExe @analyzeArgs 2>&1) | Set-Content -LiteralPath (Join-Path $runDir 'baseline_analyze.txt') -Encoding UTF8

if (-not $SkipPerfBaseline) {
    $perfHelp = (& $winmlExe perf --help 2>&1) -join "`n"
    $perfArgs = @('perf', '-m', $compFull)
    if ($perfHelp -match '(^|\s)--ep(\s|,|=)') { $perfArgs += @('--ep', $TargetEp) }
    if ($perfHelp -match '(^|\s)-o(\s|,)' -or $perfHelp -match '--output') {
        $perfArgs += @('--output-dir', (Join-Path $runDir 'baseline_perf'))
    }
    (& $winmlExe @perfArgs 2>&1) | Set-Content -LiteralPath (Join-Path $runDir 'baseline_perf.txt') -Encoding UTF8
}

Write-Host "Staged auto-optimize run directory: $runDir"
