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
    .\tools\winml\Invoke-AutoOptimizeRun.ps1 -ModelId onnx-community/silero-vad -TargetEp qnn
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

function Get-WinmlProviderName {
    param([Parameter(Mandatory)] [string] $Ep)
    $names = @{
        qnn      = 'QNNExecutionProvider'
        openvino = 'OpenVINOExecutionProvider'
        vitisai  = 'VitisAIExecutionProvider'
        dml      = 'DmlExecutionProvider'
        cpu      = 'CPUExecutionProvider'
    }
    return $names[$Ep.ToLowerInvariant()]
}

function Test-WinmlProviderEntryUsable {
    param([System.Collections.IDictionary] $Entry)
    # Allowlist, not denylist: winml-cli marks the entry it actually loads "primary" (lower
    # precedence duplicates are "shadowed"); any other or missing status is not usable.
    if ([string]$Entry['status'] -ne 'primary') { return $false }
    $devices = @($Entry['devices'] | Where-Object { $_ })
    return $devices.Count -gt 0
}

function Test-EpRegistered {
    param(
        [Parameter(Mandatory)] [AllowEmptyString()] [string] $SysJson,
        [Parameter(Mandatory)] [string] $Ep
    )

    # `winml sys --list-ep` lists providers by canonical name (QNNExecutionProvider), so
    # the alias is mapped first; a provider counts only with a usable entry that reports
    # at least one device.
    $providers = ($SysJson | ConvertFrom-Json -AsHashtable)['executionProviders']
    if (-not $providers) { return $false }
    $provider = $providers[[string](Get-WinmlProviderName -Ep $Ep)]
    $entries = if ($provider) { $provider['entries'] } else { @() }
    $usable = @($entries | Where-Object { Test-WinmlProviderEntryUsable -Entry $_ })
    return $usable.Count -gt 0
}

function New-AnalyzeArguments {
    param([string] $Help, [string] $ModelPath)
    $arguments = @('analyze', '-m', $ModelPath)
    if ($Help -match '--check-optim') { $arguments += '--check-optim' }
    if ($Help -match '(^|\s)--ep(\s|,|=)') { $arguments += @('--ep', $TargetEp) }
    # Static staging may target an EP this host cannot load; the default "auto" device needs a
    # local binding, so analyze every rule-backed device instead. Hardware baselines keep auto.
    if ($SkipPerfBaseline -and $Help -match '(^|\s)--device(\s|,|=)') { $arguments += @('--device', 'all') }
    return $arguments
}

function Invoke-WinmlStep {
    param(
        [Parameter(Mandatory)] [string] $WinmlExe,
        [Parameter(Mandatory)] [string[]] $StepArgs,
        [Parameter(Mandatory)] [string] $LogPath,
        [int[]] $AllowedExitCodes = @(0)
    )

    $StepName = $StepArgs[0]

    $output = & $WinmlExe @StepArgs 2>&1
    $exitCode = $LASTEXITCODE
    ($output | ForEach-Object { "$_" }) | Set-Content -LiteralPath $LogPath -Encoding UTF8
    if ($exitCode -notin $AllowedExitCodes) {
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
    throw "Model component not found in cache: $compFull`nDownload with: dotnet run --project src/Trackdub.Cli -- models download $ModelId"
}

$sysEpOutput = (& $winmlExe sys --list-ep --format json 2>$null) -join "`n"
$sysEpExit = $LASTEXITCODE
if ($sysEpExit -ne 0) {
    throw "winml sys --list-ep --format json failed with exit code $sysEpExit. Output:`n$sysEpOutput"
}
$epRegistered = Test-EpRegistered -SysJson $sysEpOutput -Ep $TargetEp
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
$analyzeArgs = New-AnalyzeArguments -Help $analyzeHelp -ModelPath $compFull
# analyze exits 1 for partial support (some unsupported operators), which is exactly the
# case auto-optimize exists for; only other nonzero codes are failures.
Invoke-WinmlStep -WinmlExe $winmlExe -StepArgs $analyzeArgs -LogPath (Join-Path $runDir 'baseline_analyze.txt') -AllowedExitCodes @(0, 1) | Out-Null

if (-not $SkipPerfBaseline) {
    $perfHelp = (& $winmlExe perf --help 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { throw "winml perf --help failed with exit code $LASTEXITCODE." }
    $perfArgs = @('perf', '-m', $compFull)
    if ($perfHelp -match '(^|\s)--ep(\s|,|=)') { $perfArgs += @('--ep', $TargetEp) }
    if ($perfHelp -match '(^|\s)--output(\s|,|=)') {
        $perfArgs += @('--output', (Join-Path $runDir 'baseline_perf.json'))
    }
    Invoke-WinmlStep -WinmlExe $winmlExe -StepArgs $perfArgs -LogPath (Join-Path $runDir 'baseline_perf.txt') | Out-Null
}

Write-Host "Staged auto-optimize run directory: $runDir"
