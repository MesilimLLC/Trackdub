#Requires -Version 7.0
<#
.SYNOPSIS
    Audit Trackdub's non-generative ONNX models using winml analyze.

.DESCRIPTION
    Reads bundled-models.manifest.json, resolves cached non-generative ONNX components,
    runs bounded `winml analyze --ep all --device all -f json` (plus local ONNX metadata
    inspection), and emits build/winml-audit/compatibility-matrix.json and .md.

.EXAMPLE
    .\tools\winml\Audit-NonGenModels.ps1
    .\tools\winml\Audit-NonGenModels.ps1 -Wave All
    .\tools\winml\Audit-NonGenModels.ps1 -ModelId InsightFace/scrfd-500m -CheckOptim
#>
[CmdletBinding()]
param(
    [ValidateSet('Wave1', 'Wave2', 'All')]
    [string] $Wave = 'Wave1',
    [string[]] $ModelId,
    [string] $OutputDir = 'build/winml-audit',
    [int] $PerModelTimeoutSeconds = 90,
    [switch] $CheckOptim
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

. (Join-Path $PSScriptRoot 'WinmlCommon.ps1')

function Invoke-BoundedProcess {
    param(
        [Parameter(Mandatory)] [string] $FilePath,
        [Parameter(Mandatory)] [string[]] $Arguments,
        [int] $TimeoutSeconds = 90
    )

    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = $FilePath
    foreach ($a in $Arguments) { $psi.ArgumentList.Add($a) }
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true

    $proc = [System.Diagnostics.Process]::Start($psi)
    $stdoutTask = $proc.StandardOutput.ReadToEndAsync()
    $stderrTask = $proc.StandardError.ReadToEndAsync()

    if (-not $proc.WaitForExit($TimeoutSeconds * 1000)) {
        try { $proc.Kill($true) }
        catch { Write-Warning "Failed to kill timed-out process: $($_.Exception.Message)" }
        # Wait for termination and drain whatever was already captured so the timeout
        # path keeps its diagnostics instead of returning empty stdout/stderr.
        try { $proc.WaitForExit(5000) | Out-Null } catch { Write-Warning "Timed-out process did not exit promptly: $($_.Exception.Message)" }
        $timedOutStdout = ''
        $timedOutStderr = "Timed out after $TimeoutSeconds seconds."
        try { $timedOutStdout = $stdoutTask.GetAwaiter().GetResult() } catch { Write-Warning "Failed to drain stdout of timed-out process: $($_.Exception.Message)" }
        try {
            $drainedStderr = $stderrTask.GetAwaiter().GetResult()
            if ($drainedStderr) { $timedOutStderr = "$timedOutStderr`n$drainedStderr" }
        }
        catch { Write-Warning "Failed to drain stderr of timed-out process: $($_.Exception.Message)" }
        return [pscustomobject]@{ timed_out = $true; exit_code = $null; stdout = $timedOutStdout; stderr = $timedOutStderr }
    }

    return [pscustomobject]@{ timed_out = $false; exit_code = $proc.ExitCode; stdout = $stdoutTask.GetAwaiter().GetResult(); stderr = $stderrTask.GetAwaiter().GetResult() }
}

function Save-OnnxInspectLog {
    param(
        [Parameter(Mandatory)] [string] $PythonExe,
        [Parameter(Mandatory)] [string] $OnnxPath,
        [Parameter(Mandatory)] [string] $LogPath
    )

    $onnxProbe = @'
import sys, onnx
m = onnx.load(sys.argv[1], load_external_data=False)
print("opsets:", ", ".join(f"{o.domain or 'ai.onnx'}:{o.version}" for o in m.opset_import))
print("nodes:", len(m.graph.node))
print("inputs:", ", ".join(i.name for i in m.graph.input))
print("outputs:", ", ".join(o.name for o in m.graph.output))
'@
    $inspectOut = & $PythonExe -c $onnxProbe $OnnxPath 2>&1
    ($inspectOut | ForEach-Object { "$_" }) | Set-Content -LiteralPath $LogPath -Encoding UTF8
    return $LASTEXITCODE
}

function Get-RecommendedPath {
    param([Parameter(Mandatory)] [object] $ManifestEntry)
    $opt = Get-OptionalProp -Obj $ManifestEntry -Name 'optimization'
    if (Get-OptionalProp -Obj $opt -Name 'olive') { return 'olive-recipe / auto-optimize' }
    return 'auto-optimize -> premade-hf-variant or olive-recipe'
}

function Get-AuditStatus {
    param([Parameter(Mandatory)] [object] $Result)
    if ($Result.timed_out) { return 'timed_out' }
    if ($Result.exit_code -eq 0) { return 'full_support' }
    if ($Result.exit_code -eq 1) { return 'partial_support' }
    return 'error'
}

function Build-AnalyzeArgs {
    param(
        [Parameter(Mandatory)] [string] $CompFull,
        [Parameter(Mandatory)] [string] $AnalyzeJson,
        [Parameter(Mandatory)] [object] $Ctx
    )

    $analyzeArguments = @('analyze', '-m', $CompFull, '--no-color')
    if ($Ctx.cli_caps.ep_flag) { $analyzeArguments += @('--ep', 'all', '--device', 'all') }
    if ($Ctx.cli_caps.json_flag) { $analyzeArguments += @('-f', 'json', '-o', $AnalyzeJson, '--overwrite') }
    if ($Ctx.check_optim -and $Ctx.cli_caps.check_optim) { $analyzeArguments += '--check-optim' }
    return $analyzeArguments
}

function Invoke-ModelComponentAudit {
    param(
        [Parameter(Mandatory)] [object] $Model,
        [Parameter(Mandatory)] [string] $ComponentRel,
        [Parameter(Mandatory)] [object] $Ctx
    )

    $compFull = Join-Path $Model.cache_dir ($ComponentRel -replace '/', '\')
    $slug = ("{0}__{1}" -f $Model.model_id, $ComponentRel) -replace '[^a-zA-Z0-9._-]', '_'
    if (-not (Test-Path -LiteralPath $compFull)) {
        return [pscustomobject]@{
            model_id = $Model.model_id; wave = $Model.wave; task = $Model.task; engine_family = $Model.engine_family
            component = $ComponentRel; status = 'not_downloaded'; sha256 = $null; commercial_use_verified = $Model.commercial_use_verified
            recommended_path = "Run: dotnet run --project src/Trackdub.Tools -- ingest --model $($Model.model_id)"
            inspect_exit_code = $null; analyze_exit_code = $null; inspect_log = $null; analyze_log = $null; analyze_json = $null
        }
    }

    Write-Host "Auditing $($Model.model_id) :: $ComponentRel..."
    $inspectLog = Join-Path $Ctx.logs_dir "$slug.inspect.txt"
    $inspectExit = Save-OnnxInspectLog -PythonExe $Ctx.python_exe -OnnxPath $compFull -LogPath $inspectLog

    $analyzeLog = Join-Path $Ctx.logs_dir "$slug.analyze.txt"
    $analyzeJson = Join-Path $Ctx.logs_dir "$slug.analyze.json"
    $analyzeArguments = Build-AnalyzeArgs -CompFull $compFull -AnalyzeJson $analyzeJson -Ctx $Ctx

    $res = Invoke-BoundedProcess -FilePath $Ctx.winml_exe -Arguments $analyzeArguments -TimeoutSeconds $Ctx.timeout_seconds
    (($res.stdout, $res.stderr | Where-Object { $_ }) -join "`n") | Set-Content -LiteralPath $analyzeLog -Encoding UTF8

    # A timed-out (or failed) analyze may leave a partially written analyze_json behind;
    # never link it as a valid artifact. Only a clean exit keeps the JSON.
    $analyzeJsonLinked = $null
    if (Test-Path -LiteralPath $analyzeJson) {
        if (-not $res.timed_out -and $res.exit_code -eq 0) {
            $analyzeJsonLinked = [System.IO.Path]::GetRelativePath($Ctx.output_dir, $analyzeJson).Replace('\', '/')
        }
        else {
            Remove-Item -LiteralPath $analyzeJson -Force -ErrorAction SilentlyContinue
        }
    }

    return [pscustomobject]@{
        model_id = $Model.model_id; wave = $Model.wave; task = $Model.task; engine_family = $Model.engine_family
        component = $ComponentRel; status = (Get-AuditStatus -Result $res); sha256 = (Get-FileHash -LiteralPath $compFull -Algorithm SHA256).Hash.ToLowerInvariant()
        commercial_use_verified = $Model.commercial_use_verified; recommended_path = (Get-RecommendedPath -ManifestEntry $Model.manifest_entry)
        inspect_exit_code = $inspectExit; analyze_exit_code = $res.exit_code
        inspect_log = [System.IO.Path]::GetRelativePath($Ctx.output_dir, $inspectLog).Replace('\', '/')
        analyze_log = [System.IO.Path]::GetRelativePath($Ctx.output_dir, $analyzeLog).Replace('\', '/')
        analyze_json = $analyzeJsonLinked
    }
}

function Write-AuditMatrixOutputs {
    param(
        [Parameter(Mandatory)] [object] $Matrix,
        [Parameter(Mandatory)] [string] $OutputDir
    )

    $jsonPath = Join-Path $OutputDir 'compatibility-matrix.json'
    $mdPath = Join-Path $OutputDir 'compatibility-matrix.md'
    $Matrix | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $jsonPath -Encoding UTF8

    $mdLines = [System.Collections.Generic.List[string]]::new()
    $mdLines.Add("# WinML Non-Generative Compatibility Matrix ($($Matrix.wave))")
    $mdLines.Add("")
    $mdLines.Add("Generated: $($Matrix.timestamp_utc)")
    $mdLines.Add("")
    $mdLines.Add("| Model ID | Wave | Task | Component | Status | Inspect | Analyze | Next Step / Recommended Path |")
    $mdLines.Add("|---|---|---|---|---|---|---|---|")
    foreach ($e in $Matrix.entries) {
        $insp = if ($null -ne $e.inspect_exit_code) { "$($e.inspect_exit_code)" } else { "-" }
        $ana = if ($null -ne $e.analyze_exit_code) { "$($e.analyze_exit_code)" } else { "-" }
        $mdLines.Add("| ``$($e.model_id)`` | $($e.wave) | $($e.task) | ``$($e.component)`` | $($e.status) | $insp | $ana | $($e.recommended_path) |")
    }
    $mdLines.Add("")
    $mdLines.Add('## Host `winml sys --list-device --list-ep`')
    $mdLines.Add('```text')
    $mdLines.Add($Matrix.host_sys_output.Trim())
    $mdLines.Add('```')
    $mdLines | Set-Content -LiteralPath $mdPath -Encoding UTF8

    Write-Host "`nAudit complete:`n  JSON: $jsonPath`n  MD:   $mdPath"
}

function Invoke-AuditNonGenModels {
    $repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
    $winmlExe = Ensure-WinmlEnvironment
    $resolvedOutputDir = if ([System.IO.Path]::IsPathRooted($OutputDir)) { $OutputDir } else { Join-Path $repoRoot $OutputDir }
    $logsDir = Join-Path $resolvedOutputDir 'logs'
    New-Item -ItemType Directory -Force -Path $logsDir | Out-Null

    $analyzeHelp = (& $winmlExe analyze --help 2>&1) -join "`n"
    $sysOutput = (& $winmlExe sys --list-device --list-ep 2>&1) -join "`n"
    $ctx = [pscustomobject]@{
        winml_exe       = $winmlExe
        python_exe      = Get-WinmlPythonPath
        output_dir      = $resolvedOutputDir
        logs_dir        = $logsDir
        timeout_seconds = $PerModelTimeoutSeconds
        check_optim     = [bool]$CheckOptim
        cli_caps        = [pscustomobject]@{
            check_optim = ($analyzeHelp -match '--check-optim')
            ep_flag     = ($analyzeHelp -match '(^|\s)--ep(\s|,|=)')
            json_flag   = ($analyzeHelp -match '-f, --format \[text\|json\]')
        }
    }

    $entries = [System.Collections.Generic.List[object]]::new()
    foreach ($m in (Get-TrackdubNonGenerativeModels -RepoRoot $repoRoot -Wave $Wave -ModelIdFilter $ModelId)) {
        foreach ($compRel in $m.components) {
            $entries.Add((Invoke-ModelComponentAudit -Model $m -ComponentRel $compRel -Ctx $ctx))
        }
    }

    $matrix = [pscustomobject]@{
        timestamp_utc              = (Get-Date).ToUniversalTime().ToString('o')
        wave                       = $Wave
        per_model_timeout_seconds  = $PerModelTimeoutSeconds
        analyze_supports_ep_flag   = $ctx.cli_caps.ep_flag
        analyze_supports_check_opt = $ctx.cli_caps.check_optim
        host_sys_output            = $sysOutput
        entries                    = $entries
    }
    Write-AuditMatrixOutputs -Matrix $matrix -OutputDir $resolvedOutputDir
}

Invoke-AuditNonGenModels
