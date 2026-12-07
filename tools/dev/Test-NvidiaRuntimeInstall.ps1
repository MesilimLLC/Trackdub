<#
.SYNOPSIS
  Manual real-hardware check of `trackdub providers nvidia-runtime install`.

.DESCRIPTION
  The unit tests serve the NVIDIA archives from a local server, so nothing has exercised the real
  downloads. Run this on a Windows machine with an NVIDIA GPU and a CUDA 13 capable driver.
  It downloads several GB (CUDA runtime set, cuDNN, TensorRT) into
  %LOCALAPPDATA%\Trackdub\nvidia-runtime, so it needs an explicit -AcceptLicense after you have
  read https://docs.nvidia.com/cuda/eula/index.html.

  Steps: driver precheck, status before, install, idempotent re-run, on-disk marker check,
  concurrent install (two processes, one download), status after. -Clean first removes the
  existing install root so the download is real; without it, an already-installed machine only
  exercises the skip path.

.PARAMETER AcceptLicense
  Required. Confirms you reviewed the NVIDIA license terms; passed through as --accept-license.

.PARAMETER Clean
  Delete the existing install root (and lock files) before starting.

.PARAMETER SkipConcurrency
  Skip the two-process concurrent install step.

.PARAMETER TrackdubExe
  Path to a built trackdub CLI executable. Defaults to building src/Trackdub.Cli (Release).

.EXAMPLE
  pwsh tools/dev/Test-NvidiaRuntimeInstall.ps1 -AcceptLicense -Clean
#>
[CmdletBinding()]
param(
    [switch]$AcceptLicense,
    [switch]$Clean,
    [switch]$SkipConcurrency,
    [string]$TrackdubExe
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

# Checked before any $env:LOCALAPPDATA use: it is null off Windows, which would fail Join-Path with an opaque error.
# [Environment]::OSVersion works on Windows PowerShell 5.1, which has no $IsWindows.
if ([Environment]::OSVersion.Platform -ne 'Win32NT') { throw 'The NVIDIA runtime install is Windows only.' }

$script:results = [System.Collections.Generic.List[object]]::new()
$script:installRoot = Join-Path $env:LOCALAPPDATA 'Trackdub\nvidia-runtime'
$script:stderrFile = Join-Path ([IO.Path]::GetTempPath()) "trackdub-nvrt-$([guid]::NewGuid().ToString('N')).err"
$script:cli = $null
$script:markers = @(
    @{ Name = 'CUDA runtime'; Dir = Join-Path $script:installRoot 'cuda\bin';                Pattern = 'cudart64_*.dll' },
    @{ Name = 'cuDNN';        Dir = Join-Path $script:installRoot 'cudnn\bin\13.4\x64';      Pattern = 'cudnn64_9.dll' },
    @{ Name = 'TensorRT';     Dir = Join-Path $script:installRoot 'tensorrt\bin';            Pattern = 'nvinfer_10.dll' }
)

function Add-Result([string]$Name, [bool]$Passed, [string]$Detail) {
    $script:results.Add([pscustomobject]@{ Step = $Name; Passed = $Passed; Detail = $Detail })
    $mark = if ($Passed) { 'PASS' } else { 'FAIL' }
    Write-Host ("[{0}] {1} - {2}" -f $mark, $Name, $Detail)
}

function Invoke-Trackdub([string[]]$CliArgs) {
    # stdout carries the JSON payload; stderr carries progress lines. On Windows PowerShell 5.1 a redirected native
    # stderr line is a terminating error under 'Stop', so relax the preference for this call only.
    $ErrorActionPreference = 'Continue'
    $stdout = & $script:cli @CliArgs 2>$script:stderrFile
    [pscustomobject]@{
        ExitCode = $LASTEXITCODE
        Json     = ($stdout | Where-Object { $_ -match '^\s*\{' } | Select-Object -Last 1)
        Stderr   = (Get-Content $script:stderrFile -Raw -ErrorAction SilentlyContinue)
    }
}

function Invoke-TrackdubJson([string[]]$CliArgs, [string]$Step) {
    $run = Invoke-Trackdub $CliArgs
    if (-not $run.Json) { throw "$Step printed no JSON. exit=$($run.ExitCode) stderr=$($run.Stderr)" }
    [pscustomobject]@{ Run = $run; Obj = ($run.Json | ConvertFrom-Json) }
}

# The CLI omits null properties, so failureDetail is absent on success; StrictMode forbids reading it directly.
function Get-JsonProperty($Obj, [string]$Name) {
    $prop = $Obj.PSObject.Properties[$Name]
    if ($prop) { $prop.Value } else { $null }
}

function Test-MarkerFiles([string]$Prefix) {
    foreach ($m in $script:markers) {
        $found = Get-ChildItem $m.Dir -Filter $m.Pattern -ErrorAction SilentlyContinue | Select-Object -First 1
        $detail = if ($found) { $found.FullName } else { "no $($m.Pattern) in $($m.Dir)" }
        Add-Result "${Prefix}: $($m.Name)" ($null -ne $found) $detail
    }
}

function Assert-Prerequisites {
    if (-not $AcceptLicense) {
        throw 'Refusing to download several GB of NVIDIA redistributables without -AcceptLicense. Review https://docs.nvidia.com/cuda/eula/index.html first.'
    }
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        throw 'nvidia-smi not found: no NVIDIA driver installed. Nothing to test here.'
    }
    $smiText = & nvidia-smi 2>&1 | Out-String
    if ($smiText -notmatch 'CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)') { throw "Could not read the driver CUDA version from nvidia-smi:`n$smiText" }
    $driverCuda = [version]"$($Matches[1]).$($Matches[2])"
    Write-Host "Driver CUDA capability: $driverCuda"
    if ($driverCuda.Major -lt 13) {
        throw "Driver supports CUDA $driverCuda; the pinned builds need CUDA 13. Update the driver, or run this on another machine."
    }
    if ($env:TRACKDUB_TRT_RTX_CUDA_VARIANT -eq 'cu12') {
        throw 'TRACKDUB_TRT_RTX_CUDA_VARIANT=cu12 is set; unset it so the install is not refused.'
    }
}

function Resolve-TrackdubCli {
    if ($TrackdubExe) { return (Resolve-Path $TrackdubExe).Path }
    $repoRoot = Resolve-Path (Join-Path $PSScriptRoot '..\..')
    Write-Host 'Building src/Trackdub.Cli (Release)...'
    dotnet build (Join-Path $repoRoot 'src\Trackdub.Cli\Trackdub.Cli.csproj') -c Release -v quiet | Out-Host
    if ($LASTEXITCODE -ne 0) { throw 'CLI build failed.' }
    # ToolCommandName is "trackdub" but the default assembly name is Trackdub.Cli; accept either.
    $exe = Get-ChildItem (Join-Path $repoRoot 'src\Trackdub.Cli\bin\Release') -Recurse -Include 'trackdub.exe', 'Trackdub.Cli.exe' |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName
    if (-not $exe) { throw 'Could not find a built trackdub CLI exe under src\Trackdub.Cli\bin\Release. Pass -TrackdubExe.' }
    $exe
}

function Remove-InstallState {
    if (-not (Test-Path $script:installRoot)) { return }
    if ($Clean) {
        Write-Host "Removing $script:installRoot"
        Remove-Item $script:installRoot -Recurse -Force
        return
    }
    # The installer keeps each group's lock next to its target dir (e.g. cuda\bin.install.lock).
    Get-ChildItem $script:installRoot -Recurse -File -Filter '*.install.lock' -ErrorAction SilentlyContinue |
        Remove-Item -Force -ErrorAction SilentlyContinue
}

function Test-StatusBefore {
    $before = Invoke-TrackdubJson @('providers', 'nvidia-runtime', 'status') 'status (before)'
    $o = $before.Obj
    Add-Result 'status (before)' ($null -ne $o -and $o.isSupported) "exit=$($before.Run.ExitCode) cuda=$($o.cudaRuntimeInstalled) cudnn=$($o.cuDnnInstalled) trt=$($o.tensorRtInstalled)"
    if ($Clean) {
        Add-Result 'clean start has nothing installed' (-not ($o.cudaRuntimeInstalled -or $o.cuDnnInstalled -or $o.tensorRtInstalled)) 'expected all three false after -Clean'
    }
}

function Test-RealInstall {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $install = Invoke-TrackdubJson @('providers', 'nvidia-runtime', 'install', '--accept-license') 'install'
    $sw.Stop()
    $failureDetail = Get-JsonProperty $install.Obj 'failureDetail'
    Add-Result 'install' ($install.Run.ExitCode -eq 0 -and $install.Obj.succeeded) ("exit=$($install.Run.ExitCode) took={0:n0}s {1}" -f $sw.Elapsed.TotalSeconds, $failureDetail)
    if ($install.Run.Stderr) { Write-Host "--- progress ---`n$($install.Run.Stderr)`n----------------" }

    Test-MarkerFiles 'marker'
    $leftovers = Get-ChildItem $script:installRoot -Recurse -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match 'staging|\.tmp|download' }
    $detail = if ($leftovers) { ($leftovers.FullName -join '; ') } else { 'clean' }
    Add-Result 'no staging leftovers' (-not $leftovers) $detail
}

function Test-IdempotentReinstall {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $again = Invoke-TrackdubJson @('providers', 'nvidia-runtime', 'install', '--accept-license') 're-install'
    $sw.Stop()
    Add-Result 're-install is a fast skip' ($again.Run.ExitCode -eq 0 -and $again.Obj.succeeded -and $sw.Elapsed.TotalSeconds -lt 60) ("exit=$($again.Run.ExitCode) took={0:n1}s" -f $sw.Elapsed.TotalSeconds)
}

function Start-InstallProcesses {
    1..2 | ForEach-Object {
        $out = Join-Path ([IO.Path]::GetTempPath()) "trackdub-nvrt-c$_.out"
        $err = Join-Path ([IO.Path]::GetTempPath()) "trackdub-nvrt-c$_.err"
        [pscustomobject]@{
            Err  = $err
            Proc = Start-Process $script:cli -ArgumentList 'providers', 'nvidia-runtime', 'install', '--accept-license' `
                -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -NoNewWindow
        }
    }
}

# Returns the ids of processes that outlived the bound. WaitForExit(ms) (not Wait-Process) keeps ExitCode
# populated for -NoNewWindow processes. The lock wait is 2 h and the slowest archive is large, so the bound is generous.
function Wait-InstallProcesses($Procs) {
    $timeoutMs = 3 * 60 * 60 * 1000
    $hung = @()
    foreach ($p in $Procs) {
        if ($p.Proc.WaitForExit($timeoutMs)) { continue }
        $hung += $p.Proc.Id
        # The process may exit between the timed wait and the kill; a failed kill must not abort the summary.
        if (-not $p.Proc.HasExited) {
            # taskkill /T ends the child tree and works on Windows PowerShell 5.1, where Process.Kill(bool) does not exist.
            try { & taskkill /PID $p.Proc.Id /T /F | Out-Null } catch { Write-Host "Could not kill process $($p.Proc.Id): $($_.Exception.Message)" }
        }
        [void]$p.Proc.WaitForExit(30000)
    }
    $hung
}

function Test-ConcurrentInstall {
    if ($SkipConcurrency) { return }
    if (-not $Clean) {
        Write-Host 'Concurrency step skipped: needs -Clean so there is something to download.'
        return
    }
    if (Test-Path $script:installRoot) {
        Remove-Item $script:installRoot -Recurse -Force
    }
    $procs = @(Start-InstallProcesses)
    $hung = @(Wait-InstallProcesses $procs)
    $hungDetail = if ($hung.Count) { "killed hung process(es): $($hung -join ',')" } else { 'both exited' }
    Add-Result 'concurrent installs finish in time' ($hung.Count -eq 0) $hungDetail
    $codes = $procs | ForEach-Object { if ($_.Proc.HasExited) { $_.Proc.ExitCode } else { -1 } }
    $waiters = @($procs | Where-Object { (Get-Content $_.Err -Raw) -match 'Waiting for another Trackdub install' })
    Add-Result 'concurrent installs both succeed' (@($codes | Where-Object { $_ -ne 0 }).Count -eq 0) "exit codes: $($codes -join ',')"
    Add-Result 'one process waited on the lock' ($waiters.Count -ge 1) "$($waiters.Count) of 2 printed the waiting line"
    Test-MarkerFiles 'marker after concurrent'
}

function Test-StatusAfter {
    $after = Invoke-TrackdubJson @('providers', 'nvidia-runtime', 'status') 'status (after)'
    $o = $after.Obj
    Add-Result 'status (after) all installed' ($after.Run.ExitCode -eq 0 -and $o.cudaRuntimeInstalled -and $o.cuDnnInstalled -and $o.tensorRtInstalled) "exit=$($after.Run.ExitCode)"
}

function Write-Summary {
    Write-Host "`n=== Summary ==="
    $script:results | Format-Table -AutoSize | Out-String | Write-Host
    $failed = @($script:results | Where-Object { -not $_.Passed })
    if ($failed.Count -gt 0) {
        Write-Host "$($failed.Count) step(s) failed." -ForegroundColor Red
        exit 1
    }
    Write-Host 'All steps passed. Paste the summary table and the progress output into the PR or issue.' -ForegroundColor Green
}

function Main {
    Assert-Prerequisites
    $script:cli = Resolve-TrackdubCli
    Write-Host "Using CLI: $script:cli"
    Remove-InstallState
    Test-StatusBefore
    Test-RealInstall
    Test-IdempotentReinstall
    Test-ConcurrentInstall
    Test-StatusAfter
    Remove-Item $script:stderrFile -ErrorAction SilentlyContinue
    Write-Summary
}

Main
