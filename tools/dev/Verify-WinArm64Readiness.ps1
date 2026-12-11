#Requires -Version 7.0
<#
.SYNOPSIS
    Verify Windows ARM64 (win-arm64) build, native PE architecture, and Windows ML EP readiness.

.DESCRIPTION
    Builds Trackdub.Cli for win-arm64 (unless -SkipBuild), inspects PE headers of every
    non-IL native binary anywhere under the win-arm64 output directory (ensuring
    Machine == 0xAA64 / ARM64, including runtimes/win-x64/native and inference-worker/**),
    and optionally probes Windows ML providers with -ProbeWinMl on an Arm64 host.

    The report's `pass` requires at least one native binary scanned, zero non-ARM64
    binaries, and — when the provider probe was requested/applicable — a successful
    probe exit code. `-SkipBuild` reports `build_succeeded = $null` (never built) so
    downstream readers do not treat stale output as freshly built.

.EXAMPLE
    .\tools\dev\Verify-WinArm64Readiness.ps1
    .\tools\dev\Verify-WinArm64Readiness.ps1 -ProbeWinMl
#>
[CmdletBinding()]
param(
    [switch] $SkipBuild,
    [ValidateSet('Debug', 'Release')]
    [string] $Configuration = 'Debug',
    [switch] $ProbeWinMl,
    [string] $OutputPath = 'build/win-arm64-readiness.json'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Test-PeIsManaged {
    param(
        [Parameter(Mandatory)] [System.IO.Stream] $Stream,
        [Parameter(Mandatory)] [System.IO.BinaryReader] $Reader,
        [int] $SizeOfOptionalHeader
    )

    if ($SizeOfOptionalHeader -lt 112) { return $false }

    $optStart = $Stream.Position
    $optMagic = $Reader.ReadUInt16()
    if ($optMagic -eq 0x020B) { $rvaCountOffset = $optStart + 108; $dataDirStart = $optStart + 112 }
    elseif ($optMagic -eq 0x010B) { $rvaCountOffset = $optStart + 92; $dataDirStart = $optStart + 96 }
    else { return $false }

    if (($dataDirStart + 15 * 8) -gt ($optStart + $SizeOfOptionalHeader)) { return $false }

    $Stream.Position = $rvaCountOffset
    if ($Reader.ReadUInt32() -le 14) { return $false }

    $Stream.Position = $dataDirStart + (14 * 8)
    $clrRva = $Reader.ReadUInt32()
    $clrSize = $Reader.ReadUInt32()
    return ($clrRva -ne 0 -and $clrSize -ne 0)
}

function Read-PeInfo {
    param([Parameter(Mandatory)] [string] $FilePath)

    $stream = [System.IO.File]::OpenRead($FilePath)
    $reader = [System.IO.BinaryReader]::new($stream)
    try {
        if ($stream.Length -lt 64 -or $reader.ReadUInt16() -ne 0x5A4D) { return $null }

        $stream.Position = 0x3C
        $peOffset = $reader.ReadInt32()
        if ($peOffset -lt 0 -or ($peOffset + 24) -gt $stream.Length) { return $null }

        $stream.Position = $peOffset
        if ($reader.ReadUInt32() -ne 0x00004550) { return $null }

        $machine = $reader.ReadUInt16()
        $stream.Position += 14
        $sizeOfOptionalHeader = $reader.ReadUInt16()
        $stream.Position += 2

        $isManaged = Test-PeIsManaged -Stream $stream -Reader $reader -SizeOfOptionalHeader $sizeOfOptionalHeader
        $archName = switch ($machine) {
            0xAA64 { 'ARM64' }
            0x8664 { 'x64' }
            0x014C { 'x86' }
            default { "0x{0:X4}" -f $machine }
        }

        return [pscustomobject]@{ Path = $FilePath; Machine = $archName; MachineHex = ("0x{0:X4}" -f $machine); IsManaged = $isManaged }
    }
    finally {
        $reader.Dispose()
        $stream.Dispose()
    }
}

function Get-Arm64NativeBinaryScan {
    param([Parameter(Mandatory)] [string] $OutDir)

    # Scan every native payload under OutDir recursively — output-root binaries,
    # runtimes/win-arm64/native, runtimes/win-x64/native, inference-worker/**, and any
    # other subtree. An x64 DLL anywhere must fail the gate.
    $scanTargets = @(Get-ChildItem -LiteralPath $OutDir -Recurse -File | Where-Object { $_.Extension -in @('.dll', '.exe') })

    $native = [System.Collections.Generic.List[object]]::new()
    $nonArm64 = [System.Collections.Generic.List[object]]::new()
    foreach ($file in $scanTargets) {
        $info = Read-PeInfo -FilePath $file.FullName
        if ($null -eq $info -or $info.IsManaged) { continue }
        $rel = [System.IO.Path]::GetRelativePath($OutDir, $file.FullName).Replace('\', '/')
        $entry = [pscustomobject]@{ relative_path = $rel; machine = $info.Machine; machine_hex = $info.MachineHex }
        $native.Add($entry)
        if ($info.Machine -ne 'ARM64') { $nonArm64.Add($entry) }
    }

    return [pscustomobject]@{ native = $native; non_arm64 = $nonArm64 }
}

function Invoke-ProviderProbe {
    param(
        [Parameter(Mandatory)] [string] $OutDir,
        [Parameter(Mandatory)] [string] $OsArch,
        [Parameter(Mandatory)] [switch] $ProbeWinMl
    )

    # Explicit states: opt-in controls execution. On an Arm64 host without -ProbeWinMl
    # the probe is recorded as skipped-by-user (never silently executed); on a non-Arm64
    # host with -ProbeWinMl it is recorded as unsupported (the win-arm64 binary cannot
    # run under x64 emulation) instead of a silent no-op.
    if (-not $ProbeWinMl) {
        return [pscustomobject]@{ executed = $false; status = 'skipped'; requested = $false; host_os_architecture = $OsArch; reason = 'Provider probe not requested (pass -ProbeWinMl to probe Windows ML providers on an Arm64 host).' }
    }

    if ($OsArch -ne 'Arm64') {
        return [pscustomobject]@{ executed = $false; status = 'unsupported'; requested = $true; host_os_architecture = $OsArch; reason = "Host OSArchitecture is '$OsArch'; the win-arm64 Trackdub.Cli.exe cannot execute here. Run on a native Arm64 host to probe Windows ML providers." }
    }

    $cliExe = Join-Path $OutDir 'Trackdub.Cli.exe'
    if (-not (Test-Path -LiteralPath $cliExe)) {
        return [pscustomobject]@{ executed = $false; status = 'failed'; requested = $true; host_os_architecture = $OsArch; exit_code = $null; reason = "Trackdub.Cli.exe not found in win-arm64 output: $cliExe" }
    }

    Write-Host "Probing Windows ML providers via $cliExe..."
    $probeLines = & $cliExe providers list 2>&1
    $probeExit = $LASTEXITCODE
    return [pscustomobject]@{
        executed            = $true
        status              = if ($probeExit -eq 0) { 'succeeded' } else { 'failed' }
        requested           = $true
        host_os_architecture = $OsArch
        exit_code           = $probeExit
        output              = @($probeLines | ForEach-Object { "$_" })
    }
}

function Invoke-WinArm64Readiness {
    $repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
    $osArch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
    $procArch = [System.Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture.ToString()

    if ($osArch -eq 'Arm64' -and $procArch -ne 'Arm64') {
        Write-Warning "Running under $procArch emulation on an Arm64 host. Launch pwsh native Arm64 for accurate runtime probes."
    }

    $tfm = 'net11.0-windows10.0.19041.0'
    $buildExecuted = $false
    $buildSucceeded = $null
    if (-not $SkipBuild) {
        $buildExecuted = $true
        Write-Host "Building Trackdub.Cli for $tfm (win-arm64, $Configuration)..."
        & dotnet build (Join-Path $repoRoot 'src\Trackdub.Cli\Trackdub.Cli.csproj') -f $tfm -r win-arm64 -c $Configuration -m:1
        if ($LASTEXITCODE -ne 0) { throw "dotnet build for win-arm64 failed with exit code $LASTEXITCODE." }
        $buildSucceeded = $true
    }

    $outDir = Join-Path $repoRoot "src\Trackdub.Cli\bin\$Configuration\$tfm\win-arm64"
    if (-not (Test-Path -LiteralPath $outDir)) { throw "win-arm64 output directory not found: $outDir" }

    $scan = Get-Arm64NativeBinaryScan -OutDir $outDir
    $probe = Invoke-ProviderProbe -OutDir $outDir -OsArch $osArch -ProbeWinMl:$ProbeWinMl

    $probeOk = ($probe.status -eq 'succeeded')
    $probeRequired = [bool]$probe.requested -and ($osArch -eq 'Arm64')
    $hasNativeBinaries = ($scan.native.Count -gt 0)
    $pass = $hasNativeBinaries -and ($scan.non_arm64.Count -eq 0) -and (-not $probeRequired -or $probeOk)

    $report = [pscustomobject]@{
        timestamp_utc        = (Get-Date).ToUniversalTime().ToString('o')
        os_architecture      = $osArch
        process_architecture = $procArch
        configuration        = $Configuration
        target_framework     = $tfm
        output_directory     = $outDir
        build_executed       = $buildExecuted
        build_succeeded      = $buildSucceeded
        win_x64_sidecar_dir  = (Test-Path -LiteralPath (Join-Path $outDir 'runtimes\win-x64\native'))
        native_binary_count  = $scan.native.Count
        native_binaries      = $scan.native
        non_arm64_binaries   = $scan.non_arm64
        provider_probe       = $probe
        pass                 = $pass
    }

    $resolvedOutput = if ([System.IO.Path]::IsPathRooted($OutputPath)) { $OutputPath } else { Join-Path $repoRoot $OutputPath }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $resolvedOutput) | Out-Null
    $report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $resolvedOutput -Encoding UTF8

    Write-Host "Checked $($scan.native.Count) native binaries in $outDir."
    Write-Host "Report written to: $resolvedOutput"

    if (-not $hasNativeBinaries) {
        throw "No native binaries were scanned under $outDir; refusing to pass an empty scan. Rebuild for win-arm64 or point at a populated output directory."
    }
    if ($scan.non_arm64.Count -gt 0) {
        $bad = ($scan.non_arm64 | ForEach-Object { "$($_.relative_path) ($($_.machine))" }) -join ', '
        throw "Non-ARM64 native binaries found in win-arm64 output: $bad"
    }
    if ($probeRequired -and -not $probeOk) {
        throw "Windows ML provider probe did not succeed (status=$($probe.status), exit=$($probe.exit_code)). See provider_probe in $resolvedOutput."
    }
}

Invoke-WinArm64Readiness
