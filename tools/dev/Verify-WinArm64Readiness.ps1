#Requires -Version 7.0
<#
.SYNOPSIS
    Verify Windows ARM64 (win-arm64) build, native PE architecture, and Windows ML EP readiness.

.DESCRIPTION
    Builds Trackdub.Cli for win-arm64 (unless -SkipBuild), inspects PE headers of every
    non-IL native binary anywhere under the win-arm64 output directory (ensuring
    Machine == 0xAA64 / ARM64, including runtimes/win-x64/native and inference-worker/**),
    and optionally probes Windows ML providers with -ProbeWinMl on an Arm64 host. The probe
    passes only when every -RequiredProvider (canonical tag, default qnn) is reported
    available by `Trackdub.Cli providers list`.

    The report's `pass` requires at least one native binary scanned, zero non-ARM64
    binaries, and — when -ProbeWinMl was passed — a probe that ran and found every required
    provider available. A requested probe that cannot run on this host fails the report. `-SkipBuild` reports `build_succeeded = $null` (never built) so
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
    [string[]] $RequiredProvider = @('qnn'),
    [string] $OutputPath = 'build/win-arm64-readiness.json'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Get-PeClrDirectoryRva {
    param([Parameter(Mandatory)] [object] $Pe)

    if ($Pe.SizeOfOptionalHeader -lt 112) { return 0 }
    $optStart = $Pe.OptionalHeaderStart
    $Pe.Stream.Position = $optStart
    # Optional-header magic -> (NumberOfRvaAndSizes offset, data directory offset).
    $layouts = @{ 0x020B = @(108, 112); 0x010B = @(92, 96) }
    $offsets = $layouts[[int]$Pe.Reader.ReadUInt16()]
    if ($null -eq $offsets) { return 0 }
    $dataDirStart = $optStart + $offsets[1]
    if (($dataDirStart + 15 * 8) -gt ($optStart + $Pe.SizeOfOptionalHeader)) { return 0 }

    $Pe.Stream.Position = $optStart + $offsets[0]
    if ($Pe.Reader.ReadUInt32() -le 14) { return 0 }

    $Pe.Stream.Position = $dataDirStart + (14 * 8)
    $clrRva = $Pe.Reader.ReadUInt32()
    if ($Pe.Reader.ReadUInt32() -eq 0) { return 0 }
    return $clrRva
}

function Read-PeUInt32At {
    param([Parameter(Mandatory)] [object] $Pe, [long] $Offset)
    if ($Offset -lt 0 -or ($Offset + 4) -gt $Pe.Stream.Length) { return $null }
    $Pe.Stream.Position = $Offset
    return $Pe.Reader.ReadUInt32()
}

function Test-PeReadyToRunPlatformNeutral {
    param([Parameter(Mandatory)] [object] $Pe, [long] $ClrOffset)
    # IMAGE_COR20_HEADER.ManagedNativeHeader (offset 64) points at the READYTORUN_HEADER:
    # Signature 'RTR' (0x00525452), Major/Minor (u16 each), then Flags; bit 0x1 is
    # READYTORUN_FLAG_PLATFORM_NEUTRAL_SOURCE, set only when the IL itself runs anywhere.
    $headerRva = Read-PeUInt32At -Pe $Pe -Offset ($ClrOffset + 64)
    $headerOffset = if ($headerRva) { Convert-PeRvaToFileOffset -Pe $Pe -Rva $headerRva }
    if ($null -eq $headerOffset -or (Read-PeUInt32At -Pe $Pe -Offset $headerOffset) -ne 0x00525452) { return $false }
    return ((Read-PeUInt32At -Pe $Pe -Offset ($headerOffset + 8)) -band 0x1) -ne 0
}

function Test-PeIsManaged {
    param([Parameter(Mandatory)] [object] $Pe)

    $clrRva = Get-PeClrDirectoryRva -Pe $Pe
    $clrOffset = if ($clrRva -ne 0) { Convert-PeRvaToFileOffset -Pe $Pe -Rva $clrRva }
    if ($null -eq $clrOffset) { return $false }

    # A CLR header alone does not make an image portable: mixed-mode (C++/CLI) assemblies
    # carry native code for their Machine. ILOnly (0x1) images are exempt; a ReadyToRun
    # IL_LIBRARY (0x4) image only when it was compiled from platform-neutral IL.
    $flags = [uint32](Read-PeUInt32At -Pe $Pe -Offset ($clrOffset + 16))
    if (($flags -band 0x1) -ne 0) { return $true }
    return (($flags -band 0x4) -ne 0) -and (Test-PeReadyToRunPlatformNeutral -Pe $Pe -ClrOffset $clrOffset)
}

function Convert-PeRvaToFileOffset {
    param([Parameter(Mandatory)] [object] $Pe, [uint32] $Rva)

    $sectionTableStart = $Pe.OptionalHeaderStart + $Pe.SizeOfOptionalHeader
    for ($i = 0; $i -lt $Pe.NumberOfSections; $i++) {
        $Pe.Stream.Position = $sectionTableStart + ($i * 40) + 8
        $virtualSize = $Pe.Reader.ReadUInt32()
        $virtualAddress = $Pe.Reader.ReadUInt32()
        $rawSize = $Pe.Reader.ReadUInt32()
        $rawPointer = $Pe.Reader.ReadUInt32()
        $offset = $Rva - $virtualAddress
        if ($Rva -ge $virtualAddress -and $offset -lt [Math]::Max($virtualSize, $rawSize)) {
            return [long]$rawPointer + $offset
        }
    }
    return $null
}

function Move-ToPeFileHeader {
    param([Parameter(Mandatory)] [System.IO.Stream] $Stream, [Parameter(Mandatory)] [System.IO.BinaryReader] $Reader)
    if ($Stream.Length -lt 64 -or $Reader.ReadUInt16() -ne 0x5A4D) { return $false }
    $Stream.Position = 0x3C
    $peOffset = $Reader.ReadInt32()
    if ($peOffset -lt 0 -or ($peOffset + 24) -gt $Stream.Length) { return $false }
    $Stream.Position = $peOffset
    return $Reader.ReadUInt32() -eq 0x00004550
}

function Get-PeMachineName {
    param([int] $Machine)
    $names = @{ 0xAA64 = 'ARM64'; 0x8664 = 'x64'; 0x014C = 'x86' }
    if ($names.ContainsKey($Machine)) { return $names[$Machine] }
    return "0x{0:X4}" -f $Machine
}

function Read-PeInfo {
    param([Parameter(Mandatory)] [string] $FilePath)

    $stream = [System.IO.File]::OpenRead($FilePath)
    $reader = [System.IO.BinaryReader]::new($stream)
    try {
        if (-not (Move-ToPeFileHeader -Stream $stream -Reader $reader)) { return $null }

        $machine = $reader.ReadUInt16()
        $numberOfSections = $reader.ReadUInt16()
        $stream.Position += 12
        $sizeOfOptionalHeader = $reader.ReadUInt16()
        $stream.Position += 2

        $pe = [pscustomobject]@{
            Stream               = $stream
            Reader               = $reader
            OptionalHeaderStart  = $stream.Position
            SizeOfOptionalHeader = $sizeOfOptionalHeader
            NumberOfSections     = $numberOfSections
        }
        $isManaged = Test-PeIsManaged -Pe $pe
        $archName = Get-PeMachineName -Machine $machine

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

function Get-AvailableProviderTags {
    param([string] $ProvidersJson)
    # `providers list` exits 0 even when a provider row is unavailable, so readiness comes
    # from the rows themselves.
    try {
        $rows = @(($ProvidersJson | ConvertFrom-Json).providers)
        return [pscustomobject]@{ available = @($rows | Where-Object { $_.available } | ForEach-Object { [string]$_.canonicalTag }); error = $null }
    }
    catch {
        return [pscustomobject]@{ available = @(); error = $_.Exception.Message }
    }
}

function Get-ProviderProbeBlocker {
    param([Parameter(Mandatory)] [string] $CliExe, [Parameter(Mandatory)] [string] $OsArch, [switch] $ProbeWinMl)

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

    if (-not (Test-Path -LiteralPath $cliExe)) {
        return [pscustomobject]@{ executed = $false; status = 'failed'; requested = $true; host_os_architecture = $OsArch; exit_code = $null; reason = "Trackdub.Cli.exe not found in win-arm64 output: $cliExe" }
    }

    return $null
}

function Invoke-ProvidersListCommand {
    param([Parameter(Mandatory)] [string] $CliExe)
    $stderrPath = [IO.Path]::GetTempFileName()
    try {
        $stdout = (& $CliExe providers list 2>$stderrPath) -join "`n"
        return [pscustomobject]@{ stdout = $stdout; exit_code = $LASTEXITCODE; stderr = (Get-Content -LiteralPath $stderrPath -Raw) }
    }
    finally { Remove-Item -LiteralPath $stderrPath -Force -ErrorAction SilentlyContinue }
}

function Invoke-ProviderProbe {
    param(
        [Parameter(Mandatory)] [string] $OutDir,
        [Parameter(Mandatory)] [string] $OsArch,
        [Parameter(Mandatory)] [switch] $ProbeWinMl,
        [Parameter(Mandatory)] [string[]] $Required
    )

    $cliExe = Join-Path $OutDir 'Trackdub.Cli.exe'
    $blocked = Get-ProviderProbeBlocker -CliExe $cliExe -OsArch $OsArch -ProbeWinMl:$ProbeWinMl
    if ($blocked) { return $blocked }

    Write-Host "Probing Windows ML providers via $cliExe..."
    $run = Invoke-ProvidersListCommand -CliExe $cliExe
    $stdout = $run.stdout
    $stderr = $run.stderr
    $probeExit = $run.exit_code

    $parsed = Get-AvailableProviderTags -ProvidersJson $stdout
    $missing = @($Required | Where-Object { $_ -notin $parsed.available })
    $succeeded = ($probeExit -eq 0) -and -not $parsed.error
    $status = if ($succeeded -and $missing.Count -eq 0) { 'succeeded' } else { 'failed' }

    return [pscustomobject]@{
        executed             = $true
        status               = $status
        requested            = $true
        host_os_architecture = $OsArch
        exit_code            = $probeExit
        required_providers   = $Required
        available_providers  = $parsed.available
        missing_providers    = $missing
        parse_error          = $parsed.error
        output               = $stdout
        stderr               = $stderr
    }
}

function Invoke-Arm64Build {
    param([Parameter(Mandatory)] [string] $RepoRoot, [Parameter(Mandatory)] [string] $Tfm)
    if ($SkipBuild) { return [pscustomobject]@{ executed = $false; succeeded = $null } }
    Write-Host "Building Trackdub.Cli for $Tfm (win-arm64, $Configuration)..."
    & dotnet build (Join-Path $RepoRoot 'src\Trackdub.Cli\Trackdub.Cli.csproj') -f $Tfm -r win-arm64 -c $Configuration -m:1 | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "dotnet build for win-arm64 failed with exit code $LASTEXITCODE." }
    return [pscustomobject]@{ executed = $true; succeeded = $true }
}

function Assert-ReadinessReport {
    param([Parameter(Mandatory)] [object] $Report, [Parameter(Mandatory)] [string] $ReportPath, [bool] $ProbeRequired)
    if ($Report.native_binary_count -eq 0) {
        throw "No native binaries were scanned under $($Report.output_directory); refusing to pass an empty scan. Rebuild for win-arm64 or point at a populated output directory."
    }
    if (@($Report.non_arm64_binaries).Count -gt 0) {
        $bad = ($Report.non_arm64_binaries | ForEach-Object { "$($_.relative_path) ($($_.machine))" }) -join ', '
        throw "Non-ARM64 native binaries found in win-arm64 output: $bad"
    }
    if ($ProbeRequired -and $Report.provider_probe.status -ne 'succeeded') {
        throw "Windows ML provider probe did not succeed (status=$($Report.provider_probe.status)). See provider_probe in $ReportPath."
    }
}

function Write-EmulationWarning {
    param([string] $OsArch, [string] $ProcArch)
    if ($OsArch -eq 'Arm64' -and $ProcArch -ne 'Arm64') {
        Write-Warning "Running under $ProcArch emulation on an Arm64 host. Launch pwsh native Arm64 for accurate runtime probes."
    }
}

function Invoke-WinArm64Readiness {
    $repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
    $osArch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
    $procArch = [System.Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture.ToString()

    Write-EmulationWarning -OsArch $osArch -ProcArch $procArch

    $tfm = 'net11.0-windows10.0.19041.0'
    $build = Invoke-Arm64Build -RepoRoot $repoRoot -Tfm $tfm

    $outDir = Join-Path $repoRoot "src\Trackdub.Cli\bin\$Configuration\$tfm\win-arm64"
    if (-not (Test-Path -LiteralPath $outDir)) { throw "win-arm64 output directory not found: $outDir" }

    $scan = Get-Arm64NativeBinaryScan -OutDir $outDir
    $probe = Invoke-ProviderProbe -OutDir $outDir -OsArch $osArch -ProbeWinMl:$ProbeWinMl -Required $RequiredProvider

    $probeOk = ($probe.status -eq 'succeeded')
    # A requested probe must run and succeed; 'unsupported' on a non-Arm64 host is not a pass.
    $probeRequired = [bool]$probe.requested
    $hasNativeBinaries = ($scan.native.Count -gt 0)
    $pass = $hasNativeBinaries -and ($scan.non_arm64.Count -eq 0) -and (-not $probeRequired -or $probeOk)

    $report = [pscustomobject]@{
        timestamp_utc        = (Get-Date).ToUniversalTime().ToString('o')
        os_architecture      = $osArch
        process_architecture = $procArch
        configuration        = $Configuration
        target_framework     = $tfm
        output_directory     = $outDir
        build_executed       = $build.executed
        build_succeeded      = $build.succeeded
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

    Assert-ReadinessReport -Report $report -ReportPath $resolvedOutput -ProbeRequired $probeRequired
}

Invoke-WinArm64Readiness
