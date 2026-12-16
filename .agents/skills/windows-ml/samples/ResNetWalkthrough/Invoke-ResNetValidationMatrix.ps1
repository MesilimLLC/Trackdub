#requires -Version 5.1
<#
.SYNOPSIS
Runs the ResNetWalkthrough execution-provider matrix in one reproducible output folder.

.DESCRIPTION
This script:
1. Verifies the model and image SHA-256 hashes against expected values before any run.
   The default image hash matches the 32x32 white PNG recipe in README.md.
2. Creates one fresh output folder and runs each requested EP/device pair with
   ResNetWalkthrough --profile --runs <count>.
3. Saves one subfolder per matrix row with the exact command, combined stdout/stderr log,
   exit code, and any sample profile/report files produced by the run.
4. Writes matrix-summary.json (machine-readable metadata, hashes, commands and exit codes)
   and matrix-summary.txt (human-readable table) in the same output folder.

Exit codes:
  0  Hashes matched and no row is Failed (all rows are Passed or Unavailable).
  1  Hashes matched, the matrix ran, and at least one row is Failed.
  2  Preflight failure: missing input, invalid parameter, hash mismatch, invalid matrix,
     missing sample, or non-empty output folder.

A Passed row exits 0 and produces a validation report that matches the verified hashes,
requested and selected provider, device type and index, placement result, warmup count
and measured run count. A row exiting 3 with a not-offered or not-installed diagnostic
is recorded as Unavailable (with its exit code) and does not fail the run. Other nonzero
exits, unverifiable reports and per-row script errors are Failed with the error recorded
in matrix-summary.json.

No administrator privileges, WPR session or network call are used unless the caller passes
-Download for catalog acquisition. The Release sample must already be built.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ModelPath,

    [Parameter(Mandatory = $true)]
    [string]$ImagePath,

    [string]$ExpectedModelSha256 = '79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31',

    [string]$ExpectedImageSha256 = 'e10c13f4f388d6b5f1a1c6a30f06f84e29069686f0c02115c4f33c690a5395c2',

    [string]$OutputDirectory = '',

    [string]$Runs = '5',

    [string[]]$EpMatrix = @(
        'CPUExecutionProvider:CPU:0',
        'DmlExecutionProvider:GPU:0',
        'AMDGPUExecutionProvider:GPU:0',
        'OpenVINOExecutionProvider:CPU:0',
        'OpenVINOExecutionProvider:GPU:0',
        'OpenVINOExecutionProvider:NPU:0',
        'QNNExecutionProvider:GPU:0',
        'QNNExecutionProvider:NPU:0',
        'VitisAIExecutionProvider:NPU:0',
        'MIGraphXExecutionProvider:GPU:0',
        'NvTensorRtRtxExecutionProvider:GPU:0',
        'WebGpuExecutionProvider:GPU:0'
    ),

    [switch]$Download,
    [switch]$Cache,

    [string]$SamplePath = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$PreflightExitCode = 2
$MatrixFailureExitCode = 1
$SampleWarmupRuns = 2

function Write-Utf8NoBom {
    param([string]$Path, [string]$Text)
    $encoding = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Text, $encoding)
}

function Stop-Preflight {
    param([string]$Message)
    [Console]::Error.WriteLine("Preflight failed: $Message")
    exit $PreflightExitCode
}

function Get-Sha256Hex {
    param([string]$Path)
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash
}

function Get-RelativeRunPath {
    param([string]$Root, [string]$Path)
    $rootFull = [System.IO.Path]::GetFullPath($Root).TrimEnd('\', '/') + '\'
    $pathFull = [System.IO.Path]::GetFullPath($Path)
    if ($pathFull.StartsWith($rootFull, [System.StringComparison]::OrdinalIgnoreCase)) {
        return $pathFull.Substring($rootFull.Length).Replace('\', '/')
    }
    return $pathFull
}

function Convert-MatrixEntry {
    param([string]$Entry, [int]$EntryIndex)
    $parts = @($Entry -split ':', 3)
    if ($parts.Count -lt 2) {
        Stop-Preflight "Invalid -EpMatrix entry '$Entry' at index $EntryIndex. Use EpName:DeviceType[:DeviceIndex]."
    }
    $epName = $parts[0].Trim()
    $deviceType = $parts[1].Trim().ToUpperInvariant()
    if ([string]::IsNullOrWhiteSpace($epName) -or $epName -notmatch '^[A-Za-z0-9_.]+$') {
        Stop-Preflight "Invalid execution provider name in -EpMatrix entry '$Entry'."
    }
    if ($deviceType -notin @('CPU', 'GPU', 'NPU')) {
        Stop-Preflight "Invalid device type '$deviceType' in -EpMatrix entry '$Entry'. Use CPU, GPU or NPU."
    }
    $deviceIndex = 0
    if ($parts.Count -eq 3 -and
        (-not [int]::TryParse($parts[2].Trim(), [System.Globalization.NumberStyles]::None,
            [System.Globalization.CultureInfo]::InvariantCulture, [ref]$deviceIndex) -or $deviceIndex -lt 0)) {
        Stop-Preflight "Invalid device index in -EpMatrix entry '$Entry'. Use a non-negative integer."
    }
    return [pscustomobject]@{
        Index = $EntryIndex
        ExecutionProvider = $epName
        DeviceType = $deviceType
        DeviceIndex = $deviceIndex
    }
}

function Get-SafeName {
    param([string]$Value)
    return ($Value -replace '[^A-Za-z0-9_.-]', '_')
}

function Format-ArgumentList {
    param([string[]]$Arguments)
    $formatted = @()
    foreach ($argument in $Arguments) {
        if ($argument -match '[\s"]') {
            $formatted += '"' + ($argument -replace '"', '\"') + '"'
        }
        else {
            $formatted += $argument
        }
    }
    return ($formatted -join ' ')
}

function Get-RuntimeFileVersion {
    param([string]$Directory, [string]$Name)
    $path = Join-Path $Directory $Name
    if (Test-Path -LiteralPath $path -PathType Leaf) {
        return [string](Get-Item -LiteralPath $path).VersionInfo.FileVersion
    }
    return ''
}

function Get-PropertyValue {
    param($InputObject, [string]$Name)
    if ($null -eq $InputObject) {
        return $null
    }
    $property = $InputObject.PSObject.Properties[$Name]
    if ($null -eq $property) {
        return $null
    }
    return $property.Value
}

function Test-IntegerValue {
    param($Value)
    if ($null -eq $Value) {
        return $false
    }
    return ($Value -is [int] -or $Value -is [long] -or $Value -is [int16] -or
        $Value -is [byte] -or $Value -is [sbyte] -or $Value -is [uint16] -or
        $Value -is [uint32] -or $Value -is [uint64])
}

function Test-FiniteNumber {
    param($Value)
    if ($null -eq $Value) {
        return $false
    }
    if (-not ($Value -is [int] -or $Value -is [long] -or $Value -is [double] -or $Value -is [decimal])) {
        return $false
    }
    $number = [double]$Value
    return (-not [double]::IsNaN($number)) -and (-not [double]::IsInfinity($number))
}

function Test-RowValidationReport {
    param(
        [string]$ReportPath,
        $Row,
        [string]$ExpectedModelSha256,
        [string]$ExpectedImageSha256,
        [int]$RunCount,
        [int]$ExpectedWarmupRuns
    )
    $problems = New-Object 'System.Collections.Generic.List[string]'
    try {
        $report = Get-Content -LiteralPath $ReportPath -Raw -Encoding UTF8 | ConvertFrom-Json
    }
    catch {
        return [pscustomobject]@{
            Verified = $false
            Error = 'Could not parse validation report: ' + $_.Exception.Message
        }
    }
    if ($null -eq $report) {
        return [pscustomobject]@{
            Verified = $false
            Error = 'Validation report is empty.'
        }
    }

    $schema = Get-PropertyValue -InputObject $report -Name 'schemaVersion'
    if ((-not (Test-IntegerValue -Value $schema)) -or ([long]$schema -ne 1)) {
        $problems.Add("schemaVersion=$schema")
    }
    $requestedProvider = Get-PropertyValue -InputObject $report -Name 'requestedExecutionProvider'
    if ((-not ($requestedProvider -is [string])) -or ($requestedProvider -ine $Row.ExecutionProvider)) {
        $problems.Add("requestedExecutionProvider=$requestedProvider")
    }
    $selectedProvider = Get-PropertyValue -InputObject $report -Name 'selectedExecutionProvider'
    if ((-not ($selectedProvider -is [string])) -or ($selectedProvider -ine $Row.ExecutionProvider)) {
        $problems.Add("selectedExecutionProvider=$selectedProvider")
    }
    $deviceType = Get-PropertyValue -InputObject $report -Name 'deviceType'
    if ((-not ($deviceType -is [string])) -or ($deviceType -ine $Row.DeviceType)) {
        $problems.Add("deviceType=$deviceType")
    }
    $deviceIndex = Get-PropertyValue -InputObject $report -Name 'deviceIndex'
    if ((-not (Test-IntegerValue -Value $deviceIndex)) -or ([long]$deviceIndex -ne [long]$Row.DeviceIndex)) {
        $problems.Add("deviceIndex=$deviceIndex")
    }
    $modelSha = Get-PropertyValue -InputObject $report -Name 'modelSha256'
    if ((-not ($modelSha -is [string])) -or ($modelSha -ine $ExpectedModelSha256)) {
        $problems.Add('modelSha256 mismatch')
    }
    $imageSha = Get-PropertyValue -InputObject $report -Name 'imageSha256'
    if ((-not ($imageSha -is [string])) -or ($imageSha -ine $ExpectedImageSha256)) {
        $problems.Add('imageSha256 mismatch')
    }
    $warmupRuns = Get-PropertyValue -InputObject $report -Name 'warmupRuns'
    if ((-not (Test-IntegerValue -Value $warmupRuns)) -or ([long]$warmupRuns -ne [long]$ExpectedWarmupRuns)) {
        $problems.Add("warmupRuns=$warmupRuns")
    }
    $measuredRuns = Get-PropertyValue -InputObject $report -Name 'measuredRuns'
    if ((-not (Test-IntegerValue -Value $measuredRuns)) -or ([long]$measuredRuns -ne [long]$RunCount)) {
        $problems.Add("measuredRuns=$measuredRuns")
    }
    $latency = Get-PropertyValue -InputObject $report -Name 'latencyMs'
    if ($null -eq $latency) {
        $problems.Add('latencyMs missing')
    }
    else {
        foreach ($summaryName in @('min', 'median', 'mean', 'max')) {
            if (-not (Test-FiniteNumber -Value (Get-PropertyValue -InputObject $latency -Name $summaryName))) {
                $problems.Add("latencyMs.$summaryName missing or not finite")
            }
        }
        $samplesProperty = $latency.PSObject.Properties['samples']
        if ($null -eq $samplesProperty) {
            $problems.Add('latencyMs.samples missing')
        }
        else {
            $samplesValue = $samplesProperty.Value
            if (-not ($samplesValue -is [System.Array])) {
                $problems.Add('latencyMs.samples is not an array')
            }
            else {
                $samples = @($samplesValue)
                $finiteSamples = 0
                foreach ($sample in $samples) {
                    if (Test-FiniteNumber -Value $sample) { $finiteSamples++ }
                }
                if ($samples.Count -ne $RunCount -or $finiteSamples -ne $RunCount) {
                    $problems.Add("latencyMs.samples finite=$finiteSamples count=$($samples.Count) expected=$RunCount")
                }
            }
        }
    }
    $placement = Get-PropertyValue -InputObject $report -Name 'placement'
    $placementPassed = Get-PropertyValue -InputObject $placement -Name 'passed'
    if ((-not ($placementPassed -is [bool])) -or ($placementPassed -ne $true)) {
        $problems.Add('placement.passed is not boolean true')
    }
    $targetProvider = Get-PropertyValue -InputObject $placement -Name 'targetProvider'
    if ((-not ($targetProvider -is [string])) -or ($targetProvider -ine $Row.ExecutionProvider)) {
        $problems.Add("placement.targetProvider=$targetProvider")
    }
    $totalExecutions = Get-PropertyValue -InputObject $placement -Name 'totalNodeExecutions'
    $targetExecutions = Get-PropertyValue -InputObject $placement -Name 'targetNodeExecutions'
    if ((-not (Test-IntegerValue -Value $totalExecutions)) -or
        (-not (Test-IntegerValue -Value $targetExecutions)) -or
        ([long]$totalExecutions -le 0) -or ([long]$targetExecutions -ne [long]$totalExecutions)) {
        $problems.Add("placement node executions=$targetExecutions/$totalExecutions")
    }

    if ($problems.Count -eq 0) {
        return [pscustomobject]@{ Verified = $true; Error = '' }
    }
    return [pscustomobject]@{
        Verified = $false
        Error = 'Validation report check failed: ' + ($problems -join ', ') + '.'
    }
}

function Get-HostMetadata {
    param([string]$SampleDirectory)
    $osCaption = ''
    $osVersion = [System.Environment]::OSVersion.Version.ToString()
    $osBuild = ''
    try {
        $osInfo = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
        $osCaption = [string]$osInfo.Caption
        $osVersion = [string]$osInfo.Version
        $osBuild = [string]$osInfo.BuildNumber
    }
    catch {
        # OS metadata is best-effort; the run still succeeds if CIM is unavailable.
    }
    $dotNetDescription = ''
    try {
        $dotNetDescription = [System.Runtime.InteropServices.RuntimeInformation]::FrameworkDescription
    }
    catch {
        $dotNetDescription = ''
    }
    $winMlFileVersion = Get-RuntimeFileVersion -Directory $SampleDirectory -Name 'Microsoft.Windows.AI.MachineLearning.dll'
    $ortFileVersion = Get-RuntimeFileVersion -Directory $SampleDirectory -Name 'onnxruntime.dll'
    $directMlFileVersion = Get-RuntimeFileVersion -Directory $SampleDirectory -Name 'DirectML.dll'
    $epPackages = @()
    try {
        $epPackages = @(Get-AppxPackage -ErrorAction Stop |
            Where-Object { $_.Name -like 'Microsoft.WinML.*' -or $_.Name -like 'MicrosoftCorporationII.WinML.*' } |
            Sort-Object Name |
            ForEach-Object {
                [pscustomobject]@{
                    name = $_.Name
                    version = [string]$_.Version
                    architecture = [string]$_.Architecture
                }
            })
    }
    catch {
        # Installed EP package inventory is best-effort.
    }
    $gpus = @()
    try {
        $gpus = @(Get-CimInstance Win32_VideoController -ErrorAction Stop |
            Where-Object { -not [string]::IsNullOrWhiteSpace($_.Name) } |
            ForEach-Object {
                $driverDate = ''
                if ($null -ne $_.DriverDate) {
                    try {
                        $driverDate = ([datetime]$_.DriverDate).ToString('yyyy-MM-dd')
                    }
                    catch {
                        $driverDate = [string]$_.DriverDate
                    }
                }
                $adapterRam = 0
                if ($null -ne $_.AdapterRAM) {
                    try {
                        $adapterRam = [long]$_.AdapterRAM
                    }
                    catch {
                        $adapterRam = 0
                    }
                }
                [pscustomobject]@{
                    name = [string]$_.Name
                    driverVersion = [string]$_.DriverVersion
                    driverDate = $driverDate
                    adapterRamBytes = $adapterRam
                }
            })
    }
    catch {
        # GPU metadata is best-effort.
    }
    return [pscustomobject]@{
        HostInfo = [pscustomobject]@{
            computerName = $env:COMPUTERNAME
            userName = [System.Environment]::UserName
            osCaption = $osCaption
            osVersion = $osVersion
            osBuild = $osBuild
            powerShellVersion = $PSVersionTable.PSVersion.ToString()
            runtimeDescription = $dotNetDescription
        }
        RuntimeInfo = [pscustomobject]@{
            windowsMlFileVersion = $winMlFileVersion
            ortFileVersion = $ortFileVersion
            directMlFileVersion = $directMlFileVersion
            winMlEpPackages = @($epPackages)
        }
        Gpus = @($gpus)
    }
}

$runCount = 0
if ([string]::IsNullOrWhiteSpace($Runs) -or
    (-not [int]::TryParse($Runs.Trim(), [System.Globalization.NumberStyles]::None,
        [System.Globalization.CultureInfo]::InvariantCulture, [ref]$runCount)) -or
    $runCount -lt 1 -or $runCount -gt 100) {
    Stop-Preflight 'Runs must be an integer from 1 to 100.'
}

if ([string]::IsNullOrWhiteSpace($ExpectedModelSha256) -or $ExpectedModelSha256 -notmatch '^[0-9A-Fa-f]{64}$') {
    Stop-Preflight 'ExpectedModelSha256 must be a 64-character hexadecimal SHA-256 value.'
}
if ([string]::IsNullOrWhiteSpace($ExpectedImageSha256) -or $ExpectedImageSha256 -notmatch '^[0-9A-Fa-f]{64}$') {
    Stop-Preflight 'ExpectedImageSha256 must be a 64-character hexadecimal SHA-256 value. Supply the pinned image hash for this run.'
}

$ModelPath = [System.IO.Path]::GetFullPath($ModelPath)
$ImagePath = [System.IO.Path]::GetFullPath($ImagePath)
if (-not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) {
    Stop-Preflight "Model file not found: $ModelPath"
}
if (-not (Test-Path -LiteralPath $ImagePath -PathType Leaf)) {
    Stop-Preflight "Image file not found: $ImagePath"
}

if ([string]::IsNullOrWhiteSpace($SamplePath)) {
    $SamplePath = Join-Path $PSScriptRoot 'bin\Release\net8.0-windows10.0.18362.0\win-x64\ResNetWalkthrough.exe'
}
$sampleFull = [System.IO.Path]::GetFullPath($SamplePath)
if (-not (Test-Path -LiteralPath $sampleFull -PathType Leaf)) {
    Stop-Preflight "Sample executable not found: $sampleFull. Build it first with: dotnet build .\ResNetWalkthrough.csproj -c Release -m:1"
}

$matrixEntries = New-Object 'System.Collections.Generic.List[string]'
foreach ($matrixValue in $EpMatrix) {
    foreach ($piece in ($matrixValue -split ',')) {
        $trimmed = $piece.Trim()
        if ($trimmed.Length -eq 0) {
            Stop-Preflight 'The EP matrix contains an empty entry. Use EpName:DeviceType[:DeviceIndex].'
        }
        $matrixEntries.Add($trimmed)
    }
}
if ($matrixEntries.Count -eq 0) {
    Stop-Preflight 'The EP matrix is empty. Supply at least one EpName:DeviceType[:DeviceIndex] entry.'
}
$rows = New-Object 'System.Collections.Generic.List[object]'
for ($i = 0; $i -lt $matrixEntries.Count; $i++) {
    $rows.Add((Convert-MatrixEntry -Entry $matrixEntries[$i] -EntryIndex ($i + 1)))
}

$expectedModel = $ExpectedModelSha256.ToUpperInvariant()
$expectedImage = $ExpectedImageSha256.ToUpperInvariant()
$actualModel = Get-Sha256Hex -Path $ModelPath
$actualImage = Get-Sha256Hex -Path $ImagePath
if ($actualModel -ne $expectedModel) {
    Stop-Preflight "Model SHA-256 mismatch. Expected $expectedModel, got $actualModel for $ModelPath"
}
if ($actualImage -ne $expectedImage) {
    Stop-Preflight "Image SHA-256 mismatch. Expected $expectedImage, got $actualImage for $ImagePath"
}

if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $OutputDirectory = Join-Path (Get-Location) ('ResNetValidationMatrix-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' +
        [System.Guid]::NewGuid().ToString('N').Substring(0, 8))
}
$runRoot = [System.IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $runRoot -PathType Leaf) {
    Stop-Preflight "OutputDirectory is a file, not a folder: $runRoot"
}
if (Test-Path -LiteralPath $runRoot -PathType Container) {
    $existing = @(Get-ChildItem -LiteralPath $runRoot -Force | Select-Object -First 1)
    if ($existing.Count -gt 0) {
        Stop-Preflight "OutputDirectory must be new or empty to keep runs separate: $runRoot"
    }
}
else {
    New-Item -ItemType Directory -Path $runRoot -Force | Out-Null
}

$sampleHash = Get-Sha256Hex -Path $sampleFull
$hostMetadata = Get-HostMetadata -SampleDirectory (Split-Path -Parent $sampleFull)
$hostInfo = $hostMetadata.HostInfo
$runtimeInfo = $hostMetadata.RuntimeInfo
$gpus = @($hostMetadata.Gpus)

$modelInfo = [pscustomobject]@{
    path = $ModelPath
    expectedSha256 = $expectedModel
    actualSha256 = $actualModel
    sizeBytes = (Get-Item -LiteralPath $ModelPath).Length
}
$imageInfo = [pscustomobject]@{
    path = $ImagePath
    expectedSha256 = $expectedImage
    actualSha256 = $actualImage
    sizeBytes = (Get-Item -LiteralPath $ImagePath).Length
}
$generatedAtUtc = (Get-Date).ToUniversalTime().ToString('O')

Write-Host "Model SHA-256 verified: $actualModel"
Write-Host "Image SHA-256 verified: $actualImage"
Write-Host "Output folder: $runRoot"
Write-Host "Sample: $sampleFull"

$rowResults = New-Object 'System.Collections.Generic.List[object]'
$previousErrorAction = $ErrorActionPreference
Push-Location -LiteralPath $runRoot
try {
    foreach ($row in $rows) {
        $rowFolderName = '{0:D2}-{1}-{2}-{3}' -f $row.Index, (Get-SafeName $row.ExecutionProvider),
            $row.DeviceType, $row.DeviceIndex
        $rowDirectory = Join-Path $runRoot $rowFolderName
        $profileDirectory = Join-Path $rowDirectory 'profile'
        $logPath = Join-Path $rowDirectory 'run.log'
        $exitCodePath = Join-Path $rowDirectory 'exit-code.txt'
        $commandPath = Join-Path $rowDirectory 'command.txt'
        $arguments = @()
        $commandText = ''
        $exitCode = -1
        $logLines = @()
        $status = 'Failed'
        $rowError = ''
        $validationReportPath = ''
        $validationReportVerified = $false
        $validationReportError = ''
        $stopwatch = [System.Diagnostics.Stopwatch]::StartNew()

        Write-Host ''
        Write-Host ("[{0}/{1}] {2} {3} device {4}..." -f $row.Index, $rows.Count,
            $row.ExecutionProvider, $row.DeviceType, $row.DeviceIndex)

        try {
            New-Item -ItemType Directory -Path $rowDirectory -Force | Out-Null

            $arguments = @(
                $ModelPath,
                $ImagePath,
                $row.ExecutionProvider,
                $row.DeviceType,
                [string]$row.DeviceIndex,
                '--profile',
                $profileDirectory,
                '--runs',
                [string]$runCount
            )
            if ($Download) {
                $arguments += '--download'
            }
            if ($Cache) {
                $arguments += '--cache'
            }
            $commandText = '& "' + $sampleFull + '" ' + (Format-ArgumentList -Arguments $arguments)

            $ErrorActionPreference = 'Continue'
            try {
                $rawOutput = & $sampleFull @arguments 2>&1
                $exitCode = [int]$LASTEXITCODE
            }
            finally {
                $ErrorActionPreference = $previousErrorAction
            }
            $logLines = @($rawOutput | ForEach-Object { [string]$_ })
            Write-Utf8NoBom -Path $logPath -Text (($logLines -join "`r`n") + "`r`n")
            Write-Utf8NoBom -Path $exitCodePath -Text ([string]$exitCode)
            Write-Utf8NoBom -Path $commandPath -Text ($commandText + "`r`n")

            $reportFiles = @()
            if (Test-Path -LiteralPath $profileDirectory -PathType Container) {
                $reportFiles = @(Get-ChildItem -LiteralPath $profileDirectory -Filter '*-validation.json' -ErrorAction SilentlyContinue |
                    Sort-Object Name)
            }
            if ($reportFiles.Count -eq 1) {
                $validationReportPath = Get-RelativeRunPath -Root $runRoot -Path $reportFiles[0].FullName
            }
            if ($exitCode -eq 0) {
                if ($reportFiles.Count -eq 0) {
                    $validationReportError = 'Sample exited 0 but wrote no validation report.'
                }
                elseif ($reportFiles.Count -gt 1) {
                    $validationReportError = 'Sample exited 0 and wrote multiple validation reports: ' +
                        (($reportFiles | ForEach-Object { $_.Name }) -join ', ') + '.'
                }
                else {
                    $reportCheck = Test-RowValidationReport -ReportPath $reportFiles[0].FullName -Row $row `
                        -ExpectedModelSha256 $expectedModel -ExpectedImageSha256 $expectedImage `
                        -RunCount $runCount -ExpectedWarmupRuns $SampleWarmupRuns
                    if ($reportCheck.Verified) {
                        $validationReportVerified = $true
                    }
                    else {
                        $validationReportError = $reportCheck.Error
                    }
                }
            }

            if ($exitCode -eq 0 -and $validationReportVerified) {
                $status = 'Passed'
            }
            elseif ($exitCode -eq 3 -and (($logLines -join "`n") -match 'not offered on this device/package combination|Not installed\. Re-run with --download')) {
                $status = 'Unavailable'
            }
            else {
                $status = 'Failed'
            }
        }
        catch {
            $status = 'Failed'
            $rowError = $_.Exception.Message
            $ErrorActionPreference = $previousErrorAction
            try {
                if (-not (Test-Path -LiteralPath $rowDirectory -PathType Container)) {
                    New-Item -ItemType Directory -Path $rowDirectory -Force | Out-Null
                }
                $logLines = @($logLines) + @("Matrix script error: $rowError")
                Write-Utf8NoBom -Path $logPath -Text (($logLines -join "`r`n") + "`r`n")
                Write-Utf8NoBom -Path $exitCodePath -Text ([string]$exitCode)
                if ([string]::IsNullOrEmpty($commandText) -and $arguments.Count -gt 0) {
                    $commandText = '& "' + $sampleFull + '" ' + (Format-ArgumentList -Arguments $arguments)
                }
                Write-Utf8NoBom -Path $commandPath -Text ($commandText + "`r`n")
            }
            catch {
                $rowError = $rowError + ' (could not write row files: ' + $_.Exception.Message + ')'
            }
        }
        finally {
            $ErrorActionPreference = $previousErrorAction
            $stopwatch.Stop()
        }

        $rowResult = [pscustomobject]@{
            index = $row.Index
            folder = $rowFolderName
            executionProvider = $row.ExecutionProvider
            deviceType = $row.DeviceType
            deviceIndex = $row.DeviceIndex
            status = $status
            exitCode = $exitCode
            durationSeconds = [math]::Round($stopwatch.Elapsed.TotalSeconds, 3)
            command = $commandText
            arguments = @($arguments)
            logPath = (Get-RelativeRunPath -Root $runRoot -Path $logPath)
            exitCodePath = (Get-RelativeRunPath -Root $runRoot -Path $exitCodePath)
            commandPath = (Get-RelativeRunPath -Root $runRoot -Path $commandPath)
            validationReportPath = $validationReportPath
            validationReportVerified = $validationReportVerified
            validationReportError = $validationReportError
            error = $rowError
        }
        $rowResults.Add($rowResult)

        Write-Host ("    exit code {0}; {1}; {2:F2}s; log {3}" -f $exitCode, $rowResult.status,
            $stopwatch.Elapsed.TotalSeconds, $rowResult.logPath)
        if (-not [string]::IsNullOrEmpty($rowError)) {
            Write-Host ("    error: {0}" -f $rowError)
        }
        elseif (-not [string]::IsNullOrEmpty($validationReportError)) {
            Write-Host ("    report: {0}" -f $validationReportError)
        }
    }
}
finally {
    $ErrorActionPreference = $previousErrorAction
    Pop-Location
}

$passedRows = @($rowResults | Where-Object { $_.status -eq 'Passed' })
$unavailableRows = @($rowResults | Where-Object { $_.status -eq 'Unavailable' })
$failedRows = @($rowResults | Where-Object { $_.status -eq 'Failed' })
$overallExitCode = 0
if ($failedRows.Count -gt 0) {
    $overallExitCode = $MatrixFailureExitCode
}
$summaryData = [pscustomobject]@{
    schemaVersion = 1
    generatedAtUtc = $generatedAtUtc
    hashesVerified = $true
    samplePath = $sampleFull
    sampleSha256 = $sampleHash
    runs = $runCount
    profileEnabled = $true
    download = [bool]$Download
    cache = [bool]$Cache
    model = $modelInfo
    image = $imageInfo
    host = $hostInfo
    runtime = $runtimeInfo
    gpus = @($gpus)
    rowCount = $rowResults.Count
    passedCount = $passedRows.Count
    unavailableCount = $unavailableRows.Count
    failedCount = $failedRows.Count
    overallExitCode = $overallExitCode
    rows = @($rowResults.ToArray())
}
$summaryJsonPath = Join-Path $runRoot 'matrix-summary.json'
$summaryTextPath = Join-Path $runRoot 'matrix-summary.txt'
$summaryJson = ConvertTo-Json -InputObject $summaryData -Depth 10
Write-Utf8NoBom -Path $summaryJsonPath -Text ($summaryJson + "`r`n")

$summaryLines = New-Object 'System.Collections.Generic.List[string]'
$summaryLines.Add('ResNet validation matrix')
$summaryLines.Add('Generated: ' + $generatedAtUtc)
$summaryLines.Add('Host: ' + $hostInfo.computerName + ' | ' + $hostInfo.osCaption + ' ' + $hostInfo.osVersion)
$summaryLines.Add('Sample: ' + $sampleFull)
$summaryLines.Add('Sample SHA-256: ' + $sampleHash)
$summaryLines.Add('Model: ' + $modelInfo.path)
$summaryLines.Add('Model SHA-256: ' + $modelInfo.actualSha256 + ' (verified)')
$summaryLines.Add('Image: ' + $imageInfo.path)
$summaryLines.Add('Image SHA-256: ' + $imageInfo.actualSha256 + ' (verified)')
$summaryLines.Add('Runtime: Windows ML ' + $runtimeInfo.windowsMlFileVersion + '; ORT ' + $runtimeInfo.ortFileVersion + '; DirectML ' + $runtimeInfo.directMlFileVersion)
foreach ($package in @($runtimeInfo.winMlEpPackages)) {
    $summaryLines.Add(('EP package: {0} {1} [{2}]' -f $package.name, $package.version, $package.architecture))
}
foreach ($gpu in @($gpus)) {
    $summaryLines.Add(('GPU: {0}; driver {1}' -f $gpu.name, $gpu.driverVersion))
}
$summaryLines.Add('Runs: ' + $runCount + ' (' + $SampleWarmupRuns + ' warmups excluded); download=' + [bool]$Download + '; cache=' + [bool]$Cache)
$summaryLines.Add('')
$summaryLines.Add(('{0,-4} {1,-34} {2,-4} {3,-3} {4,-7} {5,-11} {6}' -f 'Row', 'Execution provider', 'Dev', 'Idx', 'Exit', 'Status', 'Log'))
$summaryLines.Add(('-' * 108))
foreach ($result in $rowResults) {
    $summaryLines.Add(('{0,-4} {1,-34} {2,-4} {3,-3} {4,-7} {5,-11} {6}' -f
        $result.index, $result.executionProvider, $result.deviceType, $result.deviceIndex,
        $result.exitCode, $result.status, $result.logPath))
}
$summaryLines.Add('')
$summaryLines.Add(('Rows: {0}; passed: {1}; unavailable: {2}; failed: {3}; overall exit code: {4}' -f
    $summaryData.rowCount, $summaryData.passedCount, $summaryData.unavailableCount, $summaryData.failedCount, $overallExitCode))
Write-Utf8NoBom -Path $summaryTextPath -Text (($summaryLines.ToArray() -join "`r`n") + "`r`n")

Write-Host ''
Write-Host 'ResNet validation matrix summary:'
foreach ($line in $summaryLines) {
    Write-Host $line
}
Write-Host ''
Write-Host "Summary JSON: $summaryJsonPath"
Write-Host "Summary text: $summaryTextPath"
if ($overallExitCode -ne 0) {
    Write-Host ("Matrix completed with {0} failed row(s). Logs and exit codes were saved." -f $failedRows.Count)
}
elseif ($unavailableRows.Count -gt 0) {
    Write-Host ("Matrix completed: {0} passed, {1} unavailable, 0 failed." -f $passedRows.Count, $unavailableRows.Count)
}
else {
    Write-Host ("Matrix completed: all {0} row(s) passed." -f $passedRows.Count)
}
exit $overallExitCode
