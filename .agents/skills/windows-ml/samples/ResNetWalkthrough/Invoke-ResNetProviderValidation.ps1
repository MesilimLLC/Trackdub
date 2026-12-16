#requires -Version 5.1
<#
.SYNOPSIS
Runs ResNetWalkthrough for explicit providers under a Windows ML ETW trace and checks placement and latency.

.DESCRIPTION
For each requested provider, this script:
1. Starts Windows Performance Recorder with Microsoft's WinML.wprp profile.
2. Runs ResNetWalkthrough with --profile for warmup runs and the requested number of measured runs.
3. Stops WPR and decodes the ETL trace with built-in tracerpt.exe.
4. Reads the Task=EpDeviceUsage ETW events with the same fields Microsoft's rundown log uses
   (executionProviderType, hardwareDeviceType, assignedNodeCount) and computes CPU Fallback as
   NONE, PARTIAL, FULL or UNKNOWN.
5. Checks that the requested provider has assigned nodes on GPU, that every session reports
   CPU Fallback NONE, and that any "All nodes placed on [provider]" ORT log message agrees when present.
6. Reads the sample's ORT event-trace report and latency samples with the shared strict
   report checks, then writes etw-result.json.

Prerequisites: an elevated PowerShell window, wpr.exe, tracerpt.exe, and Microsoft's WinML.wprp
profile from https://github.com/microsoft/WindowsML/tree/main/Tools/capture-logs.
ETW capture requires administrator privileges. The sample itself does not.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ModelPath,

    [Parameter(Mandatory = $true)]
    [string]$ImagePath,

    [ValidateNotNullOrEmpty()]
    [string[]]$Providers = @('WebGpuExecutionProvider', 'NvTensorRtRtxExecutionProvider'),

    [string]$OutputDirectory = '',

    [ValidateRange(1, 100)]
    [int]$Runs = 5,

    [Parameter(Mandatory = $true)]
    [string]$WprProfilePath,

    [string]$SamplePath = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'ResNetValidationReportChecks.ps1')

function Resolve-ExistingFilePath {
    param([string]$Path, [string]$Description)
    try {
        $resolved = Resolve-Path -LiteralPath $Path -ErrorAction Stop
        if ($resolved.Provider.Name -ne 'FileSystem' -or
            -not (Test-Path -LiteralPath $resolved.ProviderPath -PathType Leaf -ErrorAction Stop)) {
            throw 'The path is not a file-system file.'
        }
        return $resolved.ProviderPath
    }
    catch {
        throw "$Description file not found or could not be resolved: $Path. $($_.Exception.Message)"
    }
}

function Test-IsAdministrator {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Get-EventField {
    param([hashtable]$Fields, [string]$Name)
    if ($Fields.ContainsKey($Name)) {
        return $Fields[$Name]
    }
    return ''
}

function Get-CpuFallbackResult {
    param([object[]]$DeviceRows)

    $providers = @()
    foreach ($providerGroup in ($DeviceRows | Group-Object ExecutionProvider)) {
        $deviceTypes = @($providerGroup.Group | ForEach-Object { $_.DeviceType } |
            Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | Sort-Object -Unique)
        $nodes = @($providerGroup.Group | ForEach-Object { [int]$_.AssignedNodes })
        $maxNodes = 0
        if ($nodes.Count -gt 0) {
            $maxNodes = [int]($nodes | Measure-Object -Maximum).Maximum
        }
        $acceleratorTypes = @($deviceTypes | Where-Object { $_ -ine 'CPU' })
        $cpuOnly = ($acceleratorTypes.Count -eq 0)
        $providers += [pscustomobject]@{
            Name = $providerGroup.Name
            DeviceTypes = $deviceTypes
            Nodes = $maxNodes
            CpuOnly = $cpuOnly
        }
    }

    $mixed = @($providers | Where-Object {
        (-not $_.CpuOnly) -and ($_.DeviceTypes -contains 'CPU') -and ($_.Nodes -gt 0)
    })
    if ($mixed.Count -gt 0) {
        $names = ($mixed | ForEach-Object { "$($_.Name) ($($_.DeviceTypes -join ', '))" }) -join ', '
        return "UNKNOWN - $names was assigned nodes on both CPU and an accelerator; the trace does not show how many ran on CPU"
    }

    $cpuNodes = 0
    foreach ($provider in @($providers | Where-Object { $_.CpuOnly })) {
        $cpuNodes += $provider.Nodes
    }
    $accelerators = @($providers | Where-Object { -not $_.CpuOnly })
    $acceleratorNodes = 0
    foreach ($provider in $accelerators) {
        $acceleratorNodes += $provider.Nodes
    }

    if ($accelerators.Count -gt 0 -and $acceleratorNodes -eq 0) {
        $names = ($accelerators | ForEach-Object { "$($_.Name) ($($_.DeviceTypes -join ', '))" }) -join ', '
        return "FULL - all $cpuNodes nodes ran on CPU; $names was selected but assigned 0 nodes"
    }
    if ($accelerators.Count -gt 0 -and $cpuNodes -gt 0) {
        return "PARTIAL - $cpuNodes of $($cpuNodes + $acceleratorNodes) nodes ran on CPU"
    }
    if ($accelerators.Count -gt 0) {
        $deviceTypes = ($accelerators | ForEach-Object { $_.DeviceTypes } |
            Where-Object { $_ -ine 'CPU' } | Sort-Object -Unique) -join ' and '
        return "NONE - all $acceleratorNodes nodes ran on $deviceTypes"
    }
    return 'N/A - the session uses only CPU execution providers'
}

$providerNames = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
foreach ($provider in $Providers) {
    if ([string]::IsNullOrWhiteSpace($provider) -or $provider -notmatch '^[A-Za-z0-9_.]+$' -or
        $provider -eq '.' -or $provider -eq '..') {
        throw "Invalid provider name: '$provider'."
    }
    if (-not $providerNames.Add($provider)) {
        throw "Duplicate provider requested: $provider. Each provider can be captured only once per run."
    }
}

if (-not (Test-IsAdministrator)) {
    throw 'Run this script in an elevated PowerShell window. WPR ETW capture requires administrator privileges.'
}

$modelFull = Resolve-ExistingFilePath -Path $ModelPath -Description 'Model'
$imageFull = Resolve-ExistingFilePath -Path $ImagePath -Description 'Image'
try {
    $expectedModelSha256 = (Get-ResNetSha256Hex -Path $modelFull).ToUpperInvariant()
    $expectedImageSha256 = (Get-ResNetSha256Hex -Path $imageFull).ToUpperInvariant()
}
catch {
    throw "Could not read a model or image input: $($_.Exception.Message)"
}
$sampleWarmupRuns = 2

$wprProfileFull = Resolve-ExistingFilePath -Path $WprProfilePath -Description 'WinML.wprp profile'

if ([string]::IsNullOrWhiteSpace($SamplePath)) {
    $SamplePath = Join-Path $PSScriptRoot 'bin\Release\net8.0-windows10.0.18362.0\win-x64\ResNetWalkthrough.exe'
}
$sampleFull = Resolve-ExistingFilePath -Path $SamplePath -Description 'Sample executable'

if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $OutputDirectory = Join-Path (Get-Location).ProviderPath 'ResNetValidation'
}
try {
    $outputFull = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
}
catch {
    throw "Could not resolve output directory '$OutputDirectory': $($_.Exception.Message)"
}

$wprCommand = Get-Command wpr.exe -ErrorAction SilentlyContinue
if ($null -eq $wprCommand) {
    throw 'wpr.exe was not found. Install Windows Performance Toolkit.'
}
$wprPath = $wprCommand.Source

$tracerptCommand = Get-Command tracerpt.exe -ErrorAction SilentlyContinue
if ($null -eq $tracerptCommand) {
    throw 'tracerpt.exe was not found.'
}
$tracerptPath = $tracerptCommand.Source

New-Item -ItemType Directory -Path $outputFull -Force | Out-Null
$runStamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$runDirectory = Join-Path $outputFull ("resnet-validation-$runStamp-$([Guid]::NewGuid().ToString('N'))")
New-Item -ItemType Directory -Path $runDirectory | Out-Null

$overallFailures = New-Object 'System.Collections.Generic.List[string]'

foreach ($provider in $Providers) {
    Write-Host ''
    Write-Host "=== $provider ==="
    $providerDirectory = Join-Path $runDirectory $provider
    $profileDirectory = Join-Path $providerDirectory 'profile'
    New-Item -ItemType Directory -Path $providerDirectory -Force | Out-Null

    $etlPath = Join-Path $providerDirectory 'winml_trace.etl'
    $sampleLogPath = Join-Path $providerDirectory 'sample.log'
    $tracerptLogPath = Join-Path $providerDirectory 'tracerpt.log'
    $traceXmlPath = Join-Path $providerDirectory 'winml_trace.xml'
    $sampleExitCode = -1
    $wprStopExitCode = $null
    $traceStarted = $false
    $sampleOutput = @()

    try {
        Write-Host 'Starting Windows ML ETW trace...'
        & $wprPath -start $wprProfileFull -filemode
        if ($LASTEXITCODE -ne 0) {
            throw "wpr -start failed with exit code $LASTEXITCODE."
        }
        $traceStarted = $true

        $sampleArguments = @($modelFull, $imageFull, $provider, 'GPU', '0', '--profile', $profileDirectory, '--runs', "$Runs")
        $previousErrorAction = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            $rawSampleOutput = & $sampleFull @sampleArguments 2>&1
            $sampleExitCode = $LASTEXITCODE
        }
        finally {
            $ErrorActionPreference = $previousErrorAction
        }
        $sampleOutput = @($rawSampleOutput | ForEach-Object { [string]$_ })
    }
    finally {
        if ($traceStarted) {
            $previousErrorAction = $ErrorActionPreference
            $ErrorActionPreference = 'Continue'
            try {
                & $wprPath -stop $etlPath
                $wprStopExitCode = [int]$LASTEXITCODE
            }
            catch {
                $wprStopExitCode = -1
                Write-Warning "wpr -stop could not be completed: $($_.Exception.Message)"
            }
            finally {
                $ErrorActionPreference = $previousErrorAction
            }
            if ($wprStopExitCode -ne 0) {
                Write-Warning "wpr -stop failed with exit code $wprStopExitCode. The ETL file may be incomplete."
            }
        }
        $sampleOutput | Set-Content -LiteralPath $sampleLogPath -Encoding UTF8
        foreach ($line in $sampleOutput) {
            Write-Host $line
        }
    }
    Write-Host "Sample exit code: $sampleExitCode"

    $sampleProcessId = 0
    foreach ($line in $sampleOutput) {
        if ($line -match '^Process ID:\s*(\d+)\s*$') {
            $sampleProcessId = [int]$matches[1]
        }
    }

    $sampleReportPath = ''
    $sampleReportError = ''
    $reportCheck = $null
    $sampleReportUnusable = $false
    $ortPlacementPassed = $false
    $sampleReportValid = $false
    $latencyReportValid = $false
    $sampleReportMeasuredRuns = 0
    $sampleReportSchemaVersion = 0
    $sampleReportFiles = @(Get-ResNetValidationReportFiles -ProfileDirectory $profileDirectory)
    if ($sampleReportFiles.Count -eq 1) {
        $sampleReportPath = $sampleReportFiles[0].FullName
        $reportCheck = Test-ResNetValidationReport -ReportPath $sampleReportPath `
            -ExpectedExecutionProvider $provider -ExpectedDeviceType 'GPU' -ExpectedDeviceIndex 0 `
            -ExpectedModelSha256 $expectedModelSha256 -ExpectedImageSha256 $expectedImageSha256 `
            -RunCount $Runs -ExpectedWarmupRuns $sampleWarmupRuns
        $sampleReportSchemaVersion = [int]$reportCheck.SchemaVersion
        $sampleReportMeasuredRuns = [long]$reportCheck.MeasuredRuns
        $ortPlacementPassed = [bool]$reportCheck.PlacementPassed
        $sampleReportValid = [bool]$reportCheck.BaseChecksPassed
        $latencyReportValid = [bool]$reportCheck.LatencyReportValid
        if (-not $reportCheck.Passed) {
            $sampleReportError = $reportCheck.Error
        }
        if (-not [bool]$reportCheck.ReportReadable) {
            $sampleReportUnusable = $true
        }
    }
    elseif ($sampleReportFiles.Count -gt 1) {
        $sampleReportError = 'Sample wrote multiple validation reports: ' +
            (($sampleReportFiles | ForEach-Object { $_.Name }) -join ', ') + '.'
        $sampleReportUnusable = $true
    }
    else {
        $sampleReportError = 'Sample wrote no validation report.'
        $sampleReportUnusable = $true
    }

    $tracerptExitCode = -1
    $tracerptOutput = @()
    if (Test-Path -LiteralPath $etlPath -PathType Leaf) {
        $previousErrorAction = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            $rawTracerptOutput = & $tracerptPath -l $etlPath -o $traceXmlPath -of XML -y 2>&1
            $tracerptExitCode = $LASTEXITCODE
        }
        finally {
            $ErrorActionPreference = $previousErrorAction
        }
        $tracerptOutput = @($rawTracerptOutput | ForEach-Object { [string]$_ })
    }
    $tracerptOutput | Set-Content -LiteralPath $tracerptLogPath -Encoding UTF8

    $deviceUsageRecords = New-Object 'System.Collections.Generic.List[object]'
    $ortPlacementMessages = New-Object 'System.Collections.Generic.List[string]'
    $sessionCreationFailures = New-Object 'System.Collections.Generic.List[string]'
    $etwParseError = ''
    if ($tracerptExitCode -ne 0) {
        $etwParseError = "tracerpt.exe failed with exit code $tracerptExitCode."
    }
    elseif (-not (Test-Path -LiteralPath $traceXmlPath -PathType Leaf)) {
        $etwParseError = "tracerpt.exe did not create $traceXmlPath."
    }
    elseif ($sampleProcessId -le 0) {
        $etwParseError = 'Sample output did not report a process ID, so ETW events could not be matched to the sample process.'
    }
    else {
        try {
            [xml]$traceXml = Get-Content -LiteralPath $traceXmlPath -Raw -Encoding UTF8
            $eventNodes = $traceXml.SelectNodes("//*[local-name()='Event']")
            $seenUsage = @{}
            foreach ($eventNode in $eventNodes) {
                $execution = $eventNode.SelectSingleNode(
                    "./*[local-name()='System']/*[local-name()='Execution']")
                if ($null -eq $execution -or
                    $execution.GetAttribute('ProcessID') -ne "$sampleProcessId") {
                    continue
                }

                $taskNode = $eventNode.SelectSingleNode(
                    "./*[local-name()='RenderingInfo']/*[local-name()='Task']")
                $task = ''
                if ($null -ne $taskNode) {
                    $task = $taskNode.InnerText.Trim()
                }
                if ($task -ne 'EpDeviceUsage' -and
                    $task -ne 'ONNXRuntimeLogEvent' -and
                    $task -ne 'SessionCreationEnd') {
                    continue
                }

                $fields = @{}
                foreach ($dataNode in $eventNode.SelectNodes(
                    "./*[local-name()='EventData']/*[local-name()='Data']")) {
                    $name = $dataNode.GetAttribute('Name')
                    if (-not [string]::IsNullOrEmpty($name)) {
                        $fields[$name] = $dataNode.InnerText.Trim()
                    }
                }

                if ($task -eq 'EpDeviceUsage') {
                    $assignedNodes = 0
                    if ($fields.ContainsKey('assignedNodeCount')) {
                        $digits = $fields['assignedNodeCount'] -replace '[^0-9]', ''
                        if ($digits.Length -gt 0) {
                            $assignedNodes = [int]$digits
                        }
                    }
                    $usage = [pscustomobject]@{
                        SessionId = Get-EventField $fields 'sessionId'
                        ExecutionProvider = Get-EventField $fields 'executionProviderType'
                        DeviceType = Get-EventField $fields 'hardwareDeviceType'
                        HardwareVendor = Get-EventField $fields 'hardwareVendor'
                        HardwareVendorId = Get-EventField $fields 'hardwareVendorId'
                        HardwareDeviceId = Get-EventField $fields 'hardwareDeviceId'
                        EpVendor = Get-EventField $fields 'epVendor'
                        EpVersion = Get-EventField $fields 'epVersion'
                        AssignedNodes = $assignedNodes
                        RuntimeVersion = Get-EventField $fields 'runtimeVersion'
                        FrameworkName = Get-EventField $fields 'frameworkName'
                    }
                    $usageKey = "$($usage.SessionId)|$($usage.ExecutionProvider)|$($usage.DeviceType)|$($usage.HardwareVendor)|$($usage.AssignedNodes)"
                    if (-not $seenUsage.ContainsKey($usageKey)) {
                        $seenUsage[$usageKey] = $true
                        $deviceUsageRecords.Add($usage)
                    }
                }
                elseif ($task -eq 'ONNXRuntimeLogEvent') {
                    $location = if ($fields.ContainsKey('location')) { $fields['location'] } else { '' }
                    $message = if ($fields.ContainsKey('message')) { $fields['message'] } else { '' }
                    if ([string]::IsNullOrWhiteSpace($message)) {
                        continue
                    }
                    if ($location -match 'VerifyEachNodeIsAssignedToAnEp' -or
                        $message -match 'nodes placed on|All nodes placed on') {
                        $ortPlacementMessages.Add($message)
                    }
                }
                elseif ($task -eq 'SessionCreationEnd') {
                    if ($fields.ContainsKey('isSuccess') -and $fields['isSuccess'] -ine 'true') {
                        $sessionCreationFailures.Add(
                            "Session $($fields['sessionId']) creation failed: $($fields['errorMessage'])")
                    }
                }
            }
        }
        catch {
            $etwParseError = "Failed to parse tracerpt XML: $($_.Exception.Message)"
        }
    }

    $deviceUsage = @($deviceUsageRecords.ToArray())
    $sessionSummaries = @()
    $fallbackResults = @()
    $targetGpuUsage = @()
    $ortAllNodesMessages = @()
    $ortPlacementMatched = $false
    $targetAssignedNodes = 0
    $etwPlacementPassed = $false
    $rundownError = $etwParseError

    if ([string]::IsNullOrWhiteSpace($rundownError)) {
        $targetGpuUsage = @($deviceUsage | Where-Object {
            ($_.ExecutionProvider -ieq $provider) -and ($_.DeviceType -ieq 'GPU')
        })
        $sessionIds = @($deviceUsage | ForEach-Object { $_.SessionId } | Sort-Object -Unique)
        foreach ($sessionId in $sessionIds) {
            $sessionRows = @($deviceUsage | Where-Object { $_.SessionId -eq $sessionId })
            $fallback = Get-CpuFallbackResult -DeviceRows $sessionRows
            $fallbackResults += $fallback
            $sessionSummaries += [pscustomobject]@{
                SessionId = $sessionId
                CpuFallback = $fallback
                DeviceUsage = @($sessionRows)
            }
        }

        $assignedGpuUsage = @($targetGpuUsage | Where-Object { $_.AssignedNodes -gt 0 })
        if ($assignedGpuUsage.Count -gt 0) {
            $targetAssignedNodes = [int](
                @($assignedGpuUsage | ForEach-Object { $_.AssignedNodes }) |
                Measure-Object -Maximum).Maximum
        }

        $ortAllNodesMessages = @($ortPlacementMessages | Where-Object {
            $_ -match 'All nodes placed on \[([^\]]+)\]\. Number of nodes: (\d+)'
        })
        foreach ($message in $ortAllNodesMessages) {
            if ($message -match 'All nodes placed on \[([^\]]+)\]\. Number of nodes: (\d+)') {
                if ($matches[1] -ieq $provider -and
                    $targetAssignedNodes -gt 0 -and
                    [int]$matches[2] -eq $targetAssignedNodes) {
                    $ortPlacementMatched = $true
                }
            }
        }
        $ortMismatch = ($ortAllNodesMessages.Count -gt 0) -and (-not $ortPlacementMatched)
        $allCpuFallbackNone = ($fallbackResults.Count -gt 0) -and
            (@($fallbackResults | Where-Object { $_ -notmatch '^NONE\b' }).Count -eq 0)

        if ($sessionCreationFailures.Count -gt 0) {
            $rundownError = "Session creation failed in ETW trace: $($sessionCreationFailures -join '; ')"
        }
        elseif ($deviceUsage.Count -eq 0) {
            $rundownError = "No EpDeviceUsage ETW events were found for sample PID $sampleProcessId."
        }
        elseif ($fallbackResults.Count -eq 0) {
            $rundownError = "Could not compute CPU Fallback for sample PID $sampleProcessId."
        }
        elseif ($targetGpuUsage.Count -eq 0) {
            $rundownError = "ETW trace has no EpDeviceUsage event for $provider with HardwareDeviceType = GPU."
        }
        elseif ($targetAssignedNodes -le 0) {
            $rundownError = "ETW trace reports 0 assigned nodes for $provider on GPU."
        }
        elseif (-not $allCpuFallbackNone) {
            $rundownError = "ETW CPU Fallback is not NONE: $($fallbackResults -join '; ')."
        }
        elseif ($ortMismatch) {
            $rundownError = "ORT placement log does not match $provider with $targetAssignedNodes assigned node(s): $($ortAllNodesMessages -join '; ')"
        }
        else {
            $etwPlacementPassed = $true
            $rundownError = ''
        }
    }

    $providerFailures = New-Object 'System.Collections.Generic.List[string]'
    if ($sampleExitCode -ne 0) {
        $providerFailures.Add("Sample exited with code $sampleExitCode.")
    }
    if ($null -ne $wprStopExitCode -and $wprStopExitCode -ne 0) {
        $providerFailures.Add("wpr -stop failed with exit code $wprStopExitCode.")
    }
    if ($sampleReportUnusable) {
        if ([string]::IsNullOrEmpty($sampleReportError)) {
            $providerFailures.Add('Sample validation report was missing, multiple or unreadable.')
        }
        else {
            $providerFailures.Add($sampleReportError)
        }
    }
    else {
        if (-not $ortPlacementPassed) {
            $providerFailures.Add('ORT event-trace node placement check did not pass.')
        }
        if (-not $sampleReportValid) {
            if ($null -ne $reportCheck -and $reportCheck.BaseProblems.Count -gt 0) {
                $providerFailures.Add('Sample validation report check failed: ' + ($reportCheck.BaseProblems -join ', ') + '.')
            }
            elseif ([string]::IsNullOrEmpty($sampleReportError)) {
                $providerFailures.Add('Sample validation report check did not pass.')
            }
            else {
                $providerFailures.Add($sampleReportError)
            }
        }
        if (-not $latencyReportValid) {
            $providerFailures.Add("Sample validation report did not contain $Runs finite measured latency samples.")
        }
    }
    if (-not $etwPlacementPassed) {
        $providerFailures.Add("Windows ML ETW placement check failed: $rundownError")
    }

    $result = [pscustomobject]@{
        Provider = $provider
        Passed = ($providerFailures.Count -eq 0)
        SampleExitCode = $sampleExitCode
        WprStopExitCode = $wprStopExitCode
        SampleProcessId = $sampleProcessId
        Runs = $Runs
        EtlPath = $etlPath
        TraceXmlPath = $traceXmlPath
        TracerptLogPath = $tracerptLogPath
        SampleLogPath = $sampleLogPath
        SampleValidationReportPath = $sampleReportPath
        SampleValidationReportError = $sampleReportError
        OrtProfilePlacementPassed = $ortPlacementPassed
        SampleReportSchemaVersion = $sampleReportSchemaVersion
        SampleReportValid = $sampleReportValid
        LatencyReportValid = $latencyReportValid
        SampleReportMeasuredRuns = $sampleReportMeasuredRuns
        WindowsMlEtw = [pscustomobject]@{
            Passed = $etwPlacementPassed
            AssignedNodesOnRequestedGpuProvider = $targetAssignedNodes
            CpuFallbackResults = @($fallbackResults)
            Sessions = @($sessionSummaries)
            OrtPlacementLogMatched = $ortPlacementMatched
            OrtAllNodesPlacedMessages = @($ortAllNodesMessages)
            OrtPlacementMessages = @($ortPlacementMessages.ToArray())
            Error = $rundownError
        }
        Failures = @($providerFailures.ToArray())
    }
    $resultPath = Join-Path $providerDirectory 'etw-result.json'
    ConvertTo-Json -InputObject $result -Depth 10 | Set-Content -LiteralPath $resultPath -Encoding UTF8

    Write-Host "ORT event-trace placement passed: $ortPlacementPassed"
    Write-Host ("Sample report: base checks valid = $sampleReportValid; latency samples valid = $latencyReportValid " +
        "($sampleReportMeasuredRuns measured)")
    Write-Host ("Windows ML ETW: assigned nodes on requested GPU provider = $targetAssignedNodes; " +
        "CPU fallback = $($fallbackResults -join '; '); ORT placement log matched = $ortPlacementMatched; passed = $etwPlacementPassed")
    Write-Host "ETW result: $resultPath"
    foreach ($failure in $providerFailures) {
        Write-Warning $failure
        $overallFailures.Add("${provider}: $failure")
    }
}

Write-Host ''
if ($overallFailures.Count -gt 0) {
    Write-Host 'Placement and timing validation FAILED:'
    foreach ($failure in $overallFailures) {
        Write-Host " - $failure"
    }
    exit 1
}

Write-Host "Placement and timing validation passed for: $($Providers -join ', ')"
Write-Host "Outputs: $runDirectory"
exit 0
