#requires -Version 5.1
<#
.SYNOPSIS
Shared strict validation-report checks for the ResNetWalkthrough validation scripts.

.DESCRIPTION
Dot-source this file to share report discovery, SHA-256 hashing and strict
validation-report checks between Invoke-ResNetValidationMatrix.ps1 and
Invoke-ResNetProviderValidation.ps1.

The strict check verifies schema version 1, requested and selected execution
provider, device type and index, model and image SHA-256 hashes, warmup and
measured run counts, boolean placement.passed=true with all node executions on
the requested provider, a finite latency summary, and the requested number of
finite latency samples. Base problems (report identity and placement) and
latency problems are reported separately so callers can keep their own failure
messages while using the same checks.
#>

function Get-ResNetSha256Hex {
    param([string]$Path)
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash
}

function Get-ResNetValidationReportFiles {
    param([string]$ProfileDirectory)
    if ([string]::IsNullOrWhiteSpace($ProfileDirectory)) {
        return @()
    }
    if (-not (Test-Path -LiteralPath $ProfileDirectory -PathType Container)) {
        return @()
    }
    return @(Get-ChildItem -LiteralPath $ProfileDirectory -Filter '*-validation.json' -ErrorAction SilentlyContinue |
        Sort-Object Name)
}

function Get-ResNetValidationReportProperty {
    param($InputObject, [string]$Name)
    if ($null -eq $InputObject) {
        return $null
    }
    $property = $InputObject.PSObject.Properties[$Name]
    if ($null -eq $property) {
        return $null
    }
    return ,$property.Value
}

function Test-ResNetValidationReportInteger {
    param($Value)
    if ($null -eq $Value) {
        return $false
    }
    return ($Value -is [int] -or $Value -is [long] -or $Value -is [int16] -or
        $Value -is [byte] -or $Value -is [sbyte] -or $Value -is [uint16] -or
        $Value -is [uint32] -or $Value -is [uint64])
}

function Test-ResNetValidationReportFiniteNumber {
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

function Test-ResNetValidationReport {
    param(
        [Parameter(Mandatory = $true)]
        [string]$ReportPath,

        [Parameter(Mandatory = $true)]
        [string]$ExpectedExecutionProvider,

        [Parameter(Mandatory = $true)]
        [string]$ExpectedDeviceType,

        [int]$ExpectedDeviceIndex = 0,

        [Parameter(Mandatory = $true)]
        [string]$ExpectedModelSha256,

        [Parameter(Mandatory = $true)]
        [string]$ExpectedImageSha256,

        [Parameter(Mandatory = $true)]
        [int]$RunCount,

        [int]$ExpectedWarmupRuns = 2
    )

    $baseProblems = New-Object 'System.Collections.Generic.List[string]'
    $latencyProblems = New-Object 'System.Collections.Generic.List[string]'
    $result = [pscustomobject]@{
        Passed = $false
        ReportReadable = $false
        BaseChecksPassed = $false
        LatencyReportValid = $false
        PlacementPassed = $false
        SchemaVersion = 0
        MeasuredRuns = 0
        Error = ''
        BaseProblems = @()
    }

    $rawReport = $null
    try {
        $rawReport = Get-Content -LiteralPath $ReportPath -Raw -Encoding UTF8 -ErrorAction Stop
    }
    catch {
        $result.Error = 'Could not parse validation report: ' + $_.Exception.Message
        return $result
    }
    if ($null -eq $rawReport -or [string]::IsNullOrWhiteSpace($rawReport)) {
        $result.Error = 'Validation report is empty.'
        return $result
    }
    if (-not $rawReport.TrimStart().StartsWith('{')) {
        $result.Error = 'Validation report root must be a JSON object.'
        return $result
    }

    $report = $null
    try {
        $report = $rawReport | ConvertFrom-Json
    }
    catch {
        $result.Error = 'Could not parse validation report: ' + $_.Exception.Message
        return $result
    }
    if ($null -eq $report) {
        $result.Error = 'Validation report is empty.'
        return $result
    }
    $result.ReportReadable = $true

    $schema = Get-ResNetValidationReportProperty -InputObject $report -Name 'schemaVersion'
    if ((Test-ResNetValidationReportInteger -Value $schema) -and ([long]$schema -eq 1)) {
        $result.SchemaVersion = [long]$schema
    }
    else {
        $baseProblems.Add("schemaVersion=$schema")
    }

    $requestedProvider = Get-ResNetValidationReportProperty -InputObject $report -Name 'requestedExecutionProvider'
    if ((-not ($requestedProvider -is [string])) -or ($requestedProvider -ine $ExpectedExecutionProvider)) {
        $baseProblems.Add("requestedExecutionProvider=$requestedProvider")
    }

    $selectedProvider = Get-ResNetValidationReportProperty -InputObject $report -Name 'selectedExecutionProvider'
    if ((-not ($selectedProvider -is [string])) -or ($selectedProvider -ine $ExpectedExecutionProvider)) {
        $baseProblems.Add("selectedExecutionProvider=$selectedProvider")
    }

    $deviceType = Get-ResNetValidationReportProperty -InputObject $report -Name 'deviceType'
    if ((-not ($deviceType -is [string])) -or ($deviceType -ine $ExpectedDeviceType)) {
        $baseProblems.Add("deviceType=$deviceType")
    }

    $deviceIndex = Get-ResNetValidationReportProperty -InputObject $report -Name 'deviceIndex'
    if ((-not (Test-ResNetValidationReportInteger -Value $deviceIndex)) -or
        ([long]$deviceIndex -ne [long]$ExpectedDeviceIndex)) {
        $baseProblems.Add("deviceIndex=$deviceIndex")
    }

    $modelSha = Get-ResNetValidationReportProperty -InputObject $report -Name 'modelSha256'
    if ((-not ($modelSha -is [string])) -or ($modelSha -ine $ExpectedModelSha256)) {
        $baseProblems.Add('modelSha256 mismatch')
    }

    $imageSha = Get-ResNetValidationReportProperty -InputObject $report -Name 'imageSha256'
    if ((-not ($imageSha -is [string])) -or ($imageSha -ine $ExpectedImageSha256)) {
        $baseProblems.Add('imageSha256 mismatch')
    }

    $warmupRuns = Get-ResNetValidationReportProperty -InputObject $report -Name 'warmupRuns'
    if ((-not (Test-ResNetValidationReportInteger -Value $warmupRuns)) -or
        ([long]$warmupRuns -ne [long]$ExpectedWarmupRuns)) {
        $baseProblems.Add("warmupRuns=$warmupRuns")
    }

    $measuredRuns = Get-ResNetValidationReportProperty -InputObject $report -Name 'measuredRuns'
    if (Test-ResNetValidationReportInteger -Value $measuredRuns) {
        $result.MeasuredRuns = [long]$measuredRuns
    }
    if ((-not (Test-ResNetValidationReportInteger -Value $measuredRuns)) -or
        ([long]$measuredRuns -ne [long]$RunCount)) {
        $baseProblems.Add("measuredRuns=$measuredRuns")
    }

    $latency = Get-ResNetValidationReportProperty -InputObject $report -Name 'latencyMs'
    if ($null -eq $latency) {
        $latencyProblems.Add('latencyMs missing')
    }
    else {
        foreach ($summaryName in @('min', 'median', 'mean', 'max')) {
            if (-not (Test-ResNetValidationReportFiniteNumber -Value (Get-ResNetValidationReportProperty -InputObject $latency -Name $summaryName))) {
                $latencyProblems.Add("latencyMs.$summaryName missing or not finite")
            }
        }
        $samplesProperty = $latency.PSObject.Properties['samples']
        if ($null -eq $samplesProperty) {
            $latencyProblems.Add('latencyMs.samples missing')
        }
        else {
            $samplesValue = $samplesProperty.Value
            if (-not ($samplesValue -is [System.Array])) {
                $latencyProblems.Add('latencyMs.samples is not an array')
            }
            else {
                $samples = @($samplesValue)
                $finiteSamples = 0
                foreach ($sample in $samples) {
                    if (Test-ResNetValidationReportFiniteNumber -Value $sample) { $finiteSamples++ }
                }
                if ($samples.Count -ne $RunCount -or $finiteSamples -ne $RunCount) {
                    $latencyProblems.Add("latencyMs.samples finite=$finiteSamples count=$($samples.Count) expected=$RunCount")
                }
            }
        }
    }

    $placement = Get-ResNetValidationReportProperty -InputObject $report -Name 'placement'
    $placementPassed = Get-ResNetValidationReportProperty -InputObject $placement -Name 'passed'
    if ((-not ($placementPassed -is [bool])) -or ($placementPassed -ne $true)) {
        $baseProblems.Add('placement.passed is not boolean true')
    }
    else {
        $result.PlacementPassed = $true
    }
    $targetProvider = Get-ResNetValidationReportProperty -InputObject $placement -Name 'targetProvider'
    if ((-not ($targetProvider -is [string])) -or ($targetProvider -ine $ExpectedExecutionProvider)) {
        $baseProblems.Add("placement.targetProvider=$targetProvider")
    }
    $totalExecutions = Get-ResNetValidationReportProperty -InputObject $placement -Name 'totalNodeExecutions'
    $targetExecutions = Get-ResNetValidationReportProperty -InputObject $placement -Name 'targetNodeExecutions'
    if ((-not (Test-ResNetValidationReportInteger -Value $totalExecutions)) -or
        (-not (Test-ResNetValidationReportInteger -Value $targetExecutions)) -or
        ([long]$totalExecutions -le 0) -or ([long]$targetExecutions -ne [long]$totalExecutions)) {
        $baseProblems.Add("placement node executions=$targetExecutions/$totalExecutions")
    }

    $result.BaseProblems = @($baseProblems.ToArray())
    $latencyProblemList = @($latencyProblems.ToArray())
    $result.BaseChecksPassed = ($result.BaseProblems.Count -eq 0)
    $result.LatencyReportValid = ($latencyProblemList.Count -eq 0)
    $result.Passed = ($result.BaseChecksPassed -and $result.LatencyReportValid)

    $allProblems = @($result.BaseProblems) + @($latencyProblemList)
    if ($allProblems.Count -gt 0) {
        $result.Error = 'Validation report check failed: ' + ($allProblems -join ', ') + '.'
    }
    return $result
}
