#requires -Version 5.1
<#
.SYNOPSIS
Repeatable non-elevated checks for Invoke-ResNetValidationMatrix.ps1.

.DESCRIPTION
Compiles a temporary C# stub sample with csc.exe from .NET Framework 4.x and
runs Invoke-ResNetValidationMatrix.ps1 against temporary model and image files
outside the repository. It covers:
1. A valid report: a row that exits 0 with a complete strict report is Passed,
   verified, and recorded with replayable row files and matrix summaries.
2. Stub-backed negative report checks: missing, multiple, empty and malformed
   reports; wrong schema, provider, device, hashes, warmup or measured runs;
   array-wrapped root/scalar/object fields; non-boolean placement.passed; wrong
   placement target or node executions; and invalid latency data.
3. Direct finite-number helper checks for numeric NaN and positive/negative infinity.
4. Stub-backed exit 3 classification: exit 3 with the not-offered diagnostic is
   Unavailable; exit 3 with another message and exit 4 are Failed.
5. Row launch errors: a non-executable sample file makes both rows Failed with
   exit code -1 and the error recorded while row files and summaries are written.
6. Relative-path resolution, literal-safe command recording, and preflight errors
   for invalid -Runs, hash mismatches, locked input files, invalid matrix entries,
   and a non-empty output folder.

Prerequisites: Windows PowerShell 5.1 and %WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe
(or the 32-bit Framework path). No administrator rights, built sample, real model
or network access are needed. Temporary files are removed in finally.
#>
[CmdletBinding()]
param(
    [string]$MatrixScriptPath = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Assert-Condition {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) {
        throw "Validation matrix check failed: $Message"
    }
}

function Invoke-CapturedCommand {
    param([string]$FilePath, [string[]]$Arguments)

    $previousErrorAction = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $rawOutput = & $FilePath @Arguments 2>&1
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorAction
    }
    return [pscustomobject]@{
        ExitCode = $exitCode
        Output = @($rawOutput | ForEach-Object { [string]$_ })
    }
}

function ConvertTo-PowerShellLiteral {
    param([string]$Value)
    return "'" + $Value.Replace("'", "''") + "'"
}

function Resolve-MatrixScriptPath {
    param([string]$Path)
    if ([string]::IsNullOrWhiteSpace($Path)) {
        return Join-Path $PSScriptRoot 'Invoke-ResNetValidationMatrix.ps1'
    }
    return (Resolve-Path -LiteralPath $Path -ErrorAction Stop).ProviderPath
}

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('ResNetValidationMatrixTests-' + [Guid]::NewGuid().ToString('N'))

try {
    $matrixFull = Resolve-MatrixScriptPath -Path $MatrixScriptPath
    Assert-Condition (Test-Path -LiteralPath $matrixFull -PathType Leaf) "Matrix script not found: $matrixFull"
    $defaultMatrixFull = Join-Path $PSScriptRoot 'Invoke-ResNetValidationMatrix.ps1'
    Push-Location -LiteralPath $PSScriptRoot
    try {
        $relativeMatrixPath = Resolve-MatrixScriptPath -Path '.\Invoke-ResNetValidationMatrix.ps1'
        Assert-Condition ($relativeMatrixPath -eq $defaultMatrixFull) 'Default relative MatrixScriptPath did not resolve from the test script directory.'
    }
    finally {
        Pop-Location
    }
    $sharedChecksPath = Join-Path (Split-Path -Parent $matrixFull) 'ResNetValidationReportChecks.ps1'
    Assert-Condition (Test-Path -LiteralPath $sharedChecksPath -PathType Leaf) "Shared report checks not found: $sharedChecksPath"
    $matrixOverrideDirectory = Join-Path $tempRoot 'matrix-override'
    New-Item -ItemType Directory -Path $matrixOverrideDirectory -Force | Out-Null
    $matrixOverridePath = Join-Path $matrixOverrideDirectory 'alternate-matrix.ps1'
    Copy-Item -LiteralPath $matrixFull -Destination $matrixOverridePath
    Copy-Item -LiteralPath $sharedChecksPath -Destination (Join-Path $matrixOverrideDirectory 'ResNetValidationReportChecks.ps1')
    $resolvedMatrixOverride = Resolve-MatrixScriptPath -Path $matrixOverridePath
    Assert-Condition ($resolvedMatrixOverride -eq $matrixOverridePath) 'Absolute MatrixScriptPath override resolved incorrectly.'
    Push-Location -LiteralPath $matrixOverrideDirectory
    try {
        $relativeMatrixOverride = Resolve-MatrixScriptPath -Path '.\alternate-matrix.ps1'
        Assert-Condition ($relativeMatrixOverride -eq $matrixOverridePath) `
            'Non-default relative MatrixScriptPath override did not resolve from the caller PowerShell location.'
    }
    finally {
        Pop-Location
    }
    Write-Host 'PASS matrix script path overrides: absolute and non-default relative paths resolve correctly.'
    . $sharedChecksPath
    Assert-Condition (Test-ResNetValidationReportFiniteNumber -Value 1.0) 'Finite-number checker rejected a finite value.'
    foreach ($nonFiniteValue in @([double]::NaN, [double]::PositiveInfinity, [double]::NegativeInfinity)) {
        Assert-Condition (-not (Test-ResNetValidationReportFiniteNumber -Value $nonFiniteValue)) `
            "Finite-number checker accepted $nonFiniteValue."
    }
    Write-Host 'PASS shared finite-number checker rejected NaN and both infinities.'

    $windowsPowerShell = Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
    Assert-Condition (Test-Path -LiteralPath $windowsPowerShell -PathType Leaf) "Windows PowerShell 5.1 not found: $windowsPowerShell"

    $cscCandidates = @(
        (Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'),
        (Join-Path $env:WINDIR 'Microsoft.NET\Framework\v4.0.30319\csc.exe')
    )
    $cscPath = $cscCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    Assert-Condition ($null -ne $cscPath) 'csc.exe from .NET Framework 4.x was not found.'

    New-Item -ItemType Directory -Path $tempRoot -Force | Out-Null
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)

    $modelPath = Join-Path $tempRoot "model '`$tag; &.onnx"
    $imagePath = Join-Path $tempRoot "white '`$tag; &.png"
    [System.IO.File]::WriteAllText($modelPath, 'ResNet matrix test model', $utf8NoBom)
    [System.IO.File]::WriteAllText($imagePath, 'ResNet matrix test image', $utf8NoBom)
    $modelHash = (Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash
    $imageHash = (Get-FileHash -LiteralPath $imagePath -Algorithm SHA256).Hash

    $stubSourcePath = Join-Path $tempRoot 'ResNetValidationMatrixStub.cs'
    $stubExePath = Join-Path $tempRoot 'resnet-matrix-test-stub.exe'
    $stubSource = @'
using System;
using System.IO;
using System.Security.Cryptography;
using System.Text;

internal static class ResNetValidationMatrixStub
{
    private static int Main(string[] args)
    {
        if (args.Length < 2)
        {
            Console.Error.WriteLine("Usage: <model> <image> <provider> <deviceType> <deviceIndex> --profile <dir> --runs <count>");
            return 2;
        }
        string modelPath = args[0];
        string imagePath = args[1];
        string provider = args.Length > 2 ? args[2] : "CPUExecutionProvider";
        string deviceType = args.Length > 3 ? args[3] : "CPU";
        int deviceIndex = 0;
        if (args.Length > 4) int.TryParse(args[4], out deviceIndex);
        string profileDir = null;
        int runs = 5;
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--profile" && i + 1 < args.Length) profileDir = args[++i];
            else if (args[i] == "--runs" && i + 1 < args.Length) int.TryParse(args[++i], out runs);
        }

        Console.WriteLine("Process ID: 4242");
        Console.WriteLine(provider + ": Ready");
        Console.WriteLine("Matching device 0: " + provider + ", Test, " + deviceType);
        Console.WriteLine("Input data: System.Single [-1,3,224,224]");
        Console.WriteLine("Output resnetv24_dense0_fwd: System.Single [-1,1000]");
        Console.WriteLine("Latency (session.Run, 2 warmup runs excluded): runs=" + runs + ", min=1.00 ms, median=1.00 ms, mean=1.00 ms, max=1.00 ms");
        Console.WriteLine("Placement check: PASS - 10 profiled Node event(s) ran on " + provider + ".");
        Console.WriteLine("Run returned successfully. ORT event-trace node placement was verified; classification accuracy was not evaluated.");

        if (provider == "CaseExit3Unavailable")
        {
            Console.WriteLine(provider + " is not offered on this device/package combination.");
            return 3;
        }
        if (provider == "CaseExit3Other")
        {
            Console.WriteLine("Sample failed for another reason.");
            return 3;
        }
        if (provider == "CaseExit4")
        {
            Console.WriteLine("Placement check: FAIL - 1 Node event outside " + provider + ".");
            return 4;
        }
        if (provider == "CaseMissingReport")
        {
            return 0;
        }
        if (string.IsNullOrEmpty(profileDir))
        {
            return 0;
        }
        Directory.CreateDirectory(profileDir);

        string mode = provider.StartsWith("Case", StringComparison.Ordinal) ? provider : "valid";
        if (mode == "CaseInvalidJson")
        {
            WriteReportFile(profileDir, provider + "-validation.json", "{ this is not valid json");
            return 0;
        }
        if (mode == "CaseEmptyReport")
        {
            WriteReportFile(profileDir, provider + "-validation.json", "");
            return 0;
        }

        string reportJson = BuildReport(provider, deviceType, deviceIndex, modelPath, imagePath, runs, mode);
        if (mode == "CaseMultipleReports")
        {
            WriteReportFile(profileDir, provider + "-validation.json", reportJson);
            WriteReportFile(profileDir, "ZExtra-validation.json", reportJson);
            return 0;
        }
        WriteReportFile(profileDir, provider + "-validation.json", reportJson);
        return 0;
    }

    private static void WriteReportFile(string directory, string name, string text)
    {
        File.WriteAllText(Path.Combine(directory, name), text, new UTF8Encoding(false));
    }

    private static string BuildReport(string provider, string deviceType, int deviceIndex, string modelPath, string imagePath, int runs, string mode)
    {
        string schemaToken = "1";
        string requested = provider;
        string selected = provider;
        string reportDeviceType = deviceType;
        int reportDeviceIndex = deviceIndex;
        string reportModelSha = Sha256Hex(modelPath);
        string reportImageSha = Sha256Hex(imagePath);
        int warmup = 2;
        int measured = runs;
        string placementPassed = "true";
        string placementTarget = provider;
        int targetExec = 10;
        int totalExec = 10;
        bool includeLatency = true;
        string minToken = "1.0";
        string medianToken = "1.0";
        string meanToken = "1.0";
        string maxToken = "1.0";
        bool includeSamples = true;
        bool samplesScalar = false;
        int sampleCount = runs;
        bool sampleNonFinite = false;

        switch (mode)
        {
            case "CaseWrongSchema": schemaToken = "2"; break;
            case "CaseWrongRequestedProvider": requested = "OtherProvider"; break;
            case "CaseWrongSelectedProvider": selected = "OtherProvider"; break;
            case "CaseWrongDeviceType": reportDeviceType = (deviceType == "CPU") ? "GPU" : "CPU"; break;
            case "CaseWrongDeviceIndex": reportDeviceIndex = deviceIndex + 1; break;
            case "CaseWrongModelHash": reportModelSha = new string('0', 64); break;
            case "CaseWrongImageHash": reportImageSha = new string('1', 64); break;
            case "CaseWrongWarmupRuns": warmup = 1; break;
            case "CaseWrongMeasuredRuns": measured = runs + 1; break;
            case "CasePlacementPassedString": placementPassed = "\"true\""; break;
            case "CasePlacementWrongTarget": placementTarget = "OtherProvider"; break;
            case "CasePlacementWrongCounts": targetExec = 9; totalExec = 10; break;
            case "CaseLatencyMissing": includeLatency = false; break;
            case "CaseLatencySummaryNonFinite": maxToken = "\"NaN\""; break;
            case "CaseLatencySamplesMissing": includeSamples = false; break;
            case "CaseLatencySamplesScalar": samplesScalar = true; break;
            case "CaseLatencySamplesWrongCount": sampleCount = Math.Max(0, runs - 1); break;
            case "CaseLatencySamplesNonFinite": sampleNonFinite = true; break;
        }

        string[] sampleTokens = new string[sampleCount];
        for (int i = 0; i < sampleCount; i++)
        {
            if (sampleNonFinite && i == 1) sampleTokens[i] = "null";
            else sampleTokens[i] = "1.0";
        }
        string latency = "{\"min\":" + minToken + ",\"median\":" + medianToken +
            ",\"mean\":" + meanToken + ",\"max\":" + maxToken;
        if (includeSamples)
        {
            if (samplesScalar) latency += ",\"samples\":1.0";
            else latency += ",\"samples\":[" + string.Join(",", sampleTokens) + "]";
        }
        latency += "}";

        StringBuilder json = new StringBuilder();
        json.Append("{\n");
        json.Append("  \"schemaVersion\": " + schemaToken + ",\n");
        json.Append("  \"requestedExecutionProvider\": \"" + requested + "\",\n");
        json.Append("  \"selectedExecutionProvider\": \"" + selected + "\",\n");
        json.Append("  \"deviceType\": \"" + reportDeviceType + "\",\n");
        json.Append("  \"deviceIndex\": " + reportDeviceIndex + ",\n");
        json.Append("  \"modelSha256\": \"" + reportModelSha + "\",\n");
        json.Append("  \"imageSha256\": \"" + reportImageSha + "\",\n");
        json.Append("  \"warmupRuns\": " + warmup + ",\n");
        json.Append("  \"measuredRuns\": " + measured + ",\n");
        if (includeLatency)
        {
            json.Append("  \"latencyMs\": " + latency + ",\n");
        }
        json.Append("  \"placement\": {\n");
        json.Append("    \"passed\": " + placementPassed + ",\n");
        json.Append("    \"targetProvider\": \"" + placementTarget + "\",\n");
        json.Append("    \"targetNodeExecutions\": " + targetExec + ",\n");
        json.Append("    \"totalNodeExecutions\": " + totalExec + "\n");
        json.Append("  }\n");
        json.Append("}\n");
        string reportJson = json.ToString();
        switch (mode)
        {
            case "CaseRootArray":
                return "[" + reportJson + "]";
            case "CaseArraySchema":
                reportJson = reportJson.Replace("\"schemaVersion\": 1", "\"schemaVersion\": [1]");
                break;
            case "CaseArrayModelHash":
                reportJson = reportJson.Replace("\"modelSha256\": \"" + Sha256Hex(modelPath) + "\"",
                    "\"modelSha256\": [\"" + Sha256Hex(modelPath) + "\"]");
                break;
            case "CaseArrayImageHash":
                reportJson = reportJson.Replace("\"imageSha256\": \"" + Sha256Hex(imagePath) + "\"",
                    "\"imageSha256\": [\"" + Sha256Hex(imagePath) + "\"]");
                break;
            case "CaseArrayDeviceIndex":
                reportJson = reportJson.Replace("\"deviceIndex\": " + deviceIndex, "\"deviceIndex\": [" + deviceIndex + "]");
                break;
            case "CaseArrayWarmupRuns":
                reportJson = reportJson.Replace("\"warmupRuns\": 2", "\"warmupRuns\": [2]");
                break;
            case "CaseArrayMeasuredRuns":
                reportJson = reportJson.Replace("\"measuredRuns\": " + runs, "\"measuredRuns\": [" + runs + "]");
                break;
            case "CaseArrayPlacement":
                reportJson = reportJson.Replace("  \"placement\": {\n", "  \"placement\": [{\n")
                    .Replace("  }\n}\n", "  }]\n}\n");
                break;
            case "CaseArrayPlacementPassed":
                reportJson = reportJson.Replace("\"passed\": true", "\"passed\": [true]");
                break;
            case "CaseArrayPlacementTarget":
                reportJson = reportJson.Replace("\"targetProvider\": \"" + provider + "\"",
                    "\"targetProvider\": [\"" + provider + "\"]");
                break;
            case "CaseArrayPlacementTargetCount":
                reportJson = reportJson.Replace("\"targetNodeExecutions\": 10", "\"targetNodeExecutions\": [10]");
                break;
            case "CaseArrayPlacementTotalCount":
                reportJson = reportJson.Replace("\"totalNodeExecutions\": 10", "\"totalNodeExecutions\": [10]");
                break;
            case "CaseArrayLatency":
                reportJson = reportJson.Replace("\"latencyMs\": " + latency + ",",
                    "\"latencyMs\": [" + latency + "],");
                break;
            case "CaseArrayLatencyMin":
                reportJson = reportJson.Replace("\"latencyMs\": " + latency + ",",
                    "\"latencyMs\": " + latency.Replace("\"min\":1.0", "\"min\":[1.0]") + ",");
                break;
        }
        return reportJson;
    }

    private static string Sha256Hex(string path)
    {
        using (FileStream stream = File.OpenRead(path))
        using (SHA256 sha = SHA256.Create())
        {
            byte[] hash = sha.ComputeHash(stream);
            StringBuilder builder = new StringBuilder(hash.Length * 2);
            for (int i = 0; i < hash.Length; i++) builder.Append(hash[i].ToString("X2"));
            return builder.ToString();
        }
    }
}
'@
    Set-Content -LiteralPath $stubSourcePath -Value $stubSource -Encoding UTF8
    $compile = Invoke-CapturedCommand -FilePath $cscPath -Arguments @(
        '/nologo', '/target:exe', "/out:$stubExePath", $stubSourcePath)
    if ($compile.ExitCode -ne 0) {
        $compile.Output | ForEach-Object { Write-Host $_ }
        throw 'Could not compile the temporary matrix test stub.'
    }

    function Invoke-MatrixScript {
        param([string[]]$ExtraArguments)
        $arguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $matrixFull) + @($ExtraArguments)
        return Invoke-CapturedCommand -FilePath $windowsPowerShell -Arguments $arguments
    }

    $testRuns = '3'
    $baseArguments = @(
        '-ModelPath', $modelPath,
        '-ImagePath', $imagePath,
        '-ExpectedModelSha256', $modelHash,
        '-ExpectedImageSha256', $imageHash,
        '-SamplePath', $stubExePath,
        '-Runs', $testRuns
    )

    # 1. Valid report: exit 0 with a complete strict report is Passed and verified.
    $validOutput = Join-Path $tempRoot 'valid-run'
    $validRun = Invoke-MatrixScript -ExtraArguments ($baseArguments + @(
        '-OutputDirectory', $validOutput,
        '-EpMatrix', 'CPUExecutionProvider:CPU:1'))
    if ($validRun.ExitCode -ne 0) {
        $validRun.Output | ForEach-Object { Write-Host $_ }
        throw "Validation matrix check failed: valid report run exited $($validRun.ExitCode), expected 0."
    }
    $validSummaryPath = Join-Path $validOutput 'matrix-summary.json'
    Assert-Condition (Test-Path -LiteralPath $validSummaryPath -PathType Leaf) 'Valid run did not write matrix-summary.json.'
    Assert-Condition (Test-Path -LiteralPath (Join-Path $validOutput 'matrix-summary.txt') -PathType Leaf) 'Valid run did not write matrix-summary.txt.'
    $validSummary = Get-Content -LiteralPath $validSummaryPath -Raw -Encoding UTF8 | ConvertFrom-Json
    Assert-Condition ([bool]$validSummary.hashesVerified) 'Valid run did not record hashesVerified=true.'
    Assert-Condition ([int]$validSummary.rowCount -eq 1) 'Valid run rowCount was not 1.'
    Assert-Condition ([int]$validSummary.passedCount -eq 1) 'Valid run passedCount was not 1.'
    Assert-Condition ([int]$validSummary.unavailableCount -eq 0) 'Valid run unavailableCount was not 0.'
    Assert-Condition ([int]$validSummary.failedCount -eq 0) 'Valid run failedCount was not 0.'
    Assert-Condition ([int]$validSummary.overallExitCode -eq 0) 'Valid run overallExitCode was not 0.'
    Assert-Condition ($validSummary.rows -is [System.Array]) 'Valid run rows was not a JSON array.'
    Assert-Condition ($null -ne $validSummary.runtime.PSObject.Properties['winMlEpPackagesBeforeRun']) `
        'Valid run runtime metadata did not include the pre-run EP package inventory.'
    Assert-Condition ($null -ne $validSummary.runtime.PSObject.Properties['winMlEpPackagesAfterRun']) `
        'Valid run runtime metadata did not include the post-run EP package inventory.'
    $validRows = @($validSummary.rows)
    Assert-Condition ($validRows.Count -eq 1) 'Valid run rows did not contain one row.'
    $validRow = $validRows[0]
    Assert-Condition ([string]$validRow.status -eq 'Passed') "Valid row status was '$($validRow.status)'."
    Assert-Condition ([int]$validRow.exitCode -eq 0) 'Valid row exitCode was not 0.'
    Assert-Condition ([bool]$validRow.validationReportVerified) 'Valid row validationReportVerified was not true.'
    Assert-Condition ([string]::IsNullOrEmpty([string]$validRow.validationReportError)) 'Valid row validationReportError was not empty.'
    Assert-Condition ([string]::IsNullOrEmpty([string]$validRow.error)) 'Valid row error was not empty.'
    $validRowDirectory = Join-Path $validOutput ([string]$validRow.folder)
    foreach ($fileName in @('run.log', 'exit-code.txt', 'command.txt')) {
        Assert-Condition (Test-Path -LiteralPath (Join-Path $validRowDirectory $fileName) -PathType Leaf) "Valid row is missing $fileName."
    }
    Assert-Condition ((Get-Content -LiteralPath (Join-Path $validRowDirectory 'exit-code.txt') -Raw -Encoding UTF8).Trim() -eq '0') 'Valid row exit-code.txt did not contain 0.'
    $storedValidCommand = Get-Content -LiteralPath (Join-Path $validRowDirectory 'command.txt') -Raw -Encoding UTF8
    Assert-Condition ($storedValidCommand -match '--profile') 'Valid row command.txt did not contain --profile.'
    Assert-Condition ($storedValidCommand.Contains((ConvertTo-PowerShellLiteral -Value (Resolve-Path -LiteralPath $modelPath).ProviderPath))) `
        'Valid row command.txt did not preserve the model path as a PowerShell single-quoted literal.'
    Assert-Condition ($storedValidCommand.Contains((ConvertTo-PowerShellLiteral -Value (Resolve-Path -LiteralPath $imagePath).ProviderPath))) `
        'Valid row command.txt did not preserve the image path as a PowerShell single-quoted literal.'
    Assert-Condition ((Get-Content -LiteralPath (Join-Path $validRowDirectory 'run.log') -Raw -Encoding UTF8) -match 'Run returned successfully') 'Valid row run.log did not contain the sample output.'
    $validReportPath = Join-Path $validOutput ([string]$validRow.validationReportPath)
    Assert-Condition (Test-Path -LiteralPath $validReportPath -PathType Leaf) 'Valid row validationReportPath did not exist.'
    Write-Host 'PASS matrix valid report: exit 0; one Passed row (CPU device index 1); report verified; literal command, row files and summaries written.'

    # Relative inputs and output resolve from PowerShell's location, not the process directory.
    $relativeOutputName = '.\relative-path-output'
    $relativeRunnerPath = Join-Path $tempRoot 'invoke-relative-matrix.ps1'
    $relativeCommand = '& ' + (ConvertTo-PowerShellLiteral -Value $matrixFull) +
        ' -ModelPath ' + (ConvertTo-PowerShellLiteral -Value ('.\' + (Split-Path -Leaf $modelPath))) +
        ' -ImagePath ' + (ConvertTo-PowerShellLiteral -Value ('.\' + (Split-Path -Leaf $imagePath))) +
        ' -ExpectedModelSha256 ' + (ConvertTo-PowerShellLiteral -Value $modelHash) +
        ' -ExpectedImageSha256 ' + (ConvertTo-PowerShellLiteral -Value $imageHash) +
        ' -SamplePath ' + (ConvertTo-PowerShellLiteral -Value '.\resnet-matrix-test-stub.exe') +
        ' -Runs ' + (ConvertTo-PowerShellLiteral -Value $testRuns) +
        ' -OutputDirectory ' + (ConvertTo-PowerShellLiteral -Value $relativeOutputName) +
        ' -EpMatrix ' + (ConvertTo-PowerShellLiteral -Value 'CPUExecutionProvider:CPU:0')
    [System.IO.File]::WriteAllText($relativeRunnerPath,
        ('Set-Location -LiteralPath ' + (ConvertTo-PowerShellLiteral -Value $tempRoot) + "`r`n" + $relativeCommand + "`r`n"),
        $utf8NoBom)
    $relativePathRun = Invoke-CapturedCommand -FilePath $windowsPowerShell -Arguments @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $relativeRunnerPath)
    if ($relativePathRun.ExitCode -ne 0) {
        $relativePathRun.Output | ForEach-Object { Write-Host $_ }
        throw "Validation matrix check failed: relative-path run exited $($relativePathRun.ExitCode), expected 0."
    }
    $relativeOutput = Join-Path $tempRoot 'relative-path-output'
    $relativeSummaryPath = Join-Path $relativeOutput 'matrix-summary.json'
    Assert-Condition (Test-Path -LiteralPath $relativeSummaryPath -PathType Leaf) `
        'Relative-path run did not write matrix-summary.json under the caller location.'
    $relativeSummary = Get-Content -LiteralPath $relativeSummaryPath -Raw -Encoding UTF8 | ConvertFrom-Json
    Assert-Condition ([string]$relativeSummary.rows[0].status -eq 'Passed') 'Relative-path run did not pass.'
    Write-Host 'PASS matrix relative paths: model, image, sample and output resolved from the caller PowerShell location.'

    # 2 and 3. Negative report checks and exit-3/exit-4 classification in one matrix run.
    $negativeCases = @(
        [pscustomobject]@{ Provider = 'CaseValid'; DeviceType = 'GPU'; DeviceIndex = 0; ExpectedStatus = 'Passed'; ExpectedExitCode = 0; ExpectedVerified = $true; ExpectedReportError = '' },
        [pscustomobject]@{ Provider = 'CaseMissingReport'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Sample exited 0 but wrote no validation report.' },
        [pscustomobject]@{ Provider = 'CaseMultipleReports'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Sample exited 0 and wrote multiple validation reports: CaseMultipleReports-validation.json, ZExtra-validation.json.' },
        [pscustomobject]@{ Provider = 'CaseInvalidJson'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Could not parse validation report:' },
        [pscustomobject]@{ Provider = 'CaseEmptyReport'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report is empty.' },
        [pscustomobject]@{ Provider = 'CaseWrongSchema'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: schemaVersion=2.' },
        [pscustomobject]@{ Provider = 'CaseWrongRequestedProvider'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: requestedExecutionProvider=OtherProvider.' },
        [pscustomobject]@{ Provider = 'CaseWrongSelectedProvider'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: selectedExecutionProvider=OtherProvider.' },
        [pscustomobject]@{ Provider = 'CaseWrongDeviceType'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: deviceType=GPU.' },
        [pscustomobject]@{ Provider = 'CaseWrongDeviceIndex'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: deviceIndex=1.' },
        [pscustomobject]@{ Provider = 'CaseWrongModelHash'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: modelSha256 mismatch.' },
        [pscustomobject]@{ Provider = 'CaseWrongImageHash'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: imageSha256 mismatch.' },
        [pscustomobject]@{ Provider = 'CaseWrongWarmupRuns'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: warmupRuns=1.' },
        [pscustomobject]@{ Provider = 'CaseWrongMeasuredRuns'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: measuredRuns=4.' },
        [pscustomobject]@{ Provider = 'CasePlacementPassedString'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: placement.passed is not boolean true.' },
        [pscustomobject]@{ Provider = 'CasePlacementWrongTarget'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: placement.targetProvider=OtherProvider.' },
        [pscustomobject]@{ Provider = 'CasePlacementWrongCounts'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: placement node executions=9/10.' },
        [pscustomobject]@{ Provider = 'CaseLatencyMissing'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: latencyMs missing.' },
        [pscustomobject]@{ Provider = 'CaseLatencySummaryNonFinite'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: latencyMs.max missing or not finite.' },
        [pscustomobject]@{ Provider = 'CaseLatencySamplesMissing'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: latencyMs.samples missing.' },
        [pscustomobject]@{ Provider = 'CaseLatencySamplesScalar'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: latencyMs.samples is not an array.' },
        [pscustomobject]@{ Provider = 'CaseLatencySamplesWrongCount'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: latencyMs.samples finite=2 count=2 expected=3.' },
        [pscustomobject]@{ Provider = 'CaseLatencySamplesNonFinite'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportError = 'Validation report check failed: latencyMs.samples finite=2 count=3 expected=3.' },
        [pscustomobject]@{ Provider = 'CaseRootArray'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportErrorPrefix = 'Validation report root must be a JSON object.' },
        [pscustomobject]@{ Provider = 'CaseArraySchema'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportErrorPrefix = 'Validation report check failed:' },
        [pscustomobject]@{ Provider = 'CaseArrayModelHash'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportErrorPrefix = 'Validation report check failed:' },
        [pscustomobject]@{ Provider = 'CaseArrayImageHash'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportErrorPrefix = 'Validation report check failed:' },
        [pscustomobject]@{ Provider = 'CaseArrayDeviceIndex'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportErrorPrefix = 'Validation report check failed:' },
        [pscustomobject]@{ Provider = 'CaseArrayWarmupRuns'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportErrorPrefix = 'Validation report check failed:' },
        [pscustomobject]@{ Provider = 'CaseArrayMeasuredRuns'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportErrorPrefix = 'Validation report check failed:' },
        [pscustomobject]@{ Provider = 'CaseArrayPlacement'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportErrorPrefix = 'Validation report check failed:' },
        [pscustomobject]@{ Provider = 'CaseArrayPlacementPassed'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportErrorPrefix = 'Validation report check failed:' },
        [pscustomobject]@{ Provider = 'CaseArrayPlacementTarget'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportErrorPrefix = 'Validation report check failed:' },
        [pscustomobject]@{ Provider = 'CaseArrayPlacementTargetCount'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportErrorPrefix = 'Validation report check failed:' },
        [pscustomobject]@{ Provider = 'CaseArrayPlacementTotalCount'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportErrorPrefix = 'Validation report check failed:' },
        [pscustomobject]@{ Provider = 'CaseArrayLatency'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportErrorPrefix = 'Validation report check failed:' },
        [pscustomobject]@{ Provider = 'CaseArrayLatencyMin'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 0; ExpectedVerified = $false; ExpectedReportErrorPrefix = 'Validation report check failed:' },
        [pscustomobject]@{ Provider = 'CaseExit3Unavailable'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Unavailable'; ExpectedExitCode = 3; ExpectedVerified = $false; ExpectedReportError = '' },
        [pscustomobject]@{ Provider = 'CaseExit3Other'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 3; ExpectedVerified = $false; ExpectedReportError = '' },
        [pscustomobject]@{ Provider = 'CaseExit4'; DeviceType = 'CPU'; DeviceIndex = 0; ExpectedStatus = 'Failed'; ExpectedExitCode = 4; ExpectedVerified = $false; ExpectedReportError = '' }
    )
    $negativeMatrix = (($negativeCases | ForEach-Object {
        '{0}:{1}:{2}' -f $_.Provider, $_.DeviceType, $_.DeviceIndex
    }) -join ',')
    $negativeOutput = Join-Path $tempRoot 'negative-run'
    $negativeRun = Invoke-MatrixScript -ExtraArguments ($baseArguments + @(
        '-OutputDirectory', $negativeOutput,
        '-EpMatrix', $negativeMatrix))
    if ($negativeRun.ExitCode -ne 1) {
        $negativeRun.Output | ForEach-Object { Write-Host $_ }
        throw "Validation matrix check failed: negative report run exited $($negativeRun.ExitCode), expected 1."
    }
    $negativeSummaryPath = Join-Path $negativeOutput 'matrix-summary.json'
    Assert-Condition (Test-Path -LiteralPath $negativeSummaryPath -PathType Leaf) 'Negative run did not write matrix-summary.json.'
    Assert-Condition (Test-Path -LiteralPath (Join-Path $negativeOutput 'matrix-summary.txt') -PathType Leaf) 'Negative run did not write matrix-summary.txt.'
    $negativeSummary = Get-Content -LiteralPath $negativeSummaryPath -Raw -Encoding UTF8 | ConvertFrom-Json
    Assert-Condition ([int]$negativeSummary.overallExitCode -eq 1) 'Negative run overallExitCode was not 1.'
    Assert-Condition ([int]$negativeSummary.rowCount -eq $negativeCases.Count) 'Negative run rowCount did not match the matrix entry count.'
    Assert-Condition ([int]$negativeSummary.passedCount -eq 1) 'Negative run passedCount was not 1.'
    Assert-Condition ([int]$negativeSummary.unavailableCount -eq 1) 'Negative run unavailableCount was not 1.'
    Assert-Condition ([int]$negativeSummary.failedCount -eq ($negativeCases.Count - 2)) 'Negative run failedCount did not match.'
    $negativeRows = @($negativeSummary.rows)
    Assert-Condition ($negativeRows.Count -eq $negativeCases.Count) 'Negative run rows did not match the matrix entry count.'
    for ($i = 0; $i -lt $negativeCases.Count; $i++) {
        $expected = $negativeCases[$i]
        $actual = $negativeRows[$i]
        Assert-Condition ([string]$actual.executionProvider -eq $expected.Provider) "Negative row $i provider was not $($expected.Provider)."
        Assert-Condition ([string]$actual.deviceType -eq $expected.DeviceType) "Negative row $($expected.Provider) deviceType was not $($expected.DeviceType)."
        Assert-Condition ([int]$actual.deviceIndex -eq $expected.DeviceIndex) "Negative row $($expected.Provider) deviceIndex was not $($expected.DeviceIndex)."
        Assert-Condition ([string]$actual.status -ceq $expected.ExpectedStatus) "Negative row $($expected.Provider) status was '$($actual.status)', expected '$($expected.ExpectedStatus)'."
        Assert-Condition ([int]$actual.exitCode -eq $expected.ExpectedExitCode) "Negative row $($expected.Provider) exitCode was $($actual.exitCode), expected $($expected.ExpectedExitCode)."
        Assert-Condition ([bool]$actual.validationReportVerified -eq $expected.ExpectedVerified) "Negative row $($expected.Provider) validationReportVerified was $($actual.validationReportVerified)."
        if ($expected.ExpectedStatus -eq 'Failed' -and $expected.ExpectedExitCode -ne 0) {
            Assert-Condition ([string]$actual.error -ceq "Sample exited with code $($expected.ExpectedExitCode).") `
                "Negative row $($expected.Provider) error was '$($actual.error)'."
        }
        else {
            Assert-Condition ([string]::IsNullOrEmpty([string]$actual.error)) "Negative row $($expected.Provider) error was not empty."
        }
        $actualReportError = [string]$actual.validationReportError
        $expectedReportError = ''
        if ($null -ne $expected.PSObject.Properties['ExpectedReportError']) {
            $expectedReportError = [string]$expected.ExpectedReportError
        }
        if ($null -ne $expected.PSObject.Properties['ExpectedReportErrorPrefix']) {
            Assert-Condition ($actualReportError.StartsWith([string]$expected.ExpectedReportErrorPrefix)) `
                "Negative row $($expected.Provider) validationReportError was '$actualReportError', expected prefix '$($expected.ExpectedReportErrorPrefix)'."
        }
        elseif ([string]::IsNullOrEmpty($expectedReportError)) {
            Assert-Condition ([string]::IsNullOrEmpty($actualReportError)) "Negative row $($expected.Provider) validationReportError was '$actualReportError', expected empty."
        }
        elseif ($expectedReportError -eq 'Could not parse validation report:') {
            Assert-Condition ($actualReportError.StartsWith('Could not parse validation report:')) "Negative row $($expected.Provider) validationReportError was '$actualReportError'."
        }
        else {
            Assert-Condition ($actualReportError -ceq $expectedReportError) "Negative row $($expected.Provider) validationReportError was '$actualReportError', expected '$expectedReportError'."
        }
        $rowDirectory = Join-Path $negativeOutput ([string]$actual.folder)
        Assert-Condition (Test-Path -LiteralPath (Join-Path $rowDirectory 'run.log') -PathType Leaf) "Negative row $($expected.Provider) is missing run.log."
        Assert-Condition (Test-Path -LiteralPath (Join-Path $rowDirectory 'command.txt') -PathType Leaf) "Negative row $($expected.Provider) is missing command.txt."
        $storedExitCode = (Get-Content -LiteralPath (Join-Path $rowDirectory 'exit-code.txt') -Raw -Encoding UTF8).Trim()
        Assert-Condition ($storedExitCode -eq [string]$expected.ExpectedExitCode) "Negative row $($expected.Provider) exit-code.txt was '$storedExitCode'."
        if ($expected.ExpectedStatus -eq 'Passed') {
            $negativeReportPath = Join-Path $negativeOutput ([string]$actual.validationReportPath)
            Assert-Condition (Test-Path -LiteralPath $negativeReportPath -PathType Leaf) 'Negative run CaseValid row report did not exist.'
        }
    }
    Write-Host ("PASS matrix stub-backed report checks: {0} rows; 1 Passed, 1 Unavailable, {1} Failed; report errors matched." -f
        $negativeCases.Count, ($negativeCases.Count - 2))

    # All-Unavailable run: exit 3 with the not-offered diagnostic is not a failure.
    $unavailableOutput = Join-Path $tempRoot 'unavailable-run'
    $unavailableRun = Invoke-MatrixScript -ExtraArguments ($baseArguments + @(
        '-OutputDirectory', $unavailableOutput,
        '-EpMatrix', 'CaseExit3Unavailable:CPU:0'))
    if ($unavailableRun.ExitCode -ne 0) {
        $unavailableRun.Output | ForEach-Object { Write-Host $_ }
        throw "Validation matrix check failed: all-Unavailable run exited $($unavailableRun.ExitCode), expected 0."
    }
    $unavailableSummaryPath = Join-Path $unavailableOutput 'matrix-summary.json'
    Assert-Condition (Test-Path -LiteralPath $unavailableSummaryPath -PathType Leaf) 'All-Unavailable run did not write matrix-summary.json.'
    Assert-Condition (Test-Path -LiteralPath (Join-Path $unavailableOutput 'matrix-summary.txt') -PathType Leaf) 'All-Unavailable run did not write matrix-summary.txt.'
    $unavailableSummary = Get-Content -LiteralPath $unavailableSummaryPath -Raw -Encoding UTF8 | ConvertFrom-Json
    Assert-Condition ([int]$unavailableSummary.overallExitCode -eq 0) 'All-Unavailable run overallExitCode was not 0.'
    Assert-Condition ([int]$unavailableSummary.rowCount -eq 1) 'All-Unavailable run rowCount was not 1.'
    Assert-Condition ([int]$unavailableSummary.passedCount -eq 0) 'All-Unavailable run passedCount was not 0.'
    Assert-Condition ([int]$unavailableSummary.unavailableCount -eq 1) 'All-Unavailable run unavailableCount was not 1.'
    Assert-Condition ([int]$unavailableSummary.failedCount -eq 0) 'All-Unavailable run failedCount was not 0.'
    $unavailableRows = @($unavailableSummary.rows)
    Assert-Condition ($unavailableRows.Count -eq 1) 'All-Unavailable run rows did not contain one row.'
    Assert-Condition ([string]$unavailableRows[0].status -eq 'Unavailable') 'All-Unavailable row status was not Unavailable.'
    Assert-Condition ([int]$unavailableRows[0].exitCode -eq 3) 'All-Unavailable row exitCode was not 3.'
    Assert-Condition (-not [bool]$unavailableRows[0].validationReportVerified) 'All-Unavailable row validationReportVerified was true.'
    Assert-Condition ([string]::IsNullOrEmpty([string]$unavailableRows[0].validationReportError)) 'All-Unavailable row validationReportError was not empty.'
    Assert-Condition ([string]::IsNullOrEmpty([string]$unavailableRows[0].error)) 'All-Unavailable row error was not empty.'
    $unavailableRowDirectory = Join-Path $unavailableOutput ([string]$unavailableRows[0].folder)
    Assert-Condition ((Get-Content -LiteralPath (Join-Path $unavailableRowDirectory 'exit-code.txt') -Raw -Encoding UTF8).Trim() -eq '3') 'All-Unavailable row exit-code.txt did not contain 3.'
    Write-Host 'PASS matrix all-Unavailable run: exit 0; 1 Unavailable row; no Failed rows; summaries written.'

    # 4. Row launch error: a non-executable sample makes both rows Failed with the error recorded.
    $badSamplePath = Join-Path $tempRoot 'not-an-executable.exe'
    [System.IO.File]::WriteAllText($badSamplePath, 'This is not a PE executable.', $utf8NoBom)
    $rowErrorOutput = Join-Path $tempRoot 'row-error-run'
    $rowErrorRun = Invoke-MatrixScript -ExtraArguments @(
        '-ModelPath', $modelPath,
        '-ImagePath', $imagePath,
        '-ExpectedModelSha256', $modelHash,
        '-ExpectedImageSha256', $imageHash,
        '-SamplePath', $badSamplePath,
        '-Runs', $testRuns,
        '-OutputDirectory', $rowErrorOutput,
        '-EpMatrix', 'CPUExecutionProvider:CPU:0,DmlExecutionProvider:GPU:0')
    if ($rowErrorRun.ExitCode -ne 1) {
        $rowErrorRun.Output | ForEach-Object { Write-Host $_ }
        throw "Validation matrix check failed: row launch error run exited $($rowErrorRun.ExitCode), expected 1."
    }
    $rowErrorSummaryPath = Join-Path $rowErrorOutput 'matrix-summary.json'
    Assert-Condition (Test-Path -LiteralPath $rowErrorSummaryPath -PathType Leaf) 'Row launch error run did not write matrix-summary.json.'
    Assert-Condition (Test-Path -LiteralPath (Join-Path $rowErrorOutput 'matrix-summary.txt') -PathType Leaf) 'Row launch error run did not write matrix-summary.txt.'
    $rowErrorSummary = Get-Content -LiteralPath $rowErrorSummaryPath -Raw -Encoding UTF8 | ConvertFrom-Json
    Assert-Condition ([int]$rowErrorSummary.overallExitCode -eq 1) 'Row launch error overallExitCode was not 1.'
    Assert-Condition ([int]$rowErrorSummary.rowCount -eq 2) 'Row launch error rowCount was not 2.'
    Assert-Condition ([int]$rowErrorSummary.passedCount -eq 0) 'Row launch error passedCount was not 0.'
    Assert-Condition ([int]$rowErrorSummary.failedCount -eq 2) 'Row launch error failedCount was not 2.'
    $rowErrorRows = @($rowErrorSummary.rows)
    Assert-Condition ($rowErrorRows.Count -eq 2) 'Row launch error rows did not contain two rows.'
    foreach ($row in $rowErrorRows) {
        Assert-Condition ([string]$row.status -eq 'Failed') 'Row launch error row status was not Failed.'
        Assert-Condition ([int]$row.exitCode -eq -1) "Row launch error row exitCode was $($row.exitCode), expected -1."
        Assert-Condition (-not [string]::IsNullOrWhiteSpace([string]$row.error)) 'Row launch error row error was empty.'
        Assert-Condition (-not [bool]$row.validationReportVerified) 'Row launch error row validationReportVerified was true.'
        $rowDirectory = Join-Path $rowErrorOutput ([string]$row.folder)
        foreach ($fileName in @('run.log', 'exit-code.txt', 'command.txt')) {
            Assert-Condition (Test-Path -LiteralPath (Join-Path $rowDirectory $fileName) -PathType Leaf) "Row launch error row is missing $fileName."
        }
        $rowLog = Get-Content -LiteralPath (Join-Path $rowDirectory 'run.log') -Raw -Encoding UTF8
        Assert-Condition ($rowLog -match 'Matrix script error:') 'Row launch error run.log did not record the matrix script error.'
        Assert-Condition ((Get-Content -LiteralPath (Join-Path $rowDirectory 'exit-code.txt') -Raw -Encoding UTF8).Trim() -eq '-1') 'Row launch error exit-code.txt did not contain -1.'
    }
    Write-Host 'PASS matrix row launch error: exit 1; 2 Failed rows; errors and row files recorded.'

    # 5. Preflight failures exit 2 before creating the output folder.
    function Assert-PreflightFailure {
        param(
            [string]$Name,
            [string[]]$Arguments,
            [string]$ExpectedText,
            [string]$AbsentPath = ''
        )
        $run = Invoke-MatrixScript -ExtraArguments $Arguments
        $text = ($run.Output -join "`n")
        if ($run.ExitCode -ne 2 -or $text -notmatch [regex]::Escape($ExpectedText)) {
            $run.Output | ForEach-Object { Write-Host $_ }
            throw "Validation matrix check failed: preflight '$Name' expected exit 2 with '$ExpectedText', got exit $($run.ExitCode)."
        }
        if (-not [string]::IsNullOrEmpty($AbsentPath)) {
            Assert-Condition (-not (Test-Path -LiteralPath $AbsentPath)) "Preflight '$Name' created $AbsentPath."
        }
        Write-Host ("PASS preflight {0}: exit 2; {1}" -f $Name, $ExpectedText)
    }

    foreach ($invalidRuns in @('0', '101', 'abc')) {
        $invalidRunsOutput = Join-Path $tempRoot ('preflight-runs-' + $invalidRuns)
        Assert-PreflightFailure -Name "Runs=$invalidRuns" -Arguments @(
            '-ModelPath', $modelPath,
            '-ImagePath', $imagePath,
            '-ExpectedModelSha256', $modelHash,
            '-ExpectedImageSha256', $imageHash,
            '-SamplePath', $stubExePath,
            '-Runs', $invalidRuns,
            '-OutputDirectory', $invalidRunsOutput,
            '-EpMatrix', 'CPUExecutionProvider:CPU:0') `
            -ExpectedText 'Preflight failed: Runs must be an integer from 1 to 100.' `
            -AbsentPath $invalidRunsOutput
    }

    $modelMismatchOutput = Join-Path $tempRoot 'preflight-model-hash'
    Assert-PreflightFailure -Name 'model hash mismatch' -Arguments @(
        '-ModelPath', $modelPath,
        '-ImagePath', $imagePath,
        '-ExpectedModelSha256', ('0' * 64),
        '-ExpectedImageSha256', $imageHash,
        '-SamplePath', $stubExePath,
        '-Runs', $testRuns,
        '-OutputDirectory', $modelMismatchOutput,
        '-EpMatrix', 'CPUExecutionProvider:CPU:0') `
        -ExpectedText 'Preflight failed: Model SHA-256 mismatch.' `
        -AbsentPath $modelMismatchOutput

    $imageMismatchOutput = Join-Path $tempRoot 'preflight-image-hash'
    Assert-PreflightFailure -Name 'image hash mismatch' -Arguments @(
        '-ModelPath', $modelPath,
        '-ImagePath', $imagePath,
        '-ExpectedModelSha256', $modelHash,
        '-ExpectedImageSha256', ('0' * 64),
        '-SamplePath', $stubExePath,
        '-Runs', $testRuns,
        '-OutputDirectory', $imageMismatchOutput,
        '-EpMatrix', 'CPUExecutionProvider:CPU:0') `
        -ExpectedText 'Preflight failed: Image SHA-256 mismatch.' `
        -AbsentPath $imageMismatchOutput

    foreach ($lockedInput in @(
        [pscustomobject]@{ Name = 'model'; Path = $modelPath },
        [pscustomobject]@{ Name = 'image'; Path = $imagePath },
        [pscustomobject]@{ Name = 'sample'; Path = $stubExePath }
    )) {
        $lockedOutput = Join-Path $tempRoot ('preflight-locked-' + $lockedInput.Name)
        $fileLock = [System.IO.File]::Open($lockedInput.Path, [System.IO.FileMode]::Open,
            [System.IO.FileAccess]::Read, [System.IO.FileShare]::None)
        try {
            Assert-PreflightFailure -Name "$($lockedInput.Name) read failure" -Arguments ($baseArguments + @(
                '-OutputDirectory', $lockedOutput,
                '-EpMatrix', 'CPUExecutionProvider:CPU:0')) `
                -ExpectedText 'Preflight failed: Could not read model, image or sample file:' `
                -AbsentPath $lockedOutput
        }
        finally {
            $fileLock.Dispose()
        }
    }

    $invalidMatrixOutput = Join-Path $tempRoot 'preflight-matrix'
    Assert-PreflightFailure -Name 'invalid matrix' -Arguments @(
        '-ModelPath', $modelPath,
        '-ImagePath', $imagePath,
        '-ExpectedModelSha256', $modelHash,
        '-ExpectedImageSha256', $imageHash,
        '-SamplePath', $stubExePath,
        '-Runs', $testRuns,
        '-OutputDirectory', $invalidMatrixOutput,
        '-EpMatrix', 'WebGpuExecutionProvider:TPU:0') `
        -ExpectedText 'Preflight failed: Invalid device type' `
        -AbsentPath $invalidMatrixOutput

    $nonEmptyOutput = Join-Path $tempRoot 'preflight-non-empty'
    New-Item -ItemType Directory -Path $nonEmptyOutput -Force | Out-Null
    $existingFile = Join-Path $nonEmptyOutput 'existing.txt'
    [System.IO.File]::WriteAllText($existingFile, 'keep me', $utf8NoBom)
    Assert-PreflightFailure -Name 'non-empty output' -Arguments ($baseArguments + @(
        '-OutputDirectory', $nonEmptyOutput,
        '-EpMatrix', 'CPUExecutionProvider:CPU:0')) `
        -ExpectedText 'Preflight failed: OutputDirectory must be new or empty to keep runs separate:'
    Assert-Condition (Test-Path -LiteralPath $existingFile -PathType Leaf) 'Preflight non-empty output removed the existing file.'
    Assert-Condition (-not (Test-Path -LiteralPath (Join-Path $nonEmptyOutput 'matrix-summary.json'))) 'Preflight non-empty output wrote matrix-summary.json.'
    Write-Host 'PASS preflight non-empty output kept the existing file and wrote no summary.'

    Write-Host 'All validation matrix checks passed.'
}
finally {
    if (Test-Path -LiteralPath $tempRoot) {
        Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
