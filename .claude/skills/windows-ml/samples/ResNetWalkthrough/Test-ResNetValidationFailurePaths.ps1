#requires -Version 5.1
<#
.SYNOPSIS
Focused failure-path checks for ResNetWalkthrough placement validation and Invoke-ResNetProviderValidation.ps1.

.DESCRIPTION
Runs two kinds of checks against temporary test data outside the repository:
1. Runs the real ResNetWalkthrough.exe with --profile on a synthetic ONNX model that has
   ResNet-compatible input/output metadata and a CPU-only NonMaxSuppression node. The
   installed, ready WebGPU EP and a matching GPU place other nodes on GPU, so the mixed CPU fallback must make the sample
   exit 4 and write a failed placement report.
2. Runs the real Invoke-ResNetProviderValidation.ps1 with temporary stub wpr.exe,
   tracerpt.exe and sample executables to verify its exit code and result checks without
   a real ETW capture:
   - a passing control run exits 0;
   - a PARTIAL CPU fallback makes the wrapper exit nonzero;
   - missing latency samples in the sample report make the wrapper exit nonzero;
   - a missing, unreadable (empty or malformed) or multiple sample report makes the wrapper exit
     nonzero with one root-cause failure, while an independent ETW failure is still recorded;
   - a wrong report field (image SHA-256) makes the wrapper exit nonzero;
   - a nonzero wpr -stop exit makes the wrapper fail even if report and trace checks pass.

Prerequisites: an elevated PowerShell window, built Release sample, installed and ready WebGPU EP
with a matching GPU for the real-sample case, and
%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe (included with .NET Framework 4.x)
to compile the temporary test stubs. No real model download, WPR trace or ETW session is used.
#>
[CmdletBinding()]
param(
    [string]$SamplePath = '',
    [string]$WrapperPath = '',
    [string]$Provider = 'WebGpuExecutionProvider'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Synthetic test-only ONNX graph: float32 input [1,3,224,224], float32 output [1,1000],
# with NonMaxSuppression and Cast partitioned to CPU while other nodes run on WebGPU.
# SHA-256: f48522f7fab166fbabfcc3ee4cf88f66dc0c8902fce482c16f85f34e91126858
$mixedModelBase64 = 'CAg6jQgKMgoFaW5wdXQSBGZsYXQaDWZsYXR0ZW5faW5wdXQiB0ZsYXR0ZW4qCwoEYXhpcxgBoAECCkMKBGZsYXQKDHN0YXJ0c19ib3hlcwoKZW5kc19ib3hlcwoFYXhlczESBmJveGVzNBoLc2xpY2VfYm94ZXMiBVNsaWNlCjQKBmJveGVzNAoLc2hhcGVfYm94ZXMSBWJveGVzGg1yZXNoYXBlX2JveGVzIgdSZXNoYXBlCkMKBGZsYXQKDHN0YXJ0c19zY29yZQoKZW5kc19zY29yZQoFYXhlczESBnNjb3JlMRoLc2xpY2Vfc2NvcmUiBVNsaWNlCjUKBnNjb3JlMQoLc2hhcGVfc2NvcmUSBnNjb3JlcxoNcmVzaGFwZV9zY29yZSIHUmVzaGFwZQpBCgVib3hlcwoGc2NvcmVzCgptYXhfb3V0cHV0EghzZWxlY3RlZBoHbm1zX2NwdSIRTm9uTWF4U3VwcHJlc3Npb24KNgoIc2VsZWN0ZWQSCnNlbGVjdGVkX2YaDWNhc3Rfc2VsZWN0ZWQiBENhc3QqCQoCdG8YAaABAgpWCgpzZWxlY3RlZF9mEg1zZWxlY3RlZF9tZWFuGg1tZWFuX3NlbGVjdGVkIgpSZWR1Y2VNZWFuKg0KBGF4ZXNAAEABoAEHKg8KCGtlZXBkaW1zGACgAQIKRAoNc2VsZWN0ZWRfbWVhbgoJc2hhcGVfb25lEg9zZWxlY3RlZF9zY2FsYXIaDnJlc2hhcGVfc2NhbGFyIgdSZXNoYXBlCl0KDHNoYXBlX2xvZ2l0cxILemVyb19sb2dpdHMaC3plcm9fbG9naXRzIg9Db25zdGFudE9mU2hhcGUqIgoFdmFsdWUqFggBEAEiBAAAAABCCnplcm9fdmFsdWWgAQQKNwoLemVyb19sb2dpdHMKD3NlbGVjdGVkX3NjYWxhchIGb3V0cHV0GgphZGRfc2NhbGFyIgNBZGQSF21peGVkX2NwdV9mYWxsYmFja190ZXN0KhUIARAHOgEAQgxzdGFydHNfYm94ZXMqEwgBEAc6AQRCCmVuZHNfYm94ZXMqFQgBEAc6AQRCDHN0YXJ0c19zY29yZSoTCAEQBzoBBUIKZW5kc19zY29yZSoOCAEQBzoBAUIFYXhlczEqFggDEAc6AwEBBEILc2hhcGVfYm94ZXMqFggDEAc6AwEBAUILc2hhcGVfc2NvcmUqEggBEAc6AQFCCXNoYXBlX29uZSoXCAIQBzoDAegHQgxzaGFwZV9sb2dpdHMqEwgBEAc6AQFCCm1heF9vdXRwdXRaIQoFaW5wdXQSGAoWCAESEgoCCAEKAggDCgMI4AEKAwjgAWIZCgZvdXRwdXQSDwoNCAESCQoCCAEKAwjoB0IECgAQDQ=='

function Test-IsAdministrator {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Assert-Condition {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) {
        throw "Failure-path check failed: $Message"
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

function Restore-TestEnvironment {
    foreach ($name in $script:originalEnvironment.Keys) {
        $savedValue = $script:originalEnvironment[$name]
        if ($savedValue.Exists) {
            [System.Environment]::SetEnvironmentVariable($name, $savedValue.Value, 'Process')
        }
        else {
            [System.Environment]::SetEnvironmentVariable($name, $null, 'Process')
        }
    }
}

function Write-TraceXml {
    param(
        [string]$Path,
        [int]$TargetNodes,
        [int]$CpuNodes,
        [string]$TargetProvider
    )

    $xml = @"
<?xml version="1.0" encoding="utf-8"?>
<Events>
  <Event>
    <System><Execution ProcessID="4242" /></System>
    <RenderingInfo><Task>EpDeviceUsage</Task></RenderingInfo>
    <EventData>
      <Data Name="sessionId">test-session</Data>
      <Data Name="executionProviderType">$TargetProvider</Data>
      <Data Name="hardwareDeviceType">GPU</Data>
      <Data Name="assignedNodeCount">$TargetNodes</Data>
    </EventData>
  </Event>
  <Event>
    <System><Execution ProcessID="4242" /></System>
    <RenderingInfo><Task>EpDeviceUsage</Task></RenderingInfo>
    <EventData>
      <Data Name="sessionId">test-session</Data>
      <Data Name="executionProviderType">CPUExecutionProvider</Data>
      <Data Name="hardwareDeviceType">CPU</Data>
      <Data Name="assignedNodeCount">$CpuNodes</Data>
    </EventData>
  </Event>
  <Event>
    <System><Execution ProcessID="4242" /></System>
    <RenderingInfo><Task>ONNXRuntimeLogEvent</Task></RenderingInfo>
    <EventData>
      <Data Name="message">All nodes placed on [$TargetProvider]. Number of nodes: $TargetNodes</Data>
    </EventData>
  </Event>
</Events>
"@
    Set-Content -LiteralPath $Path -Value $xml -Encoding UTF8
}

$processEnvironment = [System.Environment]::GetEnvironmentVariables('Process')
$originalEnvironment = @{}
foreach ($environmentName in @('PATH', 'RESNET_TEST_TRACE_XML', 'RESNET_TEST_REPORT_MODE')) {
    $originalEnvironment[$environmentName] = [pscustomobject]@{
        Exists = $processEnvironment.Contains($environmentName)
        Value = [System.Environment]::GetEnvironmentVariable($environmentName, 'Process')
    }
}
$originalPath = $env:PATH
$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('ResNetValidationFailureTests-' + [Guid]::NewGuid().ToString('N'))

try {
    if (-not (Test-IsAdministrator)) {
        throw 'Run this script in an elevated PowerShell window. The ETW wrapper check requires administrator privileges.'
    }

    if ([string]::IsNullOrWhiteSpace($WrapperPath)) {
        $WrapperPath = Join-Path $PSScriptRoot 'Invoke-ResNetProviderValidation.ps1'
    }
    $wrapperFull = (Resolve-Path -LiteralPath $WrapperPath -ErrorAction Stop).ProviderPath
    Assert-Condition (Test-Path -LiteralPath $wrapperFull -PathType Leaf) "Wrapper script not found: $wrapperFull"

    if ([string]::IsNullOrWhiteSpace($SamplePath)) {
        $SamplePath = Join-Path $PSScriptRoot 'bin\Release\net8.0-windows10.0.18362.0\win-x64\ResNetWalkthrough.exe'
    }
    $sampleFull = (Resolve-Path -LiteralPath $SamplePath -ErrorAction Stop).ProviderPath
    Assert-Condition (Test-Path -LiteralPath $sampleFull -PathType Leaf) "Sample executable not found: $sampleFull. Build it first with: dotnet build .\ResNetWalkthrough.csproj -c Release -m:1"

    New-Item -ItemType Directory -Path $tempRoot -Force | Out-Null

    $mixedModelPath = Join-Path $tempRoot 'mixed-cpu-fallback.onnx'
    [System.IO.File]::WriteAllBytes($mixedModelPath, [Convert]::FromBase64String($mixedModelBase64))
    $imagePath = Join-Path $tempRoot 'white.png'
    Add-Type -AssemblyName System.Drawing
    $bitmap = New-Object System.Drawing.Bitmap 32, 32
    $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
    $graphics.Clear([System.Drawing.Color]::White)
    $graphics.Dispose()
    $bitmap.Save($imagePath, [System.Drawing.Imaging.ImageFormat]::Png)
    $bitmap.Dispose()

    # 1. Real sample run with a mixed GPU/CPU node assignment must exit 4.
    $mixedProfileDirectory = Join-Path $tempRoot 'mixed-profile'
    $mixedRun = Invoke-CapturedCommand -FilePath $sampleFull -Arguments @(
        $mixedModelPath, $imagePath, $Provider, 'GPU', '0', '--profile', $mixedProfileDirectory, '--runs', '1')
    if ($mixedRun.ExitCode -ne 4) {
        $mixedRun.Output | ForEach-Object { Write-Host $_ }
        throw "Failure-path check failed: expected exit code 4 for mixed CPU fallback, got $($mixedRun.ExitCode)."
    }
    Assert-Condition (($mixedRun.Output -join "`n") -match 'Placement check: FAIL -') 'Sample output did not report a failed placement check.'
    Assert-Condition (($mixedRun.Output -join "`n") -match 'CPUExecutionProvider') 'Sample output did not report the CPU fallback provider.'

    $mixedReportPath = Join-Path $mixedProfileDirectory ("$Provider-validation.json")
    Assert-Condition (Test-Path -LiteralPath $mixedReportPath -PathType Leaf) "Mixed-fallback report not found: $mixedReportPath"
    $mixedReport = Get-Content -LiteralPath $mixedReportPath -Raw -Encoding UTF8 | ConvertFrom-Json
    Assert-Condition (-not [bool]$mixedReport.placement.passed) 'Mixed-fallback report unexpectedly passed placement.'
    Assert-Condition ($mixedReport.placement.failureReason -match 'CPUExecutionProvider' -and
        $mixedReport.placement.failureReason -match [regex]::Escape($Provider)) 'Mixed-fallback failure reason does not name the outside CPU provider and selected provider.'
    Assert-Condition ([int]$mixedReport.placement.totalNodeExecutions -gt [int]$mixedReport.placement.targetNodeExecutions -and
        [int]$mixedReport.placement.targetNodeExecutions -gt 0) 'Mixed-fallback report does not contain both target and outside node executions.'

    $providerEntries = @($mixedReport.placement.byProvider.PSObject.Properties | ForEach-Object {
        [pscustomobject]@{
            Name = $_.Name
            UniqueNodes = [int]$_.Value.uniqueNodes
            NodeExecutions = [int]$_.Value.nodeExecutions
        }
    })
    $targetEntry = @($providerEntries | Where-Object { $_.Name -ieq $Provider }) | Select-Object -First 1
    $outsideEntries = @($providerEntries | Where-Object { $_.Name -ine $Provider -and $_.NodeExecutions -gt 0 })
    Assert-Condition ($null -ne $targetEntry -and $targetEntry.UniqueNodes -gt 0 -and $targetEntry.NodeExecutions -gt 0) 'Report has no executed target-provider nodes.'
    Assert-Condition ($outsideEntries.Count -gt 0) 'Report has no executed outside-provider nodes.'
    $outsideSummary = ($outsideEntries | ForEach-Object { "$($_.Name): $($_.UniqueNodes) unique node(s), $($_.NodeExecutions) execution(s)" }) -join ', '
    Write-Host ("PASS mixed CPU fallback: exit 4; {0} unique node(s), {1} execution(s) on {2}; {3} of {4} Node events outside ({5})" -f
        $targetEntry.UniqueNodes, $targetEntry.NodeExecutions, $Provider,
        ([int]$mixedReport.placement.totalNodeExecutions - [int]$mixedReport.placement.targetNodeExecutions),
        $mixedReport.placement.totalNodeExecutions, $outsideSummary)

    # 2. Stub-backed ETW wrapper checks: control passes; PARTIAL fallback and missing latency samples fail.
    $cscCandidates = @(
        (Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'),
        (Join-Path $env:WINDIR 'Microsoft.NET\Framework\v4.0.30319\csc.exe')
    )
    $cscPath = $cscCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    Assert-Condition ($null -ne $cscPath) 'csc.exe from .NET Framework 4.x was not found.'

    $shimDirectory = Join-Path $tempRoot 'stubs'
    New-Item -ItemType Directory -Path $shimDirectory -Force | Out-Null
    $shimSourcePath = Join-Path $tempRoot 'ResNetValidationShim.cs'
    $shimExePath = Join-Path $shimDirectory 'resnet-test-shim.exe'
    $shimSource = @'
using System;
using System.IO;
using System.Security.Cryptography;
using System.Text;

internal static class ResNetValidationShim
{
    private static int Main(string[] args)
    {
        string name = Path.GetFileNameWithoutExtension(Environment.GetCommandLineArgs()[0]).ToLowerInvariant();
        if (name == "wpr") return RunWpr(args);
        if (name == "tracerpt") return RunTracerpt(args);
        if (name == "fakesample") return RunSample(args);
        Console.Error.WriteLine("Unknown shim name: " + name);
        return 2;
    }

    private static int RunWpr(string[] args)
    {
        if (args.Length >= 1 && args[0] == "-start") return 0;
        if (args.Length >= 2 && args[0] == "-stop")
        {
            File.WriteAllText(args[1], "synthetic test trace");
            if (Environment.GetEnvironmentVariable("RESNET_TEST_REPORT_MODE") == "wpr-stop-failure") return 1;
            return 0;
        }
        return 1;
    }

    private static int RunTracerpt(string[] args)
    {
        string xmlPath = null;
        string etlPath = null;
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (args[i] == "-o") xmlPath = args[i + 1];
            if (args[i] == "-l") etlPath = args[i + 1];
        }
        string fixture = Environment.GetEnvironmentVariable("RESNET_TEST_TRACE_XML");
        if (etlPath == null || !File.Exists(etlPath) || xmlPath == null ||
            string.IsNullOrEmpty(fixture) || !File.Exists(fixture)) return 1;
        File.Copy(fixture, xmlPath, true);
        return 0;
    }

    private static int RunSample(string[] args)
    {
        string modelPath = args.Length > 0 ? args[0] : "";
        string imagePath = args.Length > 1 ? args[1] : "";
        string provider = args.Length > 2 ? args[2] : "WebGpuExecutionProvider";
        string deviceType = args.Length > 3 ? args[3] : "GPU";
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
        Console.WriteLine(provider + ": NotReady");
        Console.WriteLine("Matching device 0: " + provider + ", Test, GPU");
        Console.WriteLine("Input data: System.Single [-1,3,224,224]");
        Console.WriteLine("Output resnetv24_dense0_fwd: System.Single [-1,1000]");
        Console.WriteLine("Class index 0: 100.0000%");
        Console.WriteLine("Latency (session.Run, 2 warmup runs excluded): runs=" + runs + ", min=1.00 ms, median=1.00 ms, mean=1.00 ms, max=1.00 ms");
        Console.WriteLine("Placement check: PASS - 10 profiled Node event(s) ran on " + provider + ".");
        Console.WriteLine("Run returned successfully. ORT event-trace node placement was verified; classification accuracy was not evaluated.");
        if (!string.IsNullOrEmpty(profileDir))
        {
            string mode = Environment.GetEnvironmentVariable("RESNET_TEST_REPORT_MODE") ?? "valid";
            if (mode == "missing-report")
            {
                return 0;
            }
            Directory.CreateDirectory(profileDir);
            if (mode == "unreadable-report")
            {
                File.WriteAllText(Path.Combine(profileDir, provider + "-validation.json"), "", new UTF8Encoding(false));
                return 0;
            }
            if (mode == "malformed-report")
            {
                File.WriteAllText(Path.Combine(profileDir, provider + "-validation.json"), "{ this is not valid json", new UTF8Encoding(false));
                return 0;
            }
            string latency;
            if (mode == "missing-latency-samples")
            {
                latency = "{\"min\":1.0,\"median\":1.0,\"mean\":1.0,\"max\":1.0}";
            }
            else
            {
                string[] samples = new string[runs];
                for (int i = 0; i < runs; i++) samples[i] = "1.0";
                latency = "{\"min\":1.0,\"median\":1.0,\"mean\":1.0,\"max\":1.0,\"samples\":[" + string.Join(",", samples) + "]}";
            }
            string imageSha = mode == "wrong-report-field" ? new string('0', 64) : Sha256Hex(imagePath);
            string json = "{\n" +
                "  \"schemaVersion\": 1,\n" +
                "  \"requestedExecutionProvider\": \"" + provider + "\",\n" +
                "  \"selectedExecutionProvider\": \"" + provider + "\",\n" +
                "  \"deviceType\": \"" + deviceType + "\",\n" +
                "  \"deviceIndex\": " + deviceIndex + ",\n" +
                "  \"modelSha256\": \"" + Sha256Hex(modelPath) + "\",\n" +
                "  \"imageSha256\": \"" + imageSha + "\",\n" +
                "  \"warmupRuns\": 2,\n" +
                "  \"measuredRuns\": " + runs + ",\n" +
                "  \"latencyMs\": " + latency + ",\n" +
                "  \"placement\": { \"passed\": true, \"targetProvider\": \"" + provider + "\", \"targetNodeExecutions\": 10, \"totalNodeExecutions\": 10 }\n" +
                "}\n";
            File.WriteAllText(Path.Combine(profileDir, provider + "-validation.json"), json, new UTF8Encoding(false));
            if (mode == "multiple-reports")
            {
                File.WriteAllText(Path.Combine(profileDir, "ZExtra-validation.json"), json, new UTF8Encoding(false));
            }
        }
        return 0;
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
    Set-Content -LiteralPath $shimSourcePath -Value $shimSource -Encoding UTF8
    $compile = Invoke-CapturedCommand -FilePath $cscPath -Arguments @(
        '/nologo', '/target:exe', "/out:$shimExePath", $shimSourcePath)
    if ($compile.ExitCode -ne 0) {
        $compile.Output | ForEach-Object { Write-Host $_ }
        throw 'Could not compile the temporary test shim.'
    }
    foreach ($name in @('wpr.exe', 'tracerpt.exe', 'fakesample.exe')) {
        Copy-Item -LiteralPath $shimExePath -Destination (Join-Path $shimDirectory $name) -Force
    }

    $windowsPowerShell = Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $wprProfileFixture = Join-Path $tempRoot 'WinML.test.wprp'
    Set-Content -LiteralPath $wprProfileFixture -Value '<WindowsPerformanceRecorder />' -Encoding UTF8
    $runs = 3

    $cases = @(
        [pscustomobject]@{
            Name = 'control-pass'
            TargetNodes = 10
            CpuNodes = 0
            ReportMode = 'valid'
            ExpectedExitCode = 0
            ExpectedPassed = $true
            ExpectedEtwPassed = $true
            ExpectedOrtPlacementPassed = $true
            ExpectedReportValid = $true
            ExpectedLatencyValid = $true
            ExpectedSchemaVersion = 1
            ExpectedMeasuredRuns = 3
            ExpectedReportError = ''
            ExpectedFailures = @()
        },
        [pscustomobject]@{
            Name = 'wpr-stop-failure'
            TargetNodes = 10
            CpuNodes = 0
            ReportMode = 'wpr-stop-failure'
            ExpectedExitCode = 1
            ExpectedPassed = $false
            ExpectedEtwPassed = $true
            ExpectedOrtPlacementPassed = $true
            ExpectedReportValid = $true
            ExpectedLatencyValid = $true
            ExpectedSchemaVersion = 1
            ExpectedMeasuredRuns = 3
            ExpectedReportError = ''
            ExpectedFailures = @('wpr -stop failed with exit code 1.')
        },
        [pscustomobject]@{
            Name = 'partial-cpu-fallback'
            TargetNodes = 10
            CpuNodes = 2
            ReportMode = 'valid'
            ExpectedExitCode = 1
            ExpectedPassed = $false
            ExpectedEtwPassed = $false
            ExpectedOrtPlacementPassed = $true
            ExpectedReportValid = $true
            ExpectedLatencyValid = $true
            ExpectedSchemaVersion = 1
            ExpectedMeasuredRuns = 3
            ExpectedReportError = ''
            ExpectedFailures = @(
                'Windows ML ETW placement check failed: ETW CPU Fallback is not NONE: PARTIAL - 2 of 12 nodes ran on CPU.'
            )
        },
        [pscustomobject]@{
            Name = 'missing-latency-samples'
            TargetNodes = 10
            CpuNodes = 0
            ReportMode = 'missing-latency-samples'
            ExpectedExitCode = 1
            ExpectedPassed = $false
            ExpectedEtwPassed = $true
            ExpectedOrtPlacementPassed = $true
            ExpectedReportValid = $true
            ExpectedLatencyValid = $false
            ExpectedSchemaVersion = 1
            ExpectedMeasuredRuns = 3
            ExpectedReportError = 'Validation report check failed: latencyMs.samples missing.'
            ExpectedFailures = @(
                'Sample validation report did not contain 3 finite measured latency samples.'
            )
        },
        [pscustomobject]@{
            Name = 'missing-report'
            TargetNodes = 10
            CpuNodes = 0
            ReportMode = 'missing-report'
            ExpectedExitCode = 1
            ExpectedPassed = $false
            ExpectedEtwPassed = $true
            ExpectedOrtPlacementPassed = $false
            ExpectedReportValid = $false
            ExpectedLatencyValid = $false
            ExpectedSchemaVersion = 0
            ExpectedMeasuredRuns = 0
            ExpectedReportError = 'Sample wrote no validation report.'
            ExpectedFailures = @(
                'Sample wrote no validation report.'
            )
        },
        [pscustomobject]@{
            Name = 'unreadable-report'
            TargetNodes = 10
            CpuNodes = 0
            ReportMode = 'unreadable-report'
            ExpectedExitCode = 1
            ExpectedPassed = $false
            ExpectedEtwPassed = $true
            ExpectedOrtPlacementPassed = $false
            ExpectedReportValid = $false
            ExpectedLatencyValid = $false
            ExpectedSchemaVersion = 0
            ExpectedMeasuredRuns = 0
            ExpectedReportError = 'Validation report is empty.'
            ExpectedFailures = @(
                'Validation report is empty.'
            )
        },
        [pscustomobject]@{
            Name = 'malformed-report'
            TargetNodes = 10
            CpuNodes = 0
            ReportMode = 'malformed-report'
            ExpectedExitCode = 1
            ExpectedPassed = $false
            ExpectedEtwPassed = $true
            ExpectedOrtPlacementPassed = $false
            ExpectedReportValid = $false
            ExpectedLatencyValid = $false
            ExpectedSchemaVersion = 0
            ExpectedMeasuredRuns = 0
            ExpectedReportError = ''
            ExpectedReportErrorPrefix = 'Could not parse validation report:'
            ExpectedFailures = @(
                'Could not parse validation report:'
            )
            ExpectedFailuresPrefix = $true
        },
        [pscustomobject]@{
            Name = 'missing-report-partial-fallback'
            TargetNodes = 10
            CpuNodes = 2
            ReportMode = 'missing-report'
            ExpectedExitCode = 1
            ExpectedPassed = $false
            ExpectedEtwPassed = $false
            ExpectedOrtPlacementPassed = $false
            ExpectedReportValid = $false
            ExpectedLatencyValid = $false
            ExpectedSchemaVersion = 0
            ExpectedMeasuredRuns = 0
            ExpectedReportError = 'Sample wrote no validation report.'
            ExpectedFailures = @(
                'Sample wrote no validation report.',
                'Windows ML ETW placement check failed: ETW CPU Fallback is not NONE: PARTIAL - 2 of 12 nodes ran on CPU.'
            )
        },
        [pscustomobject]@{
            Name = 'multiple-reports'
            TargetNodes = 10
            CpuNodes = 0
            ReportMode = 'multiple-reports'
            ExpectedExitCode = 1
            ExpectedPassed = $false
            ExpectedEtwPassed = $true
            ExpectedOrtPlacementPassed = $false
            ExpectedReportValid = $false
            ExpectedLatencyValid = $false
            ExpectedSchemaVersion = 0
            ExpectedMeasuredRuns = 0
            ExpectedReportError = ('Sample wrote multiple validation reports: ' +
                "$($Provider)-validation.json, ZExtra-validation.json.")
            ExpectedFailures = @(
                ('Sample wrote multiple validation reports: ' +
                    "$($Provider)-validation.json, ZExtra-validation.json.")
            )
        },
        [pscustomobject]@{
            Name = 'wrong-report-field'
            TargetNodes = 10
            CpuNodes = 0
            ReportMode = 'wrong-report-field'
            ExpectedExitCode = 1
            ExpectedPassed = $false
            ExpectedEtwPassed = $true
            ExpectedOrtPlacementPassed = $true
            ExpectedReportValid = $false
            ExpectedLatencyValid = $true
            ExpectedSchemaVersion = 1
            ExpectedMeasuredRuns = 3
            ExpectedReportError = 'Validation report check failed: imageSha256 mismatch.'
            ExpectedFailures = @(
                'Sample validation report check failed: imageSha256 mismatch.'
            )
        }
    )

    foreach ($case in $cases) {
        $caseDirectory = Join-Path $tempRoot ("etw-" + $case.Name)
        $caseOutput = Join-Path $caseDirectory 'out'
        New-Item -ItemType Directory -Path $caseOutput -Force | Out-Null
        $traceFixture = Join-Path $caseDirectory 'trace.xml'
        Write-TraceXml -Path $traceFixture -TargetNodes $case.TargetNodes -CpuNodes $case.CpuNodes -TargetProvider $Provider

        $env:RESNET_TEST_TRACE_XML = $traceFixture
        $env:RESNET_TEST_REPORT_MODE = $case.ReportMode
        $env:PATH = "$shimDirectory;$originalPath"
        try {
            $wrapperRun = Invoke-CapturedCommand -FilePath $windowsPowerShell -Arguments @(
                '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $wrapperFull,
                '-ModelPath', $mixedModelPath, '-ImagePath', $imagePath,
                '-WprProfilePath', $wprProfileFixture, '-OutputDirectory', $caseOutput,
                '-Runs', "$runs", '-SamplePath', (Join-Path $shimDirectory 'fakesample.exe'),
                '-Providers', $Provider)
        }
        finally {
            Restore-TestEnvironment
        }

        $resultFile = Get-ChildItem -LiteralPath $caseOutput -Recurse -Filter 'etw-result.json' |
            Select-Object -First 1
        if ($wrapperRun.ExitCode -ne $case.ExpectedExitCode -or $null -eq $resultFile) {
            $wrapperRun.Output | ForEach-Object { Write-Host $_ }
            throw ("Failure-path check failed for ETW case {0}: expected exit code {1}, got {2}; result file present = {3}." -f
                $case.Name, $case.ExpectedExitCode, $wrapperRun.ExitCode, ($null -ne $resultFile))
        }
        $result = Get-Content -LiteralPath $resultFile.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
        $failures = @($result.Failures)
        $expectedWprStopExitCode = 0
        if ($case.Name -eq 'wpr-stop-failure') {
            $expectedWprStopExitCode = 1
        }
        Assert-Condition ([bool]$result.Passed -eq $case.ExpectedPassed) "ETW case $($case.Name) Passed was $($result.Passed)."
        Assert-Condition ([int]$result.SampleExitCode -eq 0) "ETW case $($case.Name) sample did not exit 0."
        Assert-Condition ([int]$result.WprStopExitCode -eq $expectedWprStopExitCode) `
            "ETW case $($case.Name) WprStopExitCode was $($result.WprStopExitCode)."
        Assert-Condition ([bool]$result.OrtProfilePlacementPassed -eq [bool]$case.ExpectedOrtPlacementPassed) "ETW case $($case.Name) ORT profile placement passed was $($result.OrtProfilePlacementPassed)."
        Assert-Condition ([bool]$result.SampleReportValid -eq [bool]$case.ExpectedReportValid) "ETW case $($case.Name) sample report base checks valid was $($result.SampleReportValid)."
        Assert-Condition ([int]$result.SampleReportSchemaVersion -eq [int]$case.ExpectedSchemaVersion) "ETW case $($case.Name) sample report schema version was $($result.SampleReportSchemaVersion)."
        Assert-Condition ([int]$result.SampleReportMeasuredRuns -eq [int]$case.ExpectedMeasuredRuns) "ETW case $($case.Name) sample report measured runs was $($result.SampleReportMeasuredRuns)."
        $reportErrorPrefix = ''
        if ($null -ne $case.PSObject.Properties['ExpectedReportErrorPrefix']) {
            $reportErrorPrefix = [string]$case.ExpectedReportErrorPrefix
        }
        if (-not [string]::IsNullOrEmpty($reportErrorPrefix)) {
            Assert-Condition (([string]$result.SampleValidationReportError).StartsWith($reportErrorPrefix)) "ETW case $($case.Name) sample validation report error was '$($result.SampleValidationReportError)', expected prefix '$reportErrorPrefix'."
        }
        else {
            Assert-Condition ([string]$result.SampleValidationReportError -ceq [string]$case.ExpectedReportError) "ETW case $($case.Name) sample validation report error was '$($result.SampleValidationReportError)', expected '$($case.ExpectedReportError)'."
        }
        Assert-Condition ([bool]$result.LatencyReportValid -eq $case.ExpectedLatencyValid) "ETW case $($case.Name) latency validation was $($result.LatencyReportValid)."
        Assert-Condition ([bool]$result.WindowsMlEtw.Passed -eq $case.ExpectedEtwPassed) "ETW case $($case.Name) ETW placement passed was $($result.WindowsMlEtw.Passed)."
        $expectedFailures = @($case.ExpectedFailures)
        Assert-Condition ($failures.Count -eq $expectedFailures.Count) ("ETW case {0} expected {1} failure(s), got {2}: {3}" -f
            $case.Name, $expectedFailures.Count, $failures.Count, ($failures -join '; '))
        $expectedFailuresArePrefixes = $false
        if ($null -ne $case.PSObject.Properties['ExpectedFailuresPrefix']) {
            $expectedFailuresArePrefixes = [bool]$case.ExpectedFailuresPrefix
        }
        for ($failureIndex = 0; $failureIndex -lt $expectedFailures.Count; $failureIndex++) {
            $actualFailure = [string]$failures[$failureIndex]
            if ($expectedFailuresArePrefixes) {
                Assert-Condition ($actualFailure.StartsWith([string]$expectedFailures[$failureIndex])) ("ETW case {0} failure {1} was '{2}', expected prefix '{3}'." -f
                    $case.Name, $failureIndex, $actualFailure, $expectedFailures[$failureIndex])
            }
            else {
                Assert-Condition ($actualFailure -ceq [string]$expectedFailures[$failureIndex]) ("ETW case {0} failure {1} was '{2}', expected '{3}'." -f
                    $case.Name, $failureIndex, $actualFailure, $expectedFailures[$failureIndex])
            }
        }
        $fallback = @($result.WindowsMlEtw.CpuFallbackResults)[0]

        if ($case.Name -eq 'control-pass') {
            Assert-Condition ($fallback -match '^NONE\b') "Control ETW fallback was '$fallback' instead of NONE."
            Write-Host ("PASS ETW wrapper control: exit 0; CPU fallback '{0}'; latency samples valid; ETW passed" -f $fallback)
        }
        elseif ($case.Name -eq 'wpr-stop-failure') {
            Assert-Condition ($fallback -match '^NONE\b') "WPR-stop-failure ETW fallback was '$fallback'."
            Write-Host 'PASS ETW wrapper wpr -stop failure: exit 1; report and ETW passed; stop failure recorded.'
        }
        elseif ($case.Name -eq 'partial-cpu-fallback') {
            Assert-Condition ($fallback -match '^PARTIAL\b') "Partial-fallback ETW fallback was '$fallback'."
            Write-Host ("PASS ETW wrapper partial CPU fallback: exit {0}; CPU fallback '{1}'; failure recorded" -f $wrapperRun.ExitCode, $fallback)
        }
        elseif ($case.Name -eq 'missing-latency-samples') {
            Write-Host ("PASS ETW wrapper missing latency samples: exit {0}; ETW passed; latency samples valid = false" -f $wrapperRun.ExitCode)
        }
        elseif ($case.Name -eq 'missing-report') {
            Write-Host ("PASS ETW wrapper missing report: exit {0}; one root-cause failure recorded" -f $wrapperRun.ExitCode)
        }
        elseif ($case.Name -eq 'unreadable-report') {
            Write-Host ("PASS ETW wrapper unreadable report: exit {0}; one root-cause failure recorded" -f $wrapperRun.ExitCode)
        }
        elseif ($case.Name -eq 'malformed-report') {
            Write-Host ("PASS ETW wrapper malformed report: exit {0}; one root-cause failure recorded" -f $wrapperRun.ExitCode)
        }
        elseif ($case.Name -eq 'missing-report-partial-fallback') {
            Write-Host ("PASS ETW wrapper missing report with PARTIAL fallback: exit {0}; report and ETW failures recorded" -f $wrapperRun.ExitCode)
        }
        elseif ($case.Name -eq 'multiple-reports') {
            Write-Host ("PASS ETW wrapper multiple reports: exit {0}; one root-cause failure recorded" -f $wrapperRun.ExitCode)
        }
        elseif ($case.Name -eq 'wrong-report-field') {
            Write-Host ("PASS ETW wrapper wrong report field: exit {0}; image SHA-256 mismatch recorded" -f $wrapperRun.ExitCode)
        }
    }

    Write-Host 'All focused placement failure-path checks passed.'
}
finally {
    Restore-TestEnvironment
    if (Test-Path -LiteralPath $tempRoot) {
        Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
