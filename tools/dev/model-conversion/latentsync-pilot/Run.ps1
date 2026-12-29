# Developer-only actual stock-ORT proof. No model downloads, manifest changes, or app enablement.
param(
    [Parameter(Mandatory)][string]$WorkerDirectory,
    [Parameter(Mandatory)][string]$Bundle,
    [Parameter(Mandatory)][string]$Clip,
    [Parameter(Mandatory)][string]$Detector,
    [Parameter(Mandatory)][string]$Landmarks,
    [Parameter(Mandatory)][string]$Output,
    [int]$ShiftFrames = 0,
    [string]$Anchor = "none",
    [string]$ApprovedAnchorFile = "none",
    [int]$FrameWidth = 1280,
    [int]$FrameHeight = 720,
    [int]$MaxAdapterMiB = 11200
)
$ErrorActionPreference = 'Stop'
$worker = (Resolve-Path -LiteralPath $WorkerDirectory).Path
$bundlePath = (Resolve-Path -LiteralPath $Bundle).Path
$clipPath = (Resolve-Path -LiteralPath $Clip).Path
$detectorPath = (Resolve-Path -LiteralPath $Detector).Path
$landmarkPath = (Resolve-Path -LiteralPath $Landmarks).Path
$root = [IO.Path]::GetFullPath($Output)
if (Test-Path -LiteralPath $root) { throw "Use a new evidence directory: $root" }
$gpus = @(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)
if ($LASTEXITCODE -ne 0 -or $gpus.Count -ne 1) { throw 'The pilot requires one NVIDIA adapter.' }
$limit = [Math]::Min($MaxAdapterMiB, [int]$gpus[0].Trim() - 1024)
if ($limit -lt 8500) { throw 'Not enough adapter memory for the qualified temporal16 pilot.' }
$build = Join-Path $root 'build'
$run = Join-Path $root 'run'
New-Item -ItemType Directory -Path $build,$run | Out-Null
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'Program.cs') -Destination $build
$refs = Get-ChildItem -LiteralPath $worker -Filter '*.dll' | Where-Object {
    $_.Name -notlike 'onnxruntime*' -and $_.Name -ne 'Trackdub.InferenceWorker.dll'
} | ForEach-Object {
    '<Reference Include="' + $_.BaseName + '"><HintPath>' +
        [Security.SecurityElement]::Escape($_.FullName) + '</HintPath></Reference>'
}
$escapedWorker = [Security.SecurityElement]::Escape($worker)
$project = @"
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net11.0-windows10.0.19041.0</TargetFramework>
    <AssemblyName>Trackdub.InferenceWorker</AssemblyName>
    <ImplicitUsings>enable</ImplicitUsings><Nullable>enable</Nullable>
    <WindowsPackageType>None</WindowsPackageType>
  </PropertyGroup>
  <ItemGroup>
    <FrameworkReference Include="Microsoft.AspNetCore.App" />
    $($refs -join " ")
    <Content Include="$escapedWorker\onnxruntime*.dll" Link="%(Filename)%(Extension)" CopyToOutputDirectory="PreserveNewest" />
  </ItemGroup>
</Project>
"@
$projectPath = Join-Path $build 'pilot.csproj'
$project | Set-Content -LiteralPath $projectPath -Encoding utf8NoBOM
dotnet build $projectPath -c Release -m:1 -warnaserror
if ($LASTEXITCODE -ne 0) { throw 'Pilot build failed.' }
$dll = Join-Path $build 'bin\Release\net11.0-windows10.0.19041.0\Trackdub.InferenceWorker.dll'
$paths = @($dll, $bundlePath, $clipPath, $run, $detectorPath, $landmarkPath)
$anchorPath = if ($ApprovedAnchorFile -eq "none") { "none" } else { (Resolve-Path -LiteralPath $ApprovedAnchorFile).Path }
$arguments = @($paths | ForEach-Object { '"' + $_ + '"' }) + @([string]$ShiftFrames, $Anchor, [string]$FrameWidth, [string]$FrameHeight, ('"' + $anchorPath + '"'))
$launch = @{
    FilePath = (Get-Command dotnet.exe).Source
    ArgumentList = $arguments
    WorkingDirectory = $run
    WindowStyle = 'Hidden'
    PassThru = $true
    RedirectStandardOutput = (Join-Path $run 'stdout.log')
    RedirectStandardError = (Join-Path $run 'stderr.log')
}
$process = Start-Process @launch
$samples = [Collections.Generic.List[object]]::new()
$timer = [Diagnostics.Stopwatch]::StartNew()
try {
    while (!$process.HasExited) {
        $used = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim()
        if ($LASTEXITCODE -ne 0) { throw 'Adapter telemetry unavailable.' }
        $samples.Add([pscustomobject]@{elapsedSeconds=$timer.Elapsed.TotalSeconds;wholeAdapterMiB=$used})
        if ($used -gt $limit -or $timer.Elapsed.TotalSeconds -gt 240) { throw 'Pilot exceeded its bounded budget.' }
        Start-Sleep -Milliseconds 500
        $process.Refresh()
    }
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) { throw "Pilot failed with exit $($process.ExitCode); inspect stderr.log." }
    Get-Content -LiteralPath (Join-Path $run 'stdout.log')
} finally {
    if (!$process.HasExited) { $process.Kill(); $process.WaitForExit() }
    $samples | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $run 'adapter-memory.json')
    $process.Dispose()
}
