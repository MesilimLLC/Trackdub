param(
    [ValidateSet("win-x64", "win-arm64", "linux-x64", "linux-arm64", "both", "all")]
    [string]$Runtime = "win-x64",
    [string]$OutputRoot = "dist/benchmark-kit",
    [string]$Configuration = "Release",
    [string]$Version = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Project = Join-Path $RepoRoot "src\Trackdub.Benchmarks.DevHost\Trackdub.Benchmarks.DevHost.csproj"
$PackagesProps = Join-Path $RepoRoot "Directory.Packages.props"
$ManifestSrc = Join-Path $RepoRoot "src\Trackdub.Inference\Runtime\ModelManifest\bundled-models.manifest.json"
$FixtureSrc = Join-Path $RepoRoot "tests\Fixtures\cloud-poc\source.wav"

function Get-PackageVersion([string]$XmlPath, [string]$XPath) {
    $xml = [xml](Get-Content $XmlPath -Raw)
    $node = $xml.SelectSingleNode($XPath)
    if (-not $node) { throw "Could not resolve version for $XPath in $XmlPath" }
    if ($node.InnerText -and $node.Name -ne "PackageVersion") { return $node.InnerText.Trim() }
    if ($node.Version) { return $node.Version.Trim() }
    throw "Empty version for $XPath in $XmlPath"
}

function Get-GitRevision {
    try {
        $rev = (git -C $RepoRoot rev-parse HEAD 2>$null).Trim()
        if ($rev) { return $rev }
    } catch { }
    return "unknown"
}

function Get-NuGetGlobalPackagesRoot {
    $line = dotnet nuget locals global-packages --list
    if ($LASTEXITCODE -ne 0) { throw "Failed to query NuGet global-packages path." }
    return ($line -replace '^global-packages:\s*', '').Trim()
}

function Write-EvalManifest([string]$FixturesDir) {
    $manifest = @'
{
  "evalSetId": "cloud-poc-en-v1",
  "fixtures": [
    {
      "id": "clip-1",
      "audioPath": "source.wav",
      "sha256": "16352ac5560f521531351ab44febc794b9f937e73b10725b0306cf5c6addf5a7",
      "referenceTranscript": "The train leaves at noon. Please bring the blue bag. We will meet near the station.",
      "referenceTranslation": "El tren sale al mediodía. Por favor, trae la bolsa azul. Nos reuniremos cerca de la estación.",
      "targetLanguage": "es",
      "results": []
    }
  ]
}
'@
    Set-Content -Path (Join-Path $FixturesDir "eval-manifest.json") -Value $manifest -Encoding utf8
}

$GitRev = Get-GitRevision
$ShortSha = if ($GitRev.Length -ge 8) { $GitRev.Substring(0, 8) } else { $GitRev }
if ([string]::IsNullOrWhiteSpace($Version)) {
    $Version = "$(Get-Date -Format 'yyyyMMdd')-$ShortSha"
}
$DotNetSdk = (dotnet --version).Trim()
$OrtVersion = Get-PackageVersion $PackagesProps "//OnnxRuntimeVersion"
$GenAiVersion = Get-PackageVersion $PackagesProps "//PackageVersion[@Include='Microsoft.ML.OnnxRuntimeGenAI']"
$NuGetRoot = Get-NuGetGlobalPackagesRoot

# Step 1: Strictly validate dependencies against tracked packages.lock.json files BEFORE publishing.
Write-Host "Validating dependencies with locked-mode restore..."
dotnet restore $Project --locked-mode -m:1
if ($LASTEXITCODE -ne 0) {
    throw "Locked-mode restore failed with exit code $LASTEXITCODE. Update lockfiles intentionally before building kits."
}

$ReleasesDir = Join-Path $RepoRoot (Join-Path $OutputRoot "releases")
New-Item -ItemType Directory -Path $ReleasesDir -Force | Out-Null

function Publish-Kit([string]$Rid) {
    $outDir = Join-Path $RepoRoot (Join-Path $OutputRoot $Rid)
    if (Test-Path $outDir) {
        Remove-Item -Path $outDir -Recurse -Force
    }
    New-Item -ItemType Directory -Path $outDir -Force | Out-Null

    Write-Host "Publishing portable CPU benchmark kit v$Version for $Rid ($Configuration)..."
    dotnet publish $Project `
        --configuration $Configuration `
        --framework net11.0 `
        --runtime $Rid `
        --self-contained true `
        --output $outDir `
        -m:1 `
        /p:NuGetLockFilePath=obj/packages.$Rid.lock.json `
        /p:PublishTrimmed=false `
        /p:PublishReadyToRun=false `
        /p:DebugType=None `
        /p:DebugSymbols=false
    if ($LASTEXITCODE -ne 0) {
        throw "dotnet publish failed for $Rid with exit code $LASTEXITCODE"
    }

    # Ensure CPU ORT & base GenAI native libraries match the target RID, and strip GPU/foreign binaries.
    if ($Rid -like "linux-*") {
        $genAiLib = Join-Path $NuGetRoot "microsoft.ml.onnxruntimegenai\$GenAiVersion\runtimes\$Rid\native\libonnxruntime-genai.so"
        if (-not (Test-Path $genAiLib)) {
            throw "Expected GenAI native library not found at $genAiLib"
        }
        Copy-Item -Path $genAiLib -Destination (Join-Path $outDir "libonnxruntime-genai.so") -Force

        $ortLib = Join-Path $NuGetRoot "microsoft.ml.onnxruntime\$OrtVersion\runtimes\$Rid\native\libonnxruntime.so"
        if (-not (Test-Path $ortLib)) {
            throw "Expected CPU ORT native library not found at $ortLib"
        }
        Copy-Item -Path $ortLib -Destination (Join-Path $outDir "libonnxruntime.so") -Force

        Remove-Item -Path (Join-Path $outDir "*providers_cuda*"), (Join-Path $outDir "*providers_tensorrt*"), (Join-Path $outDir "*genai-cuda*"), (Join-Path $outDir "*.lib"), (Join-Path $outDir "*.dylib") -Force -ErrorAction SilentlyContinue
        foreach ($winNative in @("onnxruntime.dll", "onnxruntime-genai.dll", "onnxruntime_providers_shared.dll")) {
            Remove-Item -Path (Join-Path $outDir $winNative) -Force -ErrorAction SilentlyContinue
        }
    }
    elseif ($Rid -like "win-*") {
        $ortLib = Join-Path $NuGetRoot "microsoft.ml.onnxruntime\$OrtVersion\runtimes\$Rid\native\onnxruntime.dll"
        $genAiLib = Join-Path $NuGetRoot "microsoft.ml.onnxruntimegenai\$GenAiVersion\runtimes\$Rid\native\onnxruntime-genai.dll"
        if (Test-Path $ortLib) { Copy-Item -Path $ortLib -Destination (Join-Path $outDir "onnxruntime.dll") -Force }
        if (Test-Path $genAiLib) { Copy-Item -Path $genAiLib -Destination (Join-Path $outDir "onnxruntime-genai.dll") -Force }
        foreach ($required in @("onnxruntime.dll", "onnxruntime-genai.dll")) {
            if (-not (Test-Path (Join-Path $outDir $required))) {
                throw "Required native library missing for ${Rid}: $required"
            }
        }
        Remove-Item -Path (Join-Path $outDir "*providers_cuda*"), (Join-Path $outDir "*providers_tensorrt*"), (Join-Path $outDir "*genai-cuda*"), (Join-Path $outDir "*.lib"), (Join-Path $outDir "*.so"), (Join-Path $outDir "*.dylib") -Force -ErrorAction SilentlyContinue
    }

    # Ensure manifest sits in Runtime/ModelManifest/ for reliable discovery.
    $manifestDestDir = Join-Path $outDir "Runtime\ModelManifest"
    New-Item -ItemType Directory -Path $manifestDestDir -Force | Out-Null
    Copy-Item -Path $ManifestSrc -Destination (Join-Path $manifestDestDir "bundled-models.manifest.json") -Force

    # Bundle CC0 quick ASR fixture + eval manifest.
    $fixturesDir = Join-Path $outDir "fixtures"
    New-Item -ItemType Directory -Path $fixturesDir -Force | Out-Null
    Copy-Item -Path $FixtureSrc -Destination (Join-Path $fixturesDir "source.wav") -Force
    Write-EvalManifest -FixturesDir $fixturesDir

    # Bundle bootstrap runner scripts.
    Copy-Item -Path (Join-Path $PSScriptRoot "run-cpu-asr-benchmark.ps1") -Destination $outDir -Force
    Copy-Item -Path (Join-Path $PSScriptRoot "run-cpu-asr-benchmark.sh") -Destination $outDir -Force

    # Write exact build & runtime metadata.
    $metadata = [ordered]@{
        version               = $Version
        gitRevision           = $GitRev
        rid                   = $Rid
        configuration         = $Configuration
        dotnetSdkVersion      = $DotNetSdk
        onnxRuntimeVersion    = $OrtVersion
        onnxRuntimeGenAiVersion = $GenAiVersion
        builtAtUtc            = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    }
    $metadataJson = $metadata | ConvertTo-Json -Depth 3
    $metadataPath = Join-Path $outDir "build-metadata.json"
    Set-Content -Path $metadataPath -Value $metadataJson -Encoding utf8
    Copy-Item -Path $metadataPath -Destination (Join-Path $ReleasesDir "trackdub-benchmark-kit-$Version-$Rid.metadata.json") -Force

    # Package versioned archive.
    if ($Rid -like "win-*") {
        $archiveName = "trackdub-benchmark-kit-$Version-$Rid.zip"
        $archivePath = Join-Path $ReleasesDir $archiveName
        if (Test-Path $archivePath) { Remove-Item $archivePath -Force }
        Compress-Archive -Path (Join-Path $outDir "*") -DestinationPath $archivePath -CompressionLevel Optimal
    }
    else {
        $archiveName = "trackdub-benchmark-kit-$Version-$Rid.tar.gz"
        $archivePath = Join-Path $ReleasesDir $archiveName
        if (Test-Path $archivePath) { Remove-Item $archivePath -Force }
        tar -czf $archivePath -C $outDir .
        if ($LASTEXITCODE -ne 0) {
            throw "tar failed for $Rid with exit code $LASTEXITCODE"
        }
    }

    Write-Host "Kit ready: $outDir -> $archivePath"
}

$targets = switch ($Runtime) {
    "both" { @("win-x64", "linux-x64") }
    "all"  { @("win-x64", "win-arm64", "linux-x64", "linux-arm64") }
    default { @($Runtime) }
}

foreach ($rid in $targets) {
    Publish-Kit -Rid $rid
}

# Generate SHA256SUMS.txt covering all release artifacts in releases/.
$sumsPath = Join-Path $ReleasesDir "SHA256SUMS.txt"
$lines = Get-ChildItem -Path $ReleasesDir -File |
    Where-Object { $_.Name -ne "SHA256SUMS.txt" } |
    Sort-Object Name |
    ForEach-Object {
        $hash = (Get-FileHash -Path $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        "$hash  $($_.Name)"
    }
Set-Content -Path $sumsPath -Value ($lines -join "`n") -Encoding ascii
Write-Host "Checksums written: $sumsPath"
