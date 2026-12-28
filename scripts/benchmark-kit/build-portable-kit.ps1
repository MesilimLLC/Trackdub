param(
    [ValidateSet("win-x64", "win-arm64", "linux-x64", "linux-arm64", "both", "all")]
    [string]$Runtime = "win-x64",
    [ValidateSet("cpu", "winml", "cuda")]
    [string]$Flavor = "cpu",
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

# Validate the OpenVINO pack root early: when configured, it must contain at
# least one supported RID directory (linux-x64 or win-x64). A missing or
# unrecognized root would otherwise silently publish kits without the worker.
if ($env:TRACKDUB_OPENVINO_PACK_ROOT) {
    $packRoot = $env:TRACKDUB_OPENVINO_PACK_ROOT
    $hasLinuxPack = Test-Path -LiteralPath (Join-Path $packRoot "linux-x64") -PathType Container
    $hasWinPack = Test-Path -LiteralPath (Join-Path $packRoot "win-x64") -PathType Container
    if (-not $hasLinuxPack -and -not $hasWinPack) {
        throw "TRACKDUB_OPENVINO_PACK_ROOT='$packRoot' does not contain a linux-x64 or win-x64 pack directory."
    }
}

function Publish-Kit([string]$Rid) {
    $flavorSuffix = if ($Flavor -eq "cpu") { "" } else { "-$Flavor" }
    $tfm = if ($Flavor -eq "winml") { "net11.0-windows10.0.19041.0" } else { "net11.0" }
    $outDir = Join-Path $RepoRoot (Join-Path $OutputRoot "$Rid$flavorSuffix")
    if (Test-Path $outDir) {
        Remove-Item -Path $outDir -Recurse -Force
    }
    New-Item -ItemType Directory -Path $outDir -Force | Out-Null

    Write-Host "Publishing portable $Flavor benchmark kit v$Version for $Rid ($Configuration, $tfm)..."
    dotnet publish $Project `
        --configuration $Configuration `
        --framework $tfm `
        --runtime $Rid `
        --self-contained true `
        --output $outDir `
        -m:1 `
        /p:NuGetLockFilePath=obj/packages.$Rid$flavorSuffix.lock.json `
        /p:PublishTrimmed=false `
        /p:PublishReadyToRun=false `
        /p:DebugType=None `
        /p:DebugSymbols=false
    if ($LASTEXITCODE -ne 0) {
        throw "dotnet publish failed for $Rid ($Flavor) with exit code $LASTEXITCODE"
    }

    # Apply flavor-specific native runtime layout and strip unrelated/foreign binaries.
    if ($Flavor -eq "cuda") {
        $genAiCudaVer = Get-PackageVersion $PackagesProps "//OnnxRuntimeGenAiCudaVersion"
        if ($Rid -like "win-*") {
            $gpuPkgDir = Join-Path $NuGetRoot "microsoft.ml.onnxruntime.gpu.windows\$OrtVersion\runtimes\$Rid\native"
            $genAiPkgDir = Join-Path $NuGetRoot "microsoft.ml.onnxruntimegenai\$GenAiVersion\runtimes\$Rid\native"
            $genAiCudaPkgDir = Join-Path $NuGetRoot "microsoft.ml.onnxruntimegenai.cuda\$genAiCudaVer\runtimes\$Rid\native"
            foreach ($f in @("onnxruntime.dll", "onnxruntime_providers_cuda.dll", "onnxruntime_providers_shared.dll")) {
                $src = Join-Path $gpuPkgDir $f
                if (-not (Test-Path $src)) { throw "Required CUDA ORT native missing: $src" }
                Copy-Item -Path $src -Destination (Join-Path $outDir $f) -Force
            }
            if (Test-Path (Join-Path $genAiCudaPkgDir "onnxruntime-genai.dll")) {
                Copy-Item -Path (Join-Path $genAiCudaPkgDir "onnxruntime-genai.dll") -Destination (Join-Path $outDir "onnxruntime-genai.dll") -Force
            }
            elseif (Test-Path (Join-Path $genAiPkgDir "onnxruntime-genai.dll")) {
                Copy-Item -Path (Join-Path $genAiPkgDir "onnxruntime-genai.dll") -Destination (Join-Path $outDir "onnxruntime-genai.dll") -Force
            }
            if (Test-Path (Join-Path $genAiCudaPkgDir "onnxruntime-genai-cuda.dll")) {
                Copy-Item -Path (Join-Path $genAiCudaPkgDir "onnxruntime-genai-cuda.dll") -Destination (Join-Path $outDir "onnxruntime-genai-cuda.dll") -Force
            }
            Remove-Item -Path (Join-Path $outDir "*.lib"), (Join-Path $outDir "*.so"), (Join-Path $outDir "*.dylib") -Force -ErrorAction SilentlyContinue
        }
        elseif ($Rid -like "linux-*") {
            $gpuPkgDir = Join-Path $NuGetRoot "microsoft.ml.onnxruntime.gpu.linux\$OrtVersion\runtimes\$Rid\native"
            $genAiPkgDir = Join-Path $NuGetRoot "microsoft.ml.onnxruntimegenai\$GenAiVersion\runtimes\$Rid\native"
            $genAiCudaPkgDir = Join-Path $NuGetRoot "microsoft.ml.onnxruntimegenai.cuda\$genAiCudaVer\runtimes\$Rid\native"
            foreach ($f in @("libonnxruntime.so", "libonnxruntime_providers_cuda.so", "libonnxruntime_providers_shared.so")) {
                $src = Join-Path $gpuPkgDir $f
                if (-not (Test-Path $src)) { throw "Required CUDA ORT native missing: $src" }
                Copy-Item -Path $src -Destination (Join-Path $outDir $f) -Force
            }
            if (Test-Path (Join-Path $genAiCudaPkgDir "libonnxruntime-genai.so")) {
                Copy-Item -Path (Join-Path $genAiCudaPkgDir "libonnxruntime-genai.so") -Destination (Join-Path $outDir "libonnxruntime-genai.so") -Force
            }
            elseif (Test-Path (Join-Path $genAiPkgDir "libonnxruntime-genai.so")) {
                Copy-Item -Path (Join-Path $genAiPkgDir "libonnxruntime-genai.so") -Destination (Join-Path $outDir "libonnxruntime-genai.so") -Force
            }
            if (Test-Path (Join-Path $genAiCudaPkgDir "libonnxruntime-genai-cuda.so")) {
                Copy-Item -Path (Join-Path $genAiCudaPkgDir "libonnxruntime-genai-cuda.so") -Destination (Join-Path $outDir "libonnxruntime-genai-cuda.so") -Force
            }
            Remove-Item -Path (Join-Path $outDir "*.lib"), (Join-Path $outDir "*.dylib") -Force -ErrorAction SilentlyContinue
            foreach ($winNative in @("onnxruntime.dll", "onnxruntime-genai.dll", "onnxruntime_providers_shared.dll")) {
                Remove-Item -Path (Join-Path $outDir $winNative) -Force -ErrorAction SilentlyContinue
            }
        }
    }
    elseif ($Flavor -eq "cpu") {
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

    # Bundle bootstrap runner and central evidence scripts.
    foreach ($scriptName in @(
        "run-cpu-asr-benchmark.ps1",
        "run-cpu-asr-benchmark.sh",
        "upload-evidence-run.ps1",
        "upload-evidence-run.sh",
        "rebuild-matrix-from-storage.ps1",
        "rebuild-matrix-from-storage.sh"
    )) {
        Copy-Item -Path (Join-Path $PSScriptRoot $scriptName) -Destination $outDir -Force
    }

    $openVinoWorkerBundled = $false
    if ($env:TRACKDUB_OPENVINO_PACK_ROOT -and $Rid -in @("win-x64", "linux-x64")) {
        $pack = Join-Path $env:TRACKDUB_OPENVINO_PACK_ROOT $Rid
        $workerName = if ($Rid -eq "win-x64") { "trackdub-openvino-worker.exe" } else { "trackdub-openvino-worker" }
        if (Test-Path -LiteralPath $pack -PathType Container) {
            if (-not (Test-Path -LiteralPath (Join-Path $pack $workerName) -PathType Leaf)) {
                throw "Missing OpenVINO worker in $pack"
            }
            $destination = Join-Path $outDir "runtimes/$Rid/native/openvino"
            New-Item -ItemType Directory -Path $destination -Force | Out-Null
            Get-ChildItem -LiteralPath $pack -Force | Copy-Item -Destination $destination -Recurse -Force
            $openVinoWorkerBundled = $true
        }
    }

    # Write exact build & runtime metadata.
    $metadata = [ordered]@{
        version                 = $Version
        gitRevision             = $GitRev
        rid                     = $Rid
        flavor                  = $Flavor
        targetFramework         = $tfm
        configuration           = $Configuration
        dotnetSdkVersion        = $DotNetSdk
        onnxRuntimeVersion      = $OrtVersion
        onnxRuntimeGenAiVersion = $GenAiVersion
        openVinoWorkerBundled   = $openVinoWorkerBundled
        builtAtUtc              = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    }
    $metadataJson = $metadata | ConvertTo-Json -Depth 3
    $metadataPath = Join-Path $outDir "build-metadata.json"
    Set-Content -Path $metadataPath -Value $metadataJson -Encoding utf8
    Copy-Item -Path $metadataPath -Destination (Join-Path $ReleasesDir "trackdub-benchmark-kit-$Version-$Rid$flavorSuffix.metadata.json") -Force

    # Package versioned archive.
    if ($Rid -like "win-*") {
        $archiveName = "trackdub-benchmark-kit-$Version-$Rid$flavorSuffix.zip"
        $archivePath = Join-Path $ReleasesDir $archiveName
        if (Test-Path $archivePath) { Remove-Item $archivePath -Force }
        Compress-Archive -Path (Join-Path $outDir "*") -DestinationPath $archivePath -CompressionLevel Optimal
    }
    else {
        $archiveName = "trackdub-benchmark-kit-$Version-$Rid$flavorSuffix.tar.gz"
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
