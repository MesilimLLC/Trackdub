# Shared helpers for Trackdub's offline winml-cli developer toolchain.
# Dot-source this file from tools/winml/*.ps1.

. (Join-Path $PSScriptRoot '..\olive\TrtRtxOliveCommon.ps1')

function Resolve-WinmlVenvPath {
    if ($env:TRACKDUB_WINML_VENV) { return $env:TRACKDUB_WINML_VENV }
    if (-not [OperatingSystem]::IsWindows() -or [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        throw 'The WinML CLI default environment requires Windows and LOCALAPPDATA. Set TRACKDUB_WINML_VENV to an existing environment if one is available.'
    }
    return Join-Path $env:LOCALAPPDATA 'Trackdub\tools\winml-cli-env'
}

function Get-WinmlPythonPath {
    param([string] $VenvPath = (Resolve-WinmlVenvPath))
    return Join-Path $VenvPath 'Scripts\python.exe'
}

function Get-WinmlExecutablePath {
    param([string] $VenvPath = (Resolve-WinmlVenvPath))
    return Join-Path $VenvPath 'Scripts\winml.exe'
}

function Test-WinmlEnvironmentReady {
    param([Parameter(Mandatory)] [string] $VenvPath)
    return (Test-Path -LiteralPath (Get-WinmlExecutablePath -VenvPath $VenvPath) -PathType Leaf) -and
        (Test-Path -LiteralPath (Get-WinmlPythonPath -VenvPath $VenvPath) -PathType Leaf)
}

function Ensure-WinmlEnvironment {
    param([string] $VenvPath = (Resolve-WinmlVenvPath))

    $winmlExe = Get-WinmlExecutablePath -VenvPath $VenvPath
    if (Test-WinmlEnvironmentReady -VenvPath $VenvPath) {
        return $winmlExe
    }

    # Redirect child stdout to the host: any pipeline output from the bootstrap would
    # otherwise become part of this function's return value, and callers assigning
    # `$winmlExe = Ensure-WinmlEnvironment` would receive Object[] instead of a path.
    & pwsh -NoProfile -File (Join-Path $PSScriptRoot 'Bootstrap-WinmlCliVenv.ps1') | Out-Host
    if ($LASTEXITCODE -ne 0 -or -not (Test-WinmlEnvironmentReady -VenvPath $VenvPath)) {
        throw "Failed to bootstrap winml-cli at $VenvPath."
    }

    return $winmlExe
}

function Resolve-TrackdubModelCacheFolder {
    param(
        [Parameter(Mandatory)] [string] $ModelCacheRoot,
        [Parameter(Mandatory)] [string] $ModelId
    )

    $path = $ModelCacheRoot
    foreach ($seg in ($ModelId -split '/' | Where-Object { $_ })) {
        $path = Join-Path $path $seg
    }
    return $path
}

function Get-OptionalProp {
    param([object] $Obj, [string] $Name)
    if ($null -eq $Obj) { return $null }
    $prop = $Obj.PSObject.Properties[$Name]
    if ($null -eq $prop) { return $null }
    return $prop.Value
}

function Get-ManifestOnnxComponents {
    param([Parameter(Mandatory)] [object] $ManifestEntry)

    $candidates = [System.Collections.Generic.List[string]]::new()
    $olive = Get-OptionalProp -Obj (Get-OptionalProp -Obj $ManifestEntry -Name 'optimization') -Name 'olive'
    $oliveComps = Get-OptionalProp -Obj $olive -Name 'components'
    if ($oliveComps) { $candidates.AddRange([string[]]@($oliveComps)) }

    $bench = Get-OptionalProp -Obj $ManifestEntry -Name 'benchmark_entry'
    if ($bench) { $candidates.Add([string]$bench) }

    $downloads = Get-OptionalProp -Obj $ManifestEntry -Name 'download_files'
    if ($downloads) { $candidates.AddRange([string[]]@($downloads)) }

    $seen = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    $result = [System.Collections.Generic.List[string]]::new()
    foreach ($c in $candidates) {
        if ($c -like '*.onnx' -and $seen.Add($c)) { $result.Add($c) }
    }
    return @($result)
}

function Get-TrackdubNonGenerativeModels {
    param(
        [Parameter(Mandatory)] [string] $RepoRoot,
        [ValidateSet('Wave1', 'Wave2', 'All')]
        [string] $Wave = 'All',
        [string[]] $ModelIdFilter
    )

    $waveMap = @{
        'InsightFace/scrfd-500m'                        = 'Wave1'
        'InsightFace/2d106det'                          = 'Wave1'
        'onnx-community/silero-vad'                     = 'Wave1'
        'cgus/diar_streaming_sortformer_4spk-v2.1-onnx' = 'Wave1'
        'csukuangfj/sherpa-onnx-spleeter-2stems'        = 'Wave2'
        'Rikorose/DeepFilterNet3'                       = 'Wave2'
        'tonythethompson/sepformer-whamr16k-onnx'       = 'Wave2'
        'wav2vec2-lv60-espeak-cv-ft-onnx'               = 'Wave2'
    }

    $manifestPath = Join-Path $RepoRoot 'src\Trackdub.Inference\Runtime\ModelManifest\bundled-models.manifest.json'
    if (-not (Test-Path -LiteralPath $manifestPath)) { throw "Bundled manifest not found: $manifestPath" }

    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    $cacheRoot = Resolve-TrackdubModelCacheRoot
    $hasFilter = ($ModelIdFilter -and $ModelIdFilter.Count -gt 0)

    return @($manifest.models | Where-Object {
        $w = $waveMap[$_.model_id]
        $w -and ($Wave -eq 'All' -or $w -eq $Wave) -and (-not $hasFilter -or $_.model_id -in $ModelIdFilter)
    } | ForEach-Object {
        [pscustomobject]@{
            model_id                = $_.model_id
            wave                    = $waveMap[$_.model_id]
            task                    = $_.task
            engine_family           = $_.engine_family
            commercial_use_verified = [bool]$_.commercial_use_verified
            license                 = $_.license
            benchmark_entry         = $_.benchmark_entry
            components              = (Get-ManifestOnnxComponents -ManifestEntry $_)
            cache_dir               = (Resolve-TrackdubModelCacheFolder -ModelCacheRoot $cacheRoot -ModelId $_.model_id)
            manifest_entry          = $_
        }
    })
}

function Test-HasEpContextNode {
    param(
        [Parameter(Mandatory)] [string] $ArtifactDir,
        [string] $PythonExe
    )

    if (-not $PythonExe -or -not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
        throw 'ONNX portability could not be verified: provide the WinML Python executable.'
    }

    $probe = @'
import sys, pathlib
try:
    import onnx
except ImportError:
    print("the onnx Python package is required", file=sys.stderr)
    sys.exit(3)
for p in pathlib.Path(sys.argv[1]).rglob("*.onnx"):
    m = onnx.load(str(p), load_external_data=False)
    for n in m.graph.node:
        if n.op_type == "EPContext":
            print(f"EPContext node found in {p.name}")
            sys.exit(2)
'@
    $out = & $PythonExe -c $probe $ArtifactDir 2>&1
    $probeExitCode = $LASTEXITCODE
    if ($probeExitCode -eq 2) { return "$out" }
    if ($probeExitCode -ne 0) {
        throw "ONNX portability could not be verified (probe exit code $probeExitCode): $out"
    }
    return $null
}

function Test-IsPortableOnnxArtifact {
    param(
        [Parameter(Mandatory)] [string] $ArtifactDir,
        [string] $PythonExe
    )

    if (-not (Test-Path -LiteralPath $ArtifactDir -PathType Container)) {
        return [pscustomobject]@{ is_portable = $false; reason = "Artifact directory does not exist: $ArtifactDir" }
    }

    $binFiles = @(Get-ChildItem -LiteralPath $ArtifactDir -Recurse -File -Filter '*.bin' -ErrorAction SilentlyContinue)
    if ($binFiles.Count -gt 0) {
        $names = ($binFiles | ForEach-Object { $_.Name }) -join ', '
        return [pscustomobject]@{
            is_portable = $false
            reason      = "Found EP-context binary file(s) ($names); EP-compiled contexts are device/driver-specific and must not be uploaded to Hugging Face."
        }
    }

    $onnxFiles = @(Get-ChildItem -LiteralPath $ArtifactDir -Recurse -File -Filter '*.onnx' -ErrorAction SilentlyContinue)
    if ($onnxFiles.Count -eq 0) {
        return [pscustomobject]@{ is_portable = $false; reason = "No .onnx files found under $ArtifactDir." }
    }

    return Get-OnnxGraphPortability -ArtifactDir $ArtifactDir -PythonExe $PythonExe
}

function Get-OnnxGraphPortability {
    param(
        [Parameter(Mandatory)] [string] $ArtifactDir,
        [string] $PythonExe
    )

    try {
        $epContextHit = Test-HasEpContextNode -ArtifactDir $ArtifactDir -PythonExe $PythonExe
    }
    catch {
        return [pscustomobject]@{ is_portable = $false; reason = $_.Exception.Message }
    }
    if ($epContextHit) {
        return [pscustomobject]@{
            is_portable = $false
            reason      = "ONNX graph contains EPContext nodes ($epContextHit); EP-compiled graphs must not be uploaded to Hugging Face."
        }
    }

    return [pscustomobject]@{ is_portable = $true; reason = 'Portable ONNX artifact verified.' }
}
