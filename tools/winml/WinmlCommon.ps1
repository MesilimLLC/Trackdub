# Shared helpers for Trackdub's offline winml-cli developer toolchain.
# Dot-source this file from tools/winml/*.ps1.

. (Join-Path $PSScriptRoot '..\olive\TrtRtxOliveCommon.ps1')

function Resolve-WinmlVenvPath {
    # Resolve once against PowerShell's location so every consumer (guard, delete, bootstrap
    # child) sees the same absolute directory regardless of the process working directory.
    if ($env:TRACKDUB_WINML_VENV) {
        return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($env:TRACKDUB_WINML_VENV)
    }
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

function Get-WinmlDefaultPythonSpec {
    # Host architecture, not process architecture: under x64 PowerShell on ARM64 Windows an
    # emulated x64 Python cannot load ARM64 EP DLLs such as QNN.
    $osArch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
    if ($osArch -eq 'Arm64') { return 'cpython-3.11-windows-arm64-none' }
    return 'cpython-3.11-windows-x86_64-none'
}

function Assert-WinmlVenvDeletable {
    param([Parameter(Mandatory)] [string] $VenvPath)
    # TRACKDUB_WINML_VENV is user-controlled; -Force must never recursively delete a
    # drive root or a folder that is not a Python venv.
    $full = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($VenvPath)
    if ($full.TrimEnd('\', '/') -eq [IO.Path]::GetPathRoot($full).TrimEnd('\', '/')) {
        throw "Refusing to delete '$VenvPath': it is a drive root."
    }
    if (-not (Test-Path -LiteralPath (Join-Path $full 'pyvenv.cfg') -PathType Leaf)) {
        throw "Refusing to delete '$VenvPath': it does not look like a Python venv (pyvenv.cfg missing)."
    }
}

function Get-WinmlBootstrapMarkerPath {
    param([Parameter(Mandatory)] [string] $VenvPath)
    return Join-Path $VenvPath 'trackdub-bootstrap.json'
}

function ConvertTo-WinmlArchToken {
    param([string] $Value)
    # Accepts a bare machine name or a sysconfig platform tag (win-amd64, win32, linux-aarch64).
    $token = $Value.ToLowerInvariant()
    if ($token -eq 'win32') { return 'x86' }
    switch -Regex ($token.Split('-')[-1]) {
        '^(arm64|aarch64)$' { return 'arm64' }
        '^(x86_64|amd64|x64)$' { return 'x64' }
        '^(x86|i386|i686)$' { return 'x86' }
    }
    return $null
}

function Get-WinmlSpecArchitecture {
    param([string] $Spec)
    # Only an explicit architecture in the spec is enforced; an arch-less spec such as
    # "3.11" lets uv pick the host interpreter.
    if ($Spec -match '(?i)(?:^|-)(arm64|aarch64|x86_64|amd64|x64|x86|i386|i686)(?:-|$)') {
        return ConvertTo-WinmlArchToken -Value $Matches[1].ToLowerInvariant()
    }
    return $null
}

function Invoke-WinmlPythonProbe {
    # sysconfig reports the interpreter build; platform.machine() would echo the parent
    # process's PROCESSOR_ARCHITECTURE, which differs under emulation.
    param([Parameter(Mandatory)] [string] $PythonExe, [int] $TimeoutMs = 30000)

    $psi = [System.Diagnostics.ProcessStartInfo]::new($PythonExe)
    foreach ($arg in @('-I', '-c', "import sys, sysconfig; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} {sysconfig.get_platform().lower()}')")) {
        $psi.ArgumentList.Add($arg)
    }
    $psi.RedirectStandardOutput = $true
    $psi.UseShellExecute = $false
    $process = [System.Diagnostics.Process]::Start($psi)
    try {
        $stdout = $process.StandardOutput.ReadToEndAsync()
        if (-not $process.WaitForExit($TimeoutMs)) {
            $process.Kill($true)
            Write-Warning "Python at $PythonExe did not answer the version probe within $($TimeoutMs / 1000)s."
            return $null
        }
        if ($process.ExitCode -ne 0) { return $null }
        return $stdout.GetAwaiter().GetResult().Trim()
    }
    finally { $process.Dispose() }
}

function Get-WinmlSpecVersion {
    param([string] $Spec)
    # A path is not a version request, even if a directory name contains a version.
    if ($Spec -match '^(?i:(?:cpython|pypy|python)[-@]?)?(3\.\d+(?:\.\d+)?)(?:-|$)') { return $Matches[1] }
    return ''
}

function Test-WinmlPythonVersion {
    param([string] $Actual, [string] $Requested)
    # A legacy major.minor marker permits its patch releases; a new full version is exact.
    return -not $Requested -or $Actual -eq $Requested -or $Actual.StartsWith("$Requested.", [StringComparison]::Ordinal)
}

function Test-WinmlPythonMatchesSpec {
    param([Parameter(Mandatory)] [string] $PythonExe, [Parameter(Mandatory)] [string] $Spec)

    $existing = Get-WinmlPythonIdentity -PythonExe $PythonExe
    if ($null -eq $existing) { return $false }
    # A spec that names no architecture (a legacy marker's "3.11", or "cpython@3.11") means the
    # host-native default, so a replayed spec can never accept a foreign-architecture Python.
    $wantedArch = Get-WinmlSpecArchitecture -Spec $Spec
    if (-not $wantedArch) { $wantedArch = Get-WinmlSpecArchitecture -Spec (Get-WinmlDefaultPythonSpec) }
    if ($wantedArch -ne $existing.arch) { return $false }
    return Test-WinmlPythonVersion -Actual $existing.version -Requested (Get-WinmlSpecVersion -Spec $Spec)
}

function ConvertTo-WinmlPythonSpec {
    param([Parameter(Mandatory)] [string] $Spec)
    # uv accepts a relative interpreter path; record it absolute (resolved against PowerShell's
    # location) so the marker stays valid and replayable from any working directory.
    $looksLikePath = $Spec -match '[\\/]' -or $Spec -match '(?i)\.exe$'
    if (-not $looksLikePath -or [IO.Path]::IsPathFullyQualified($Spec)) { return $Spec }
    return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Spec)
}

function Test-WinmlPythonSpecValid {
    param([object] $Spec)
    # The uv request forms Bootstrap records: a version (3.11, cpython@3.11, cpython-3.11), the
    # full triple (cpython-3.11-windows-x86_64-none), or an interpreter path. Anything else
    # (3.11-garbage) is malformed and must not be replayed as a host-native default.
    if ($Spec -isnot [string] -or [string]::IsNullOrWhiteSpace($Spec)) { return $false }
    if ([IO.Path]::IsPathFullyQualified($Spec)) { return $true }
    $version = '(?:(?:cpython|pypy|python)[-@]?)?3\.\d+(?:\.\d+)?'
    $triple = '-(?:windows|linux|macos)-(?:x86_64|amd64|x86|i686|arm64|aarch64)-(?:none|gnu|musl|msvc)'
    return $Spec -match "(?i)^$version(?:$triple)?$"
}

function Test-WinmlMarkerComplete {
    param([System.Collections.IDictionary] $Marker)
    return $null -ne $Marker -and $Marker['complete'] -eq $true -and
        [bool]$Marker['python_version'] -and [bool]$Marker['python_arch']
}

function Test-WinmlPythonMatchesMarker {
    param([Parameter(Mandatory)] [string] $PythonExe, [Parameter(Mandatory)] [System.Collections.IDictionary] $Marker)
    # Bootstrap records the interpreter it actually resolved, so validation is exact even for
    # spec forms that name no version or architecture.
    $version = [string]$Marker['python_version']
    $arch = [string]$Marker['python_arch']
    if (-not $version -or -not $arch) {
        return Test-WinmlPythonMatchesSpec -PythonExe $PythonExe -Spec ([string]$Marker['python_spec'])
    }
    $existing = Get-WinmlPythonIdentity -PythonExe $PythonExe
    return $null -ne $existing -and $existing.arch -eq $arch -and
        (Test-WinmlPythonVersion -Actual $existing.version -Requested $version) -and
        (Test-WinmlPythonVersion -Actual $existing.version -Requested (Get-WinmlSpecVersion -Spec $Marker['python_spec']))
}

function Get-WinmlPythonIdentity {
    param([Parameter(Mandatory)] [string] $PythonExe)
    if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) { return $null }
    $probe = Invoke-WinmlPythonProbe -PythonExe $PythonExe
    if (-not $probe) { return $null }
    $version, $machine = $probe -split ' ', 2
    return [pscustomobject]@{ version = $version; arch = (ConvertTo-WinmlArchToken -Value $machine) }
}

function Read-WinmlBootstrapMarker {
    param([Parameter(Mandatory)] [string] $VenvPath)
    $marker = Get-WinmlBootstrapMarkerPath -VenvPath $VenvPath
    if (-not (Test-Path -LiteralPath $marker -PathType Leaf)) { return $null }
    try { $data = Get-Content -LiteralPath $marker -Raw | ConvertFrom-Json -AsHashtable }
    catch { $data = $null }
    # A marker that exists but cannot be trusted must not be repaired with the defaults: that
    # could silently replace a source-built winml-cli or accept a foreign interpreter.
    if ($data -isnot [System.Collections.IDictionary] -or -not (Test-WinmlPythonSpecValid -Spec $data['python_spec'])) {
        throw "The winml-cli bootstrap marker at $marker is unreadable or records an invalid PythonSpec. Rerun tools/winml/Bootstrap-WinmlCliVenv.ps1 -Force with the intended -PythonSpec (and -WinmlCliSource/-WinmlCliRef for a source build)."
    }
    return $data
}

function Get-WinmlBootstrapArguments {
    param([System.Collections.IDictionary] $Marker)
    # Replays how the environment was created, so a repair reinstalls the same interpreter
    # and package source instead of the PyPI defaults.
    $arguments = [System.Collections.Generic.List[string]]::new()
    if ($null -eq $Marker) { return $arguments }
    $map = [ordered]@{
        python_spec = '-PythonSpec'; winml_cli_version = '-WinmlCliVersion'
        winml_cli_source = '-WinmlCliSource'; winml_cli_ref = '-WinmlCliRef'
    }
    foreach ($key in $map.Keys) {
        if ($Marker[$key]) { $arguments.Add($map[$key]); $arguments.Add([string]$Marker[$key]) }
    }
    return $arguments
}

function Test-WinmlEnvironmentReady {
    param([Parameter(Mandatory)] [string] $VenvPath)
    return (Test-Path -LiteralPath (Get-WinmlExecutablePath -VenvPath $VenvPath) -PathType Leaf) -and
        (Test-Path -LiteralPath (Get-WinmlPythonPath -VenvPath $VenvPath) -PathType Leaf)
}

function Ensure-WinmlEnvironment {
    param([string] $VenvPath = (Resolve-WinmlVenvPath))

    $winmlExe = Get-WinmlExecutablePath -VenvPath $VenvPath
    $marker = Read-WinmlBootstrapMarker -VenvPath $VenvPath
    if ((Test-WinmlEnvironmentReady -VenvPath $VenvPath) -and (Test-WinmlMarkerComplete -Marker $marker)) {
        if (-not (Test-WinmlPythonMatchesMarker -PythonExe (Get-WinmlPythonPath -VenvPath $VenvPath) -Marker $marker)) {
            throw "The winml-cli environment at $VenvPath is no longer the recorded Python $($marker['python_version']) ($($marker['python_arch'])). Rerun tools/winml/Bootstrap-WinmlCliVenv.ps1 -Force."
        }
        return $winmlExe
    }

    # Redirect child stdout to the host: any pipeline output from the bootstrap would
    # otherwise become part of this function's return value, and callers assigning
    # `$winmlExe = Ensure-WinmlEnvironment` would receive Object[] instead of a path.
    # The bootstrap resolves its venv from TRACKDUB_WINML_VENV, so point it at this one.
    $previousVenv = $env:TRACKDUB_WINML_VENV
    $env:TRACKDUB_WINML_VENV = $VenvPath
    # An unfinished, legacy or missing marker is repaired by replaying what was requested, so
    # validation always ends on a recorded interpreter identity and a failed source build is
    # retried from its source rather than replaced by the PyPI default.
    $bootstrapArgs = Get-WinmlBootstrapArguments -Marker $marker
    try { & pwsh -NoProfile -File (Join-Path $PSScriptRoot 'Bootstrap-WinmlCliVenv.ps1') @bootstrapArgs | Out-Host }
    finally { $env:TRACKDUB_WINML_VENV = $previousVenv }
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

function Test-WinmlPortableMode {
    # Same accepted values as TrackdubStoragePathResolver.IsPortableRequested.
    return $env:TRACKDUB_PORTABLE -in @('1', 'true', 'yes')
}

function ConvertTo-WinmlStoragePath {
    param([string] $Path)
    if ([string]::IsNullOrWhiteSpace($Path)) { return $null }
    return [IO.Path]::GetFullPath([Environment]::ExpandEnvironmentVariables($Path))
}

function Test-WinmlStorageConfigHasRoot {
    param([System.Collections.IDictionary] $Config)
    foreach ($key in 'userDataRoot', 'userCacheRoot', 'sharedAssetRoot') {
        if (-not [string]::IsNullOrWhiteSpace([string]$Config[$key])) { return $true }
    }
    # Like StorageConfig.HasAnyRoot, a portable flag counts only as a real Boolean.
    return $Config['isPortable'] -is [bool] -or $Config['portable'] -is [bool]
}

function Read-WinmlStorageConfig {
    # Mirrors ReadStorageConfig: the first readable storage.json with any root (including only
    # a cache root or a portable flag) wins, even when it names no userDataRoot.
    foreach ($configPath in @(
            (Join-Path $env:LOCALAPPDATA 'Trackdub\storage.json'),
            (Join-Path $env:ProgramData 'Trackdub\storage.json'))) {
        if (-not (Test-Path -LiteralPath $configPath -PathType Leaf)) { continue }
        try { $config = Get-Content -Raw -LiteralPath $configPath | ConvertFrom-Json -AsHashtable } catch { continue }
        if ($config -is [System.Collections.IDictionary] -and (Test-WinmlStorageConfigHasRoot -Config $config)) {
            return $config
        }
    }
    return $null
}

function Test-WinmlEnvironmentRootOverride {
    foreach ($name in 'TRACKDUB_DATA_ROOT', 'TRACKDUB_CACHE_ROOT', 'TRACKDUB_SHARED_ASSET_ROOT') {
        if (-not [string]::IsNullOrWhiteSpace([Environment]::GetEnvironmentVariable($name))) { return $true }
    }
    return $false
}

function Find-WinmlPortableDataRoot {
    # The portable app keeps its data in portable-data beside its executable (marked by that
    # folder or Trackdub.portable), so a running portable DubBench or Trackdub tool reveals it.
    foreach ($process in @(Get-Process -Name 'DubBench', 'Trackdub*' -ErrorAction SilentlyContinue)) {
        $appDirectory = if ($process.Path) { Split-Path -Parent $process.Path }
        if (-not $appDirectory) { continue }
        $dataRoot = Join-Path $appDirectory 'portable-data'
        if ((Test-Path -LiteralPath $dataRoot -PathType Container) -or (Test-Path -LiteralPath (Join-Path $appDirectory 'Trackdub.portable'))) {
            return $dataRoot
        }
    }
    return $null
}

function Resolve-WinmlPortableDataRoot {
    $configured = ConvertTo-WinmlStoragePath -Path $env:TRACKDUB_PORTABLE_DATA_ROOT
    if ($configured) { return $configured }
    $found = Find-WinmlPortableDataRoot
    if ($found) {
        Write-Host "Portable mode: using the running portable app's data folder $found."
        return $found
    }
    Write-Warning ("TRACKDUB_PORTABLE is set, but the portable app's data folder was not found, so the normal Trackdub storage location is used. " +
        "To use the portable app's models, start the portable app and rerun, or point this session at it: " +
        "`$env:TRACKDUB_PORTABLE_DATA_ROOT = '<portable app folder>\portable-data'")
    return $null
}

function New-WinmlStorageRoots {
    param([string] $DataRoot, [string] $CacheRoot)
    return [pscustomobject]@{ DataRoot = $DataRoot; CacheRoot = $(if ($CacheRoot) { $CacheRoot } else { $DataRoot }) }
}

function Resolve-WinmlStorageRoots {
    # Same precedence as TrackdubStoragePathResolver.ResolveRoots: any environment root
    # override (data, cache or shared asset) beats portable mode, which beats storage.json.
    # The cache root defaults to the data root, as UserCacheRoot does in the app.
    $defaultRoot = Join-Path $env:LOCALAPPDATA 'Trackdub'
    if (Test-WinmlEnvironmentRootOverride) {
        $dataRoot = ConvertTo-WinmlStoragePath -Path $env:TRACKDUB_DATA_ROOT
        if (-not $dataRoot) { $dataRoot = $defaultRoot }
        return New-WinmlStorageRoots -DataRoot $dataRoot -CacheRoot (ConvertTo-WinmlStoragePath -Path $env:TRACKDUB_CACHE_ROOT)
    }
    $portableRoot = if (Test-WinmlPortableMode) { Resolve-WinmlPortableDataRoot }
    if ($portableRoot) { return New-WinmlStorageRoots -DataRoot $portableRoot }
    $config = Read-WinmlStorageConfig
    if (-not $config) { return New-WinmlStorageRoots -DataRoot $defaultRoot }
    $dataRoot = ConvertTo-WinmlStoragePath -Path ([string]$config['userDataRoot'])
    if (-not $dataRoot) { $dataRoot = $defaultRoot }
    return New-WinmlStorageRoots -DataRoot $dataRoot -CacheRoot (ConvertTo-WinmlStoragePath -Path ([string]$config['userCacheRoot']))
}

function Resolve-WinmlUserDataRoot {
    return (Resolve-WinmlStorageRoots).DataRoot
}

function Read-WinmlSavedModelCacheDirectory {
    param([Parameter(Mandatory)] [string] $SettingsPath)
    # Like ReadDefaultModelCacheDirectory, an unreadable file or an unusable saved path
    # (NormalizeSavedModelCacheDirectory: expand, then require fully qualified) means unset.
    try {
        $settings = Get-Content -Raw -LiteralPath $SettingsPath | ConvertFrom-Json
        $configured = [string](Get-OptionalProp -Obj $settings -Name 'defaultModelCacheDirectory')
        if ([string]::IsNullOrWhiteSpace($configured)) { return $null }
        $expanded = [Environment]::ExpandEnvironmentVariables($configured.Trim())
        if (-not [IO.Path]::IsPathFullyQualified($expanded)) { return $null }
        return [IO.Path]::GetFullPath($expanded)
    }
    catch {
        Write-Warning "Could not read model cache settings at '$SettingsPath'; using the default model cache."
        return $null
    }
}

function Resolve-WinmlModelCacheRoot {
    # Mirrors TrackdubStoragePathResolver: an explicit TRACKDUB_MODEL_CACHE wins, then the
    # app's settings.json defaultModelCacheDirectory, then the shared storage-root default.
    if ($env:TRACKDUB_MODEL_CACHE) { return $env:TRACKDUB_MODEL_CACHE }
    $roots = Resolve-WinmlStorageRoots
    $settingsPath = Join-Path $roots.DataRoot 'settings.json'
    if (Test-Path -LiteralPath $settingsPath -PathType Leaf) {
        $configured = Read-WinmlSavedModelCacheDirectory -SettingsPath $settingsPath
        if ($configured) { return $configured }
    }
    return [IO.Path]::Join($roots.CacheRoot, 'model-cache')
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
    $cacheRoot = Resolve-WinmlModelCacheRoot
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

    $probe = Join-Path $PSScriptRoot 'onnx_epcontext_probe.py'
    $out = & $PythonExe -I $probe $ArtifactDir 2>&1
    $probeExitCode = $LASTEXITCODE
    if ($probeExitCode -eq 2) { return "$out" }
    if ($probeExitCode -ne 0) {
        throw "ONNX portability could not be verified (probe exit code $probeExitCode): $out"
    }
    return $null
}

function Get-WinmlChampionSidecars {
    param([Parameter(Mandatory)] [string] $Root, [Parameter(Mandatory)] [string] $Champion, [Parameter(Mandatory)] [string] $PythonExe)
    # The champion's weights can live in external-data files; a confirmation that hashed only
    # the graph would let replaced weights through, so each sidecar is recorded with its hash.
    $probe = Join-Path $PSScriptRoot 'onnx_external_data_probe.py'
    $payload = (& $PythonExe -I $probe $Champion --locations-json 2>$null) -join "`n"
    if ($LASTEXITCODE -ne 0) { throw "Failed to read external-data locations from $Champion." }
    $graphDir = Split-Path -Parent $Champion
    $sidecars = foreach ($location in @(ConvertFrom-Json -InputObject $payload)) {
        $full = [IO.Path]::GetFullPath([IO.Path]::Combine($graphDir, [string]$location))
        if (-not (Test-Path -LiteralPath $full -PathType Leaf)) { throw "External data '$location' of $Champion is missing." }
        [pscustomobject]@{
            path   = [IO.Path]::GetRelativePath($Root, $full).Replace('\', '/')
            sha256 = (Get-FileHash -LiteralPath $full -Algorithm SHA256).Hash.ToLowerInvariant()
        }
    }
    return @($sidecars | Sort-Object path)
}

function ConvertTo-WinmlSidecarSignature {
    param([object[]] $Sidecars)
    # An all-inline champion has no sidecars; a missing or empty list must sign as '' rather
    # than reach the pipeline as $null, which strict mode rejects on .path.
    $present = @($Sidecars | Where-Object { $null -ne $_ })
    if ($present.Count -eq 0) { return '' }
    return (@($present | ForEach-Object { "$($_.path)=$($_.sha256)".ToLowerInvariant() } | Sort-Object) -join ';')
}

function Get-OnnxReferencedSidecars {
    param([Parameter(Mandatory)] [string] $ArtifactDir, [string] $PythonExe)
    $referenced = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    if (-not $PythonExe) { return , $referenced }
    $probe = Join-Path $PSScriptRoot 'onnx_external_data_probe.py'
    foreach ($graph in @(Get-ChildItem -LiteralPath $ArtifactDir -Recurse -File -Filter '*.onnx' -ErrorAction SilentlyContinue)) {
        $payload = (& $PythonExe -I $probe $graph.FullName --locations-json 2>$null) -join "`n"
        if ($LASTEXITCODE -ne 0 -or -not $payload) { continue }
        foreach ($location in @(ConvertFrom-Json -InputObject $payload)) {
            [void]$referenced.Add([IO.Path]::GetFullPath([IO.Path]::Combine($graph.DirectoryName, [string]$location)))
        }
    }
    return , $referenced
}

function Test-IsPortableOnnxArtifact {
    param(
        [Parameter(Mandatory)] [string] $ArtifactDir,
        [string] $PythonExe
    )

    if (-not (Test-Path -LiteralPath $ArtifactDir -PathType Container)) {
        return [pscustomobject]@{ is_portable = $false; reason = "Artifact directory does not exist: $ArtifactDir" }
    }

    # A .bin referenced by one of the graphs as external tensor data is ordinary weights;
    # any other .bin is treated as an EP-compiled context.
    $referenced = Get-OnnxReferencedSidecars -ArtifactDir $ArtifactDir -PythonExe $PythonExe
    $binFiles = @(Get-ChildItem -LiteralPath $ArtifactDir -Recurse -File -Filter '*.bin' -ErrorAction SilentlyContinue |
            Where-Object { -not $referenced.Contains($_.FullName) })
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
