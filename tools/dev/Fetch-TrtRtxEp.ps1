#Requires -Version 7.0
<#
.SYNOPSIS
  Downloads and installs the pinned TensorRT RTX EP ABI plugin bundle for the current OS.

.DESCRIPTION
  Reads runtime/trt-rtx-ep.manifest.json, downloads the archive for this OS, architecture and
  CUDA variant (-CudaVariant, else TRACKDUB_TRT_RTX_CUDA_VARIANT, else the driver's capability),
  verifies SHA-256 and size, extracts native libraries into a flat provider directory under
  the Trackdub user data root, and prints TRACKDUB_TRT_RTX_EP_DIR for the current session.

  Used by local dev and CI (.github/workflows/trt-rtx-smoke.yml). Does not accept the
  NVIDIA license; for product installs use Model Manager or `trackdub providers trt-rtx install`.
#>
[CmdletBinding()]
param(
    [string]$ManifestPath,
    [string]$InstallRoot,
    [string]$RuntimeIdentifier,
    [string]$CudaVariant,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'

function Get-RepoRoot {
    $dir = $PSScriptRoot
    while ($dir) {
        if (Test-Path (Join-Path $dir 'Trackdub.slnx')) {
            return (Resolve-Path $dir).Path
        }

        $parent = Split-Path $dir -Parent
        if (-not $parent -or $parent -eq $dir) {
            throw 'Could not locate Trackdub.sln from tools/dev.'
        }

        $dir = $parent
    }
}

function Get-DefaultRuntimeIdentifier {
    $os = if ($IsWindows) { 'win' } elseif ($IsLinux) { 'linux' } else {
        throw 'TensorRT RTX EP ABI is supported on Windows and Linux only.'
    }
    $arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture
    $archSegment = switch ($arch) {
        'X64' { 'x64' }
        'Arm64' { 'arm64' }
        default { throw "TensorRT RTX EP ABI is not published for architecture $arch." }
    }
    return "$os-$archSegment"
}

# Keep in step with TensorRtRtxCudaVariantResolver: the variant must not exceed the driver's CUDA
# capability. cuDriverGetVersion returns major * 1000 + minor * 10 and does not require cuInit.
function Get-DriverCudaVersion {
    try {
        if (-not ('Trackdub.CudaDriver' -as [type])) {
            Add-Type -Namespace Trackdub -Name CudaDriver -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("nvcuda.dll", EntryPoint = "cuDriverGetVersion")]
public static extern int GetVersionWindows(out int version);

[System.Runtime.InteropServices.DllImport("libcuda.so.1", EntryPoint = "cuDriverGetVersion")]
public static extern int GetVersionLinux(out int version);
'@
        }

        $version = 0
        $status = if ($IsWindows) {
            [Trackdub.CudaDriver]::GetVersionWindows([ref]$version)
        } else {
            [Trackdub.CudaDriver]::GetVersionLinux([ref]$version)
        }
        if ($status -eq 0 -and $version -gt 0) { return $version }
    }
    catch {
        Write-Verbose "cuDriverGetVersion failed: $_"
    }

    return $null
}

function Resolve-CudaVariant([string]$Requested, [string]$Override) {
    if ($Requested) { return $Requested.Trim().ToLowerInvariant() }

    if ($Override -and $Override.Trim() -in @('cu12', 'cu13')) { return $Override.Trim().ToLowerInvariant() }

    $driverVersion = Get-DriverCudaVersion
    if ($null -eq $driverVersion) {
        Write-Warning 'NVIDIA driver CUDA version could not be queried; assuming cu13. If the machine only has a CUDA 12 driver, pass -CudaVariant cu12.'
        return 'cu13'
    }

    if ($driverVersion -ge 13000) { return 'cu13' }

    return 'cu12'
}

function Get-RequiredFileNames([string]$Rid) {
    if ($Rid -like 'win-*') {
        return @(
            'onnxruntime_providers_nv_tensorrt_rtx.dll',
            'tensorrt_rtx_1_7.dll',
            'tensorrt_onnxparser_rtx_1_7.dll'
        )
    }

    if ($Rid -like 'linux-*') {
        return @(
            'libonnxruntime_providers_nv_tensorrt_rtx.so',
            'libtensorrt_rtx.so',
            'libtensorrt_onnxparser_rtx.so'
        )
    }

    throw "Unsupported runtime identifier '$Rid'."
}

function Test-BundleReady([string]$Directory, [string[]]$RequiredFiles) {
    if (-not (Test-Path $Directory)) { return $false }
    foreach ($name in $RequiredFiles) {
        if (-not (Test-Path (Join-Path $Directory $name))) { return $false }
    }

    return $true
}

function Get-ArchiveExtension([string]$ArchiveKind) {
    switch ($ArchiveKind.ToLowerInvariant()) {
        'zip' { return '.zip' }
        'tar.gz' { return '.tar.gz' }
        default { throw "Unsupported archive kind '$ArchiveKind'." }
    }
}

function Expand-TrtArchive([string]$ArchivePath, [string]$ArchiveKind, [string]$Destination) {
    New-Item -ItemType Directory -Path $Destination -Force | Out-Null
    switch ($ArchiveKind.ToLowerInvariant()) {
        'zip' {
            if ($IsWindows) {
                Expand-Archive -Path $ArchivePath -DestinationPath $Destination -Force
            } else {
                # Expand-Archive drops Unix symlinks (the linux asset's SONAME chain); unzip keeps them.
                unzip -q -o $ArchivePath -d $Destination
                if ($LASTEXITCODE -ne 0) { throw "unzip failed with exit code $LASTEXITCODE." }
            }
        }
        'tar.gz' {
            tar -xzf $ArchivePath -C $Destination
        }
        default { throw "Unsupported archive kind '$ArchiveKind'." }
    }
}

function Copy-NativeLibrariesFlat([string]$SourceRoot, [string]$DestinationRoot) {
    New-Item -ItemType Directory -Path $DestinationRoot -Force | Out-Null
    $patterns = if ($IsWindows) { @('*.dll') } else { @('*.so', '*.so.*') }
    foreach ($pattern in $patterns) {
        Get-ChildItem -Path $SourceRoot -Filter $pattern -Recurse -File |
            Where-Object { $_.Extension -ine '.pdb' } |
            ForEach-Object {
                if ($IsWindows) {
                    Copy-Item -Path $_.FullName -Destination (Join-Path $DestinationRoot $_.Name) -Force
                } else {
                    # -P keeps SONAME symlinks as links instead of duplicating the 200+ MB runtime.
                    cp -P -f $_.FullName (Join-Path $DestinationRoot $_.Name)
                }
            }
    }
}

function Assert-RequiredFiles([string]$Directory, [string[]]$RequiredFiles) {
    $missing = @($RequiredFiles | Where-Object { -not (Test-Path (Join-Path $Directory $_)) })
    if ($missing.Count -gt 0) {
        throw "Bundle install is missing required files: $($missing -join ', ')"
    }
}

$repoRoot = Get-RepoRoot
if (-not $ManifestPath) {
    $ManifestPath = Join-Path $repoRoot 'runtime/trt-rtx-ep.manifest.json'
}

$manifest = Get-Content -Raw -Path $ManifestPath | ConvertFrom-Json
if ($manifest.schemaVersion -ne 1) {
    throw "Unsupported manifest schemaVersion $($manifest.schemaVersion) (expected 1)."
}

$rid = if ($RuntimeIdentifier) { $RuntimeIdentifier } else { Get-DefaultRuntimeIdentifier }
$variant = Resolve-CudaVariant -Requested $CudaVariant -Override $env:TRACKDUB_TRT_RTX_CUDA_VARIANT
$packageKey = "$rid-$variant"
if (-not $manifest.packages.PSObject.Properties.Name.Contains($packageKey)) {
    $available = $manifest.packages.PSObject.Properties.Name -join ', '
    throw "Manifest does not contain package entry for '$packageKey' (available: $available). NVIDIA does not publish cu12 for arm64."
}

$package = $manifest.packages.$packageKey
$requiredFiles = Get-RequiredFileNames $rid

$userDataRoot = if ($InstallRoot) {
    $InstallRoot
} elseif ($env:TRACKDUB_DATA_ROOT) {
    $env:TRACKDUB_DATA_ROOT
} elseif ($IsWindows) {
    Join-Path $env:LOCALAPPDATA 'Trackdub'
} else {
    Join-Path $env:HOME '.local/share/Trackdub'
}

# Packages may pin their own EP ABI release when NVIDIA does not publish every platform on every tag.
$packageVersion = if ($package.PSObject.Properties.Name -contains 'version' -and $package.version) { $package.version } else { $manifest.version }
$installDirectory = Join-Path $userDataRoot "Providers/trt-rtx/$packageVersion/$variant/$rid"

if (-not $Force -and (Test-BundleReady $installDirectory $requiredFiles)) {
    Write-Host "TensorRT RTX EP bundle already installed at '$installDirectory'."
    $env:TRACKDUB_TRT_RTX_EP_DIR = $installDirectory
    Write-Host "TRACKDUB_TRT_RTX_EP_DIR=$installDirectory"
    exit 0
}

Write-Host "Downloading TensorRT RTX EP ABI v$packageVersion $variant ($rid)..."
$parentDirectory = Split-Path $installDirectory -Parent
New-Item -ItemType Directory -Path $parentDirectory -Force | Out-Null

$archiveExtension = Get-ArchiveExtension $package.archiveKind
$tempArchive = Join-Path $parentDirectory "trt-rtx-ep-download-$([Guid]::NewGuid().ToString('N'))$archiveExtension"
$tempExtract = Join-Path $parentDirectory "trt-rtx-ep-extract-$([Guid]::NewGuid().ToString('N'))"
$tempInstall = Join-Path $parentDirectory "trt-rtx-ep-staging-$([Guid]::NewGuid().ToString('N'))"

try {
    Invoke-WebRequest -Uri $package.archiveUrl -OutFile $tempArchive -UseBasicParsing

    $length = (Get-Item $tempArchive).Length
    if ($package.sizeBytes -gt 0 -and $length -ne $package.sizeBytes) {
        throw "Archive size mismatch. Expected $($package.sizeBytes), got $length."
    }

    if ($package.sha256) {
        $hash = (Get-FileHash -Path $tempArchive -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($hash -ne $package.sha256.ToLowerInvariant()) {
            throw 'Archive checksum verification failed.'
        }
    }

    Expand-TrtArchive -ArchivePath $tempArchive -ArchiveKind $package.archiveKind -Destination $tempExtract
    Copy-NativeLibrariesFlat -SourceRoot $tempExtract -DestinationRoot $tempInstall
    Assert-RequiredFiles -Directory $tempInstall -RequiredFiles $requiredFiles

    if (Test-Path $installDirectory) {
        Remove-Item -Path $installDirectory -Recurse -Force
    }

    Move-Item -Path $tempInstall -Destination $installDirectory
    Write-Host "TensorRT RTX EP bundle installed to '$installDirectory'."
    $env:TRACKDUB_TRT_RTX_EP_DIR = $installDirectory
    Write-Host "TRACKDUB_TRT_RTX_EP_DIR=$installDirectory"
}
finally {
    if (Test-Path $tempExtract) { Remove-Item -Path $tempExtract -Recurse -Force -ErrorAction SilentlyContinue }
    if (Test-Path $tempInstall) { Remove-Item -Path $tempInstall -Recurse -Force -ErrorAction SilentlyContinue }
    if (Test-Path $tempArchive) { Remove-Item -Path $tempArchive -Force -ErrorAction SilentlyContinue }
}
