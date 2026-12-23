using Trackdub.Contracts;
using Trackdub.Contracts.ApplicationContracts;

namespace Trackdub.Inference.Runtime.TensorRtRtx;

public static class TensorRtRtxProviderConstants
{
    public const string PluginOrtExecutionProviderName = "NvTensorRTRTXExecutionProvider";

    public const string PluginLibraryFileNameWindows = "onnxruntime_providers_nv_tensorrt_rtx.dll";

    public const string PluginLibraryFileNameLinux = "libonnxruntime_providers_nv_tensorrt_rtx.so";

    public const string TensorRtRuntimeFileNameWindows = "tensorrt_rtx_1_8.dll";

    public const string TensorRtRuntimeFileNameLinux = "libtensorrt_rtx.so";

    public const string TensorRtOnnxParserFileNameWindows = "tensorrt_onnxparser_rtx_1_8.dll";

    public const string TensorRtOnnxParserFileNameLinux = "libtensorrt_onnxparser_rtx.so";

    public const string PluginDirectoryEnvironmentVariable = "TRACKDUB_TRT_RTX_EP_DIR";

    public const string CudaRuntimeBinDirectoryEnvironmentVariable = "TRACKDUB_CUDA_BIN_DIR";

    // The pin is per-platform. Windows installs NVIDIA's EP ABI GitHub bundle from
    // runtime/trt-rtx-ep.manifest.json. Linux installs through LinML.Catalog, which pins its own
    // onnxruntime-ep-nv-tensorrt-rtx wheel (0.5.1, TensorRT-RTX 1.8.1 as of LinML.Catalog 0.7.5), so
    // the Linux values must follow LinML.Catalog, not the manifest.
    public const string BundledVersionWindows = "0.5.1";

    public const string BundledVersionLinux = "0.5.1";

    /// <summary>
    /// The preferred CUDA variant line of the pinned EP ABI release. The variant actually installed
    /// and executed is machine-dependent: <see cref="ResolvedCudaVariant"/> follows the NVIDIA
    /// driver's CUDA capability (cu13 when the driver supports CUDA 13, else cu12).
    /// </summary>
    public const string BundledCudaVariant = "cu13";

    /// <summary>
    /// The CUDA variant selected for this machine by driver capability, process-cached. Everything
    /// that identifies what is actually installed or executed (install layout, fingerprints,
    /// cache keys) must use this rather than <see cref="BundledCudaVariant"/>.
    /// </summary>
    public static string ResolvedCudaVariant => TensorRtRtxCudaVariantResolver.ResolvedVariant;

    /// <summary>
    /// TensorRT-RTX runtime vendored by the pinned EP ABI bundle. Tracked separately from the EP ABI
    /// version because the runtime lineage can move without the plugin version moving.
    /// </summary>
    public static string BundledTrtRtxRuntimeVersion =>
        OperatingSystem.IsLinux() ? BundledTrtRtxRuntimeVersionLinux : BundledTrtRtxRuntimeVersionWindows;

    public const string BundledTrtRtxRuntimeVersionWindows = "1.8.1";

    public const string BundledTrtRtxRuntimeVersionLinux = "1.8.1";

    public static string BundledVersion =>
        OperatingSystem.IsLinux() ? BundledVersionLinux : BundledVersionWindows;

    /// <summary>
    /// Ceiling, in bytes, on the kernel (tactic) shared memory TensorRT-RTX may use when it builds
    /// engines on Windows. A TensorRT-RTX launch after a DirectML dispatch in the same process fails
    /// with CUDA_ERROR_INVALID_VALUE unless the engine was built under this limit (NVIDIA TensorRT-RTX
    /// 1.7 release notes, known issues). Trackdub mixes DirectML and TensorRT-RTX stages in one
    /// process, so every Windows engine is built under it.
    /// </summary>
    public const long WindowsDirectMlInteropSharedMemoryLimitBytes = 99 * 1024;

    /// <summary>
    /// Version identity for anything that must invalidate with the engine cache (smoke verdicts,
    /// EP-context stamps, the runtime cache directory): changes when the EP ABI plugin or the
    /// TRT-RTX runtime changes, and on Windows when the engine-build shared-memory limit changes,
    /// because engines and kernels built without the limit fail after a DirectML dispatch.
    /// </summary>
    public static string BundledFingerprintVersion => FingerprintVersionFor(BundledTrtRtxRuntimeVersion);

    /// <summary>
    /// <see cref="BundledFingerprintVersion"/> with the runtime a plugin directory actually loaded. Null when that
    /// version could not be verified, in which case nothing reusable may be written or loaded under it.
    /// </summary>
    public static string? ActiveFingerprintVersion => ActiveFingerprintVersionFor(TensorRtRtxDirectoryRegistration.Current);

    internal static string? ActiveFingerprintVersionFor(TensorRtRtxDirectoryRegistration? registration) =>
        registration is null
            ? BundledFingerprintVersion
            : registration.RuntimeVersion is { } runtimeVersion ? FingerprintVersionFor(runtimeVersion) : null;

    private static string FingerprintVersionFor(string runtimeVersion) =>
        $"{BundledVersion}+{ResolvedCudaVariant}+trt-rtx-{runtimeVersion}{EngineBuildPolicyTag}{LoadedRuntimeTag}";

    private static volatile string? _outdatedRuntimeTag;

    /// <summary>Whether this process has loaded TensorRT RTX libraries older than the pinned runtime.</summary>
    public static bool OutdatedRuntimeLoaded => _outdatedRuntimeTag is not null;

    /// <summary>
    /// Marks that outdated libraries are loaded. From then on <see cref="BundledFingerprintVersion"/> differs, so
    /// engines, EP-context artifacts and smoke verdicts made by this process are not reused as the pinned runtime's.
    /// </summary>
    /// <param name="runtimeVersion">
    /// The loaded runtime's version, so output from different old runtimes stays apart. When it is unknown the tag is
    /// unique to this process. The first mark wins, as the first loaded library does.
    /// </param>
    public static void MarkOutdatedRuntimeLoaded(string? runtimeVersion)
    {
        string identity = string.IsNullOrEmpty(runtimeVersion) ? $"unknown-{Guid.NewGuid():N}" : runtimeVersion;
#pragma warning disable CS0420 // Interlocked gives the volatile field the fence it needs.
        Interlocked.CompareExchange(ref _outdatedRuntimeTag, $"+outdated-runtime-{identity}", null);
#pragma warning restore CS0420
    }

    /// <summary>Clears the mark. For tests; loaded libraries cannot be unloaded.</summary>
    internal static void ResetOutdatedRuntimeLoaded() => _outdatedRuntimeTag = null;

    private static string LoadedRuntimeTag => _outdatedRuntimeTag ?? string.Empty;

    private static string EngineBuildPolicyTag =>
        OperatingSystem.IsWindows() ? $"+smem{WindowsDirectMlInteropSharedMemoryLimitBytes / 1024}k" : string.Empty;

    public const string NativeOrtExecutionProviderName = "TensorrtExecutionProvider";

    public static string ProviderIdPluginEpAbi => TensorRtRtxProviderIds.PluginEpAbi;

    public static string ProviderIdNative => TensorRtRtxProviderIds.Native;

    public static string PluginLibraryFileName =>
        OperatingSystem.IsLinux()
            ? PluginLibraryFileNameLinux
            : PluginLibraryFileNameWindows;

    public static string TensorRtRuntimeFileName =>
        OperatingSystem.IsLinux()
            ? TensorRtRuntimeFileNameLinux
            : TensorRtRuntimeFileNameWindows;

    public static string TensorRtOnnxParserFileName =>
        OperatingSystem.IsLinux()
            ? TensorRtOnnxParserFileNameLinux
            : TensorRtOnnxParserFileNameWindows;

    public static IReadOnlyList<string> RequiredPluginFileNames =>
    [
        PluginLibraryFileName,
        TensorRtRuntimeFileName,
        TensorRtOnnxParserFileName
    ];

    public static string LinuxInstallHint =>
        "Use Install in Model Manager to download NVIDIA's TensorRT-RTX EP ABI plugin (v" + BundledVersionLinux + " " + ResolvedCudaVariant
        + "), then refresh readiness. "
        + "The CUDA variant follows the installed driver automatically. " + TensorRtRtxCudaVariantResolver.Resolution.Detail + " "
        + "To use your own build instead, set " + PluginDirectoryEnvironmentVariable + ".";

    public static string WindowsInstallHint =>
        "Use Install in Model Manager to download TensorRT-RTX-EP-ABI v" + BundledVersionWindows + " " + ResolvedCudaVariant
        + ", or run tools/dev/Fetch-TrtRtxEp.ps1, then refresh readiness. "
        + "The CUDA variant follows the installed driver automatically. "
        + "No CUDA Toolkit is required: the CUDA runtime is statically linked into the TensorRT-RTX bundle.";

    public static string GetDefaultInstallDirectory(string userDataRoot, string runtimeIdentifier) =>
        Path.Join(
            Path.GetFullPath(Environment.ExpandEnvironmentVariables(userDataRoot)),
            "Providers",
            "trt-rtx",
            BundledVersion,
            ResolvedCudaVariant,
            runtimeIdentifier);

    /// <summary>
    /// True when <paramref name="candidateDirectory"/> is a managed bundle of a version other than the
    /// default's. Such a bundle is never loaded, even when complete, so the plugin stays at the pin.
    /// </summary>
    public static bool IsOtherVersionManagedInstallDirectory(string? candidateDirectory, string? defaultInstallDirectory)
    {
        if (string.IsNullOrWhiteSpace(candidateDirectory) || string.IsNullOrWhiteSpace(defaultInstallDirectory))
        {
            return false;
        }

        string candidate = Environment.ExpandEnvironmentVariables(candidateDirectory);
        if (!IsSupersededManagedInstallDirectory(candidate, defaultInstallDirectory))
        {
            return false;
        }

        return !string.Equals(
            VersionSegment(candidate),
            VersionSegment(Environment.ExpandEnvironmentVariables(defaultInstallDirectory)),
            StringComparison.OrdinalIgnoreCase);

        // <root>/<version>/<cudaVariant>/<rid>
        static string? VersionSegment(string directory) =>
            Path.GetFileName(Path.GetDirectoryName(Path.GetDirectoryName(
                Path.TrimEndingDirectorySeparator(Path.GetFullPath(directory)))));
    }

    /// <summary>
    /// True when <paramref name="candidateDirectory"/> is a different version/variant directory under
    /// the same managed <c>Providers/trt-rtx</c> root as <paramref name="defaultInstallDirectory"/>.
    /// </summary>
    public static bool IsSupersededManagedInstallDirectory(string? candidateDirectory, string? defaultInstallDirectory)
    {
        if (string.IsNullOrWhiteSpace(candidateDirectory) || string.IsNullOrWhiteSpace(defaultInstallDirectory))
        {
            return false;
        }

        try
        {
            string candidate = Path.TrimEndingDirectorySeparator(Path.GetFullPath(candidateDirectory));
            string current = Path.TrimEndingDirectorySeparator(
                Path.GetFullPath(Environment.ExpandEnvironmentVariables(defaultInstallDirectory)));

            // <root>/<version>/<cudaVariant>/<rid>
            string? managedRoot = Path.GetDirectoryName(Path.GetDirectoryName(Path.GetDirectoryName(current)));
            if (string.IsNullOrEmpty(managedRoot) || FilePathComparison.AreSame(candidate, current))
            {
                return false;
            }

            string? candidateRoot = Path.GetDirectoryName(Path.GetDirectoryName(Path.GetDirectoryName(candidate)));
            return !string.IsNullOrEmpty(candidateRoot) && FilePathComparison.AreSame(candidateRoot, managedRoot);
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
        {
            return false;
        }
    }
}
