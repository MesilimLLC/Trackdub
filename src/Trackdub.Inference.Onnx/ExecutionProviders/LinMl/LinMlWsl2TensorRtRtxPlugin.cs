using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using LinML.Catalog;
using Microsoft.ML.OnnxRuntime;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Runtime.TensorRtRtx;

namespace Trackdub.Inference.Onnx.ExecutionProviders.LinMl;

public enum LinMlWsl2PluginStatus
{
    /// <summary>Not WSL2, or LinML's WSL2 build is not vendored: use the catalog's plugin.</summary>
    NotApplicable,

    /// <summary>The WSL2 build is registered and exposes at least one device.</summary>
    Registered,

    /// <summary>The WSL2 build is vendored but the stock plugin's runtime libraries it links are not.</summary>
    StockMissing,

    /// <summary>The WSL2 build is vendored but could not be used.</summary>
    Failed,
}

public sealed record LinMlWsl2PluginResult(LinMlWsl2PluginStatus Status, string Detail, string? Hint = null);

/// <summary>
/// Registers LinML's patched TensorRT-RTX plugin on WSL2. The stock plugin registers there but
/// exposes no device (ONNX Runtime reports the GPU on a virtual PCI bus that
/// <c>cudaDeviceGetByPCIBusId</c> rejects), so the catalog's pinned plugin cannot serve WSL2. LinML
/// publishes a patched build as an opt-in release (<c>scripts/fetch-ep-plugins.sh trt-rtx-wsl2</c>,
/// upstream NVIDIA/TensorRT-RTX-EP-ABI PR #12); this uses it when it is vendored and never
/// downloads it. It must register before the catalog does, because ORT accepts one registration
/// per EP name.
/// </summary>
[SupportedOSPlatform("linux")]
internal sealed class LinMlWsl2TensorRtRtxPlugin
{
    internal const string InstallHint =
        "On WSL2 the stock TensorRT-RTX plugin exposes no device. Vendor LinML's WSL2 build with "
        + "`bash scripts/fetch-ep-plugins.sh trt-rtx-wsl2` (LinML release ep-trt-rtx-wsl2-0.4.0-wsl2p1), then restart.";

    internal const string StockMissingHint =
        "Restart after the stock TensorRT-RTX plugin is installed so LinML's WSL2 build registers first.";

    private const string RegistrationName = TensorRtRtxProviderConstants.PluginOrtExecutionProviderName;

    // Registration is process-wide and ORT accepts one registration per EP name, so the
    // check-then-register sequence must not interleave across concurrent bootstraps.
    private static readonly object RegistrationGate = new();

    // Dependency handles stay loaded for the life of the process, as ORT may resolve the plugin lazily.
    private static readonly List<IntPtr> LoadedDependencies = [];

    private readonly string _installRoot;
    private readonly Func<bool> _isWsl;
    private readonly Func<string, bool> _fileExists;
    private readonly Func<string, bool> _directoryExists;
    private readonly Action<string, string> _register;
    private readonly Func<int> _deviceCount;
    private readonly Action<string, string, Action<string>> _loadDependencies;
    private readonly Func<string, string?> _readRuntimeVersion;

    public LinMlWsl2TensorRtRtxPlugin(
        string installRoot,
        Func<bool> isWsl,
        Func<string, bool> fileExists,
        Func<string, bool> directoryExists,
        Action<string, string> register,
        Func<int> deviceCount,
        Action<string, string, Action<string>> loadDependencies,
        Func<string, string?> readRuntimeVersion)
    {
        _installRoot = installRoot ?? throw new ArgumentNullException(nameof(installRoot));
        _isWsl = isWsl ?? throw new ArgumentNullException(nameof(isWsl));
        _fileExists = fileExists ?? throw new ArgumentNullException(nameof(fileExists));
        _directoryExists = directoryExists ?? throw new ArgumentNullException(nameof(directoryExists));
        _register = register ?? throw new ArgumentNullException(nameof(register));
        _deviceCount = deviceCount ?? throw new ArgumentNullException(nameof(deviceCount));
        _loadDependencies = loadDependencies ?? throw new ArgumentNullException(nameof(loadDependencies));
        _readRuntimeVersion = readRuntimeVersion ?? throw new ArgumentNullException(nameof(readRuntimeVersion));
    }

    public static LinMlWsl2TensorRtRtxPlugin CreateDefault() =>
        new(
            ExecutionProviderCatalog.DefaultInstallRoot,
            LinuxWsl.IsWsl,
            File.Exists,
            Directory.Exists,
            PluginLibraryRegistry.Register,
            static () => PluginLibraryRegistry.GetDevices(RegistrationName).Count,
            LoadStockDependencies,
            ReadRuntimeVersion);

    internal string PatchedLibraryPath => Path.Join(
        _installRoot, "ep-plugins", "trt-rtx-wsl2", "linml_trt_rtx_ep", TensorRtRtxProviderConstants.PluginLibraryFileNameLinux);

    // The catalog's stock plugin directory: the patched build links its TensorRT-RTX and CUDA
    // libraries by SONAME and ships none of them.
    internal string StockDirectory => Path.Join(
        _installRoot, "ep-plugins", "trt-rtx", "onnxruntime_ep_nv_tensorrt_rtx");

    /// <summary>Whether a stock runtime is vendored on WSL2 but is not the pinned version.</summary>
    public bool HasOutdatedStockRuntime() =>
        _isWsl()
        && _directoryExists(StockDirectory)
        && !_fileExists(Path.Join(StockDirectory, $"libtensorrt_rtx.so.{TensorRtRtxProviderConstants.BundledTrtRtxRuntimeVersionLinux}"));

    /// <summary>The version of the vendored stock runtime, or <see langword="null"/> when it cannot be read.</summary>
    public string? StockRuntimeVersion() => _readRuntimeVersion(StockDirectory);

    private const string RuntimeLibraryAlias = "libtensorrt_rtx.so";
    private const string RuntimeLibraryPrefix = RuntimeLibraryAlias + ".";

    internal static string? ReadRuntimeVersion(string directory)
    {
        try
        {
            return IdentifyRuntimeVersion(Directory.EnumerateFiles(directory, RuntimeLibraryPrefix + "*"));
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    // Names a version only when every runtime library among the paths is the same fully versioned file, following
    // links. With a stale second version, or only a SONAME name, which one the loader selects is not known.
    internal static string? IdentifyRuntimeVersion(IEnumerable<string> libraryPaths)
    {
        try
        {
            string[] versions =
            [
                .. libraryPaths
                    .Where(static path => IsRuntimeLibrary(Path.GetFileName(path)))
                    .Select(static path => ResolveFileName(path))
                    // An alias that is not a link says nothing about the version.
                    .Where(static name => !string.Equals(name, RuntimeLibraryAlias, StringComparison.Ordinal))
                    .Select(static name => name.StartsWith(RuntimeLibraryPrefix, StringComparison.Ordinal)
                        ? name[RuntimeLibraryPrefix.Length..]
                        : string.Empty)
                    .Distinct(StringComparer.Ordinal),
            ];

            return versions is [var version]
                && version.Contains('.', StringComparison.Ordinal)
                && version.All(static c => char.IsAsciiDigit(c) || c == '.')
                    ? version
                    : null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    private static string ResolveFileName(string path)
    {
        var file = new FileInfo(path);
        return file.LinkTarget is null ? file.Name : file.ResolveLinkTarget(returnFinalTarget: true)?.Name ?? file.Name;
    }

    public LinMlWsl2PluginResult TryRegister()
    {
        if (!_isWsl())
        {
            return new(LinMlWsl2PluginStatus.NotApplicable, "Not running under WSL.");
        }

        string patched = PatchedLibraryPath;
        if (!_fileExists(patched))
        {
            return new(LinMlWsl2PluginStatus.NotApplicable, "LinML's WSL2 TensorRT-RTX build is not vendored.", InstallHint);
        }

        lock (RegistrationGate)
        {
            if (_deviceCount() > 0)
            {
                return new(LinMlWsl2PluginStatus.Registered, $"TensorRT-RTX WSL2 plugin already registered ({patched}).");
            }

            if (!_directoryExists(StockDirectory))
            {
                return new(
                    LinMlWsl2PluginStatus.StockMissing,
                    $"LinML's WSL2 TensorRT-RTX build links the stock plugin's runtime libraries, which are not vendored at {StockDirectory}.",
                    StockMissingHint);
            }

            try
            {
                // The libraries loaded below are the ones on disk now, so check whether they are outdated before loading.
                bool stockOutdated = HasOutdatedStockRuntime();
                var retained = new List<string>();
                try
                {
                    _loadDependencies(StockDirectory, TensorRtRtxProviderConstants.PluginLibraryFileNameLinux, retained.Add);
                }
                finally
                {
                    // Retained libraries stay loaded even when a later load or the registration fails. The version comes
                    // from what was retained, not from what else is in the directory.
                    if (stockOutdated && retained.Count > 0)
                    {
                        LinMlTensorRtRtxRegistrationRecord.MarkOutdatedStockLoaded(IdentifyRuntimeVersion(retained));
                    }
                }

                _register(RegistrationName, patched);
                if (stockOutdated)
                {
                    LinMlTensorRtRtxRegistrationRecord.MarkOutdatedStockLoaded(IdentifyRuntimeVersion(retained));
                }

                LinMlTensorRtRtxRegistrationRecord.RecordIfUnset(
                    new(LinMlTensorRtRtxRegistrationSource.Stock, stockOutdated));
            }
            catch (ArgumentException ex)
            {
                // Another registration of this EP name won the race, or the catalog registered the stock plugin earlier.
                int existing = _deviceCount();
                if (existing > 0)
                {
                    return new(LinMlWsl2PluginStatus.Registered, $"TensorRT-RTX WSL2 plugin already registered ({existing} EP device(s)).");
                }

                return new(
                    LinMlWsl2PluginStatus.Failed,
                    $"The stock TensorRT-RTX plugin was already registered in this process, so the WSL2 build cannot replace it. "
                    + $"Restart to use {patched}. ({ex.Message})");
            }
            catch (Exception ex) when (ex is OnnxRuntimeException or FileNotFoundException or DllNotFoundException or BadImageFormatException)
            {
                return new(LinMlWsl2PluginStatus.Failed, $"Registering {patched} failed: {ex.Message}");
            }

            int devices = _deviceCount();
            return devices > 0
                ? new(LinMlWsl2PluginStatus.Registered, $"TensorRT-RTX WSL2 plugin registered from {patched} ({devices} EP device(s)).")
                : new(LinMlWsl2PluginStatus.Failed, $"{patched} registered but exposes no EP devices. Check that nvidia-smi sees the GPU in WSL.");
        }
    }

    // When the pinned runtime is present it is the only runtime library to load: with a second one loaded first, the
    // SONAME would bind to the other version.
    internal static IReadOnlyList<string> SelectDependencies(IReadOnlyList<string> paths, string pluginFileName)
    {
        string pinned = RuntimeLibraryPrefix + TensorRtRtxProviderConstants.BundledTrtRtxRuntimeVersionLinux;
        bool hasPinned = paths.Any(path => string.Equals(Path.GetFileName(path), pinned, StringComparison.Ordinal));
        return
        [
            .. paths.Where(path =>
            {
                string name = Path.GetFileName(path);
                return !string.Equals(name, pluginFileName, StringComparison.Ordinal)
                    && (!hasPinned
                        || !IsRuntimeLibrary(name)
                        || string.Equals(name, pinned, StringComparison.Ordinal));
            }),
        ];
    }

    private static bool IsRuntimeLibrary(string name) =>
        string.Equals(name, RuntimeLibraryAlias, StringComparison.Ordinal)
        || name.StartsWith(RuntimeLibraryPrefix, StringComparison.Ordinal);

    // Loads the stock plugin's bundled libraries by path so the patched build's SONAME
    // dependencies (libcudart, libtensorrt_rtx, the ONNX parser) resolve without LD_LIBRARY_PATH.
    private static void LoadStockDependencies(string directory, string pluginFileName, Action<string> retained)
    {
        foreach (string path in SelectDependencies([.. Directory.EnumerateFiles(directory, "*.so*")], pluginFileName))
        {
            try
            {
                IntPtr handle = NativeLibrary.Load(path);
                lock (LoadedDependencies)
                {
                    LoadedDependencies.Add(handle);
                }

                retained(path);
            }
            catch (Exception ex) when (ex is DllNotFoundException or BadImageFormatException)
            {
                // A bundled library may depend on a host driver library; registration reports it.
            }
        }
    }
}
