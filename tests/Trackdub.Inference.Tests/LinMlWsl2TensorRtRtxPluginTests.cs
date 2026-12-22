using System.Runtime.Versioning;
using Trackdub.Inference.Onnx.ExecutionProviders.LinMl;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Runtime.TensorRtRtx;

namespace Trackdub.Inference.Tests;

[SupportedOSPlatform("linux")]
[Collection(LinMlTensorRtRtxRegistrationRecordCollection.Name)]
public sealed class LinMlWsl2TensorRtRtxPluginTests : IDisposable
{
    // Leave no mark behind for tests that run later in this process.
    public void Dispose() => LinMlTensorRtRtxRegistrationRecord.Reset();

    private const string Root = "/home/u/.local/linml-deps";

    [Fact]
    public void Outside_WSL_nothing_is_touched()
    {
        var calls = new Calls();
        LinMlWsl2TensorRtRtxPlugin plugin = Make(calls, isWsl: false);

        LinMlWsl2PluginResult result = plugin.TryRegister();

        Assert.Equal(LinMlWsl2PluginStatus.NotApplicable, result.Status);
        Assert.Empty(calls.Registered);
        Assert.Empty(calls.LoadedFrom);
    }

    [Fact]
    public void Without_the_vendored_WSL2_build_the_catalog_plugin_is_used_and_the_hint_is_offered()
    {
        LinMlWsl2PluginResult result = Make(new Calls(), patchedPresent: false).TryRegister();

        Assert.Equal(LinMlWsl2PluginStatus.NotApplicable, result.Status);
        Assert.Contains("trt-rtx-wsl2", result.Hint, StringComparison.Ordinal);
    }

    [Fact]
    public void The_WSL2_build_registers_after_loading_the_stock_plugins_libraries()
    {
        var calls = new Calls { DevicesAfterRegister = 1 };
        LinMlWsl2TensorRtRtxPlugin plugin = Make(calls);

        LinMlWsl2PluginResult result = plugin.TryRegister();

        Assert.Equal(LinMlWsl2PluginStatus.Registered, result.Status);
        Assert.Equal([plugin.StockDirectory], calls.LoadedFrom);
        Assert.Equal([("NvTensorRTRTXExecutionProvider", plugin.PatchedLibraryPath)], calls.Registered);
        Assert.True(calls.LoadedBeforeRegister);
    }

    [Fact]
    public void A_registration_records_the_stock_runtime_it_loaded()
    {
        LinMlTensorRtRtxRegistrationRecord.Reset();
        var calls = new Calls { DevicesAfterRegister = 1 };

        Make(calls, stockCurrent: false).TryRegister();

        Assert.Equal(
            new LinMlTensorRtRtxRegistration(LinMlTensorRtRtxRegistrationSource.Stock, StockRuntimeOutdated: true),
            LinMlTensorRtRtxRegistrationRecord.Current);
    }

    [Fact]
    public void A_failed_registration_records_nothing()
    {
        LinMlTensorRtRtxRegistrationRecord.Reset();

        WslRegistrationFails().TryRegister();

        Assert.Null(LinMlTensorRtRtxRegistrationRecord.Current);
        Assert.False(LinMlTensorRtRtxRegistrationRecord.OutdatedStockLoaded);
    }

    [Theory]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public void A_failed_registration_marks_the_process_only_when_an_outdated_library_was_loaded(bool loadsNothing, bool marked)
    {
        LinMlTensorRtRtxRegistrationRecord.Reset();
        var calls = new Calls { RegisterThrows = new DllNotFoundException("libcudart.so.13"), LoadsNothing = loadsNothing };

        Make(calls, stockCurrent: false).TryRegister();

        Assert.Equal(marked, LinMlTensorRtRtxRegistrationRecord.OutdatedStockLoaded);
    }

    [Fact]
    public void An_outdated_runtime_changes_the_engine_fingerprint()
    {
        LinMlTensorRtRtxRegistrationRecord.Reset();
        string pinned = TensorRtRtxProviderConstants.BundledFingerprintVersion;

        Make(new Calls { DevicesAfterRegister = 1 }, stockCurrent: false).TryRegister();

        Assert.Equal(pinned + "+outdated-runtime-1.7.1", TensorRtRtxProviderConstants.BundledFingerprintVersion);
    }

    [Fact]
    public void A_load_that_throws_after_retaining_an_outdated_library_still_marks_the_process()
    {
        LinMlTensorRtRtxRegistrationRecord.Reset();
        var calls = new Calls { LoadThrowsAfterRetaining = new DirectoryNotFoundException("removed during a repair") };

        Assert.Throws<DirectoryNotFoundException>(() => Make(calls, stockCurrent: false).TryRegister());

        Assert.True(LinMlTensorRtRtxRegistrationRecord.OutdatedStockLoaded);
    }

    [Fact]
    public void Retaining_only_another_library_gets_a_tag_no_other_process_shares()
    {
        // The directory reports a runtime version, but the runtime library itself was not loaded.
        static Calls OnlyCuda() => new()
        {
            Retains = ["libcudart.so.13"],
            RegisterThrows = new DllNotFoundException("libtensorrt_rtx.so.1"),
        };

        LinMlTensorRtRtxRegistrationRecord.Reset();
        Make(OnlyCuda(), stockCurrent: false).TryRegister();
        string first = TensorRtRtxProviderConstants.BundledFingerprintVersion;

        LinMlTensorRtRtxRegistrationRecord.Reset();
        Make(OnlyCuda(), stockCurrent: false).TryRegister();

        Assert.Contains("+outdated-runtime-unknown-", first, StringComparison.Ordinal);
        Assert.NotEqual(first, TensorRtRtxProviderConstants.BundledFingerprintVersion);
    }

    [Fact]
    public void The_runtime_version_is_named_only_when_one_versioned_library_is_present()
    {
        string directory = Directory.CreateTempSubdirectory("trt-version-").FullName;
        try
        {
            File.WriteAllText(Path.Join(directory, "libtensorrt_rtx.so.1.7.1"), string.Empty);
            File.WriteAllText(Path.Join(directory, "libtensorrt_rtx_builtins.so.1.6.1"), string.Empty);

            Assert.Equal("1.7.1", LinMlWsl2TensorRtRtxPlugin.ReadRuntimeVersion(directory));

            string alias = Path.Join(directory, "libtensorrt_rtx.so");
            File.WriteAllText(alias, string.Empty);
            Assert.Null(LinMlWsl2TensorRtRtxPlugin.ReadRuntimeVersion(directory));
            File.Delete(alias);

            // A stale file left beside it: the longer name is not necessarily the one that gets loaded.
            File.WriteAllText(Path.Join(directory, "libtensorrt_rtx.so.1.6.1.120"), string.Empty);
            Assert.Null(LinMlWsl2TensorRtRtxPlugin.ReadRuntimeVersion(directory));
            Assert.Null(LinMlWsl2TensorRtRtxPlugin.ReadRuntimeVersion(Path.Join(directory, "missing")));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void Only_the_pinned_runtime_library_is_preloaded_when_it_is_present()
    {
        string[] others = ["/s/libcudart.so.13", "/s/libtensorrt_rtx_builtins.so.1.8.1"];
        string[] stale = ["/s/libtensorrt_rtx.so", "/s/libtensorrt_rtx.so.1.6.1.120", "/s/libtensorrt_rtx.so.1"];

        Assert.Equal(
            [.. others, "/s/libtensorrt_rtx.so.1.8.1"],
            LinMlWsl2TensorRtRtxPlugin.SelectDependencies(
                [.. others, .. stale, "/s/libtensorrt_rtx.so.1.8.1", "/s/plugin.so"], "plugin.so"));
        Assert.Equal(
            [.. others, .. stale],
            LinMlWsl2TensorRtRtxPlugin.SelectDependencies([.. others, .. stale, "/s/plugin.so"], "plugin.so"));
    }

    [Fact]
    public void An_unversioned_runtime_copy_beside_a_versioned_one_leaves_the_version_unknown()
    {
        // Not a link, so it may be any version, and it can be the one the loader binds.
        Assert.Null(LinMlWsl2TensorRtRtxPlugin.IdentifyRuntimeVersion(
            ["/s/libtensorrt_rtx.so", "/s/libtensorrt_rtx.so.1.7.1"]));
        Assert.Equal(
            "1.7.1",
            LinMlWsl2TensorRtRtxPlugin.IdentifyRuntimeVersion(["/s/libcudart.so.13", "/s/libtensorrt_rtx.so.1.7.1"]));
    }

    [Fact]
    public void An_already_registered_build_is_not_registered_again()
    {
        var calls = new Calls { DevicesBefore = 1 };

        LinMlWsl2PluginResult result = Make(calls).TryRegister();

        Assert.Equal(LinMlWsl2PluginStatus.Registered, result.Status);
        Assert.Empty(calls.Registered);
    }

    [Fact]
    public void Missing_stock_libraries_are_reported_with_a_restart_hint()
    {
        LinMlWsl2PluginResult result = Make(new Calls(), stockDirectoryPresent: false).TryRegister();

        Assert.Equal(LinMlWsl2PluginStatus.StockMissing, result.Status);
        Assert.Contains("Restart", result.Hint, StringComparison.Ordinal);
    }

    [Fact]
    public void A_duplicate_registration_that_left_devices_counts_as_registered()
    {
        var calls = new Calls { RegisterThrows = new ArgumentException("already registered"), DevicesAfterThrow = 1 };

        LinMlWsl2PluginResult result = Make(calls).TryRegister();

        Assert.Equal(LinMlWsl2PluginStatus.Registered, result.Status);
    }

    [Fact]
    public async Task Concurrent_callers_register_the_build_once()
    {
        var calls = new Calls { DevicesAfterRegister = 1 };
        LinMlWsl2TensorRtRtxPlugin plugin = Make(calls);

        LinMlWsl2PluginResult[] results = await Task.WhenAll(
            Enumerable.Range(0, 16).Select(_ => Task.Run(plugin.TryRegister)));

        Assert.All(results, r => Assert.Equal(LinMlWsl2PluginStatus.Registered, r.Status));
        Assert.Single(calls.Registered);
    }

    [Fact]
    public void A_stock_plugin_registered_earlier_in_the_process_asks_for_a_restart()
    {
        var calls = new Calls { RegisterThrows = new ArgumentException("already registered with a different path") };

        LinMlWsl2PluginResult result = Make(calls).TryRegister();

        Assert.Equal(LinMlWsl2PluginStatus.Failed, result.Status);
        Assert.Contains("Restart", result.Detail, StringComparison.Ordinal);
    }

    [Fact]
    public void A_build_that_registers_without_devices_fails()
    {
        var calls = new Calls { DevicesAfterRegister = 0 };

        LinMlWsl2PluginResult result = Make(calls).TryRegister();

        Assert.Equal(LinMlWsl2PluginStatus.Failed, result.Status);
        Assert.Contains("no EP devices", result.Detail, StringComparison.Ordinal);
    }

    [Fact]
    public void Wsl_detection_reads_the_interop_file_or_the_kernel_version()
    {
        if (!OperatingSystem.IsLinux())
        {
            return;
        }

        Assert.True(LinuxWsl.IsWsl(static p => p.EndsWith("WSLInterop", StringComparison.Ordinal), static _ => string.Empty));
        Assert.True(LinuxWsl.IsWsl(static p => p == "/proc/version", static _ => "Linux 6.1 microsoft-standard-WSL2"));
        Assert.False(LinuxWsl.IsWsl(static p => p == "/proc/version", static _ => "Linux 6.8 generic"));
    }

    [Fact]
    public void Gpu_passthrough_needs_the_dxg_device_and_the_projected_cuda_library()
    {
        if (!OperatingSystem.IsLinux())
        {
            return;
        }

        Assert.True(LinuxWsl.HasNvidiaGpuPassthrough(static _ => true));
        Assert.False(LinuxWsl.HasNvidiaGpuPassthrough(static p => p == "/dev/dxg"));
        Assert.False(LinuxWsl.HasNvidiaGpuPassthrough(static p => p.EndsWith("libcuda.so.1", StringComparison.Ordinal)));
    }

    internal static LinMlWsl2TensorRtRtxPlugin WslRegistrationFails() =>
        Make(new Calls { RegisterThrows = new DllNotFoundException("libcudart.so.13") });

    internal static LinMlWsl2TensorRtRtxPlugin NotWsl() => Make(new Calls(), isWsl: false);

    internal static LinMlWsl2TensorRtRtxPlugin Wsl(
        int devices,
        bool patchedPresent = true,
        bool stockDirectoryPresent = true,
        bool stockCurrent = true,
        Calls? calls = null,
        Func<bool>? stockCurrentNow = null) =>
        Make(
            calls ?? new Calls { DevicesBefore = devices },
            patchedPresent: patchedPresent,
            stockDirectoryPresent: stockDirectoryPresent,
            stockCurrent: stockCurrent,
            stockCurrentNow: stockCurrentNow);

    private static LinMlWsl2TensorRtRtxPlugin Make(
        Calls calls,
        bool isWsl = true,
        bool patchedPresent = true,
        bool stockDirectoryPresent = true,
        bool stockCurrent = true,
        Func<bool>? stockCurrentNow = null,
        string? runtimeVersion = "1.7.1") =>
        new(
            Root,
            () => isWsl,
            path => path.EndsWith("libonnxruntime_providers_nv_tensorrt_rtx.so", StringComparison.Ordinal)
                ? patchedPresent
                : (stockCurrentNow?.Invoke() ?? stockCurrent) && path.EndsWith("libtensorrt_rtx.so.1.8.1", StringComparison.Ordinal),
            _ => stockDirectoryPresent,
            calls.Register,
            calls.DeviceCount,
            calls.Load,
            _ => runtimeVersion);

    internal sealed class Calls
    {
        public int DevicesBefore { get; init; }

        public int DevicesAfterRegister { get; init; }

        public Exception? RegisterThrows { get; set; }

        public int DevicesAfterThrow { get; init; }

        private bool _threw;

        public List<(string Name, string Path)> Registered { get; } = [];

        public List<string> LoadedFrom { get; } = [];

        public bool LoadedBeforeRegister { get; private set; }

        public bool LoadsNothing { get; init; }

        public Exception? LoadThrowsAfterRetaining { get; init; }

        public string[] Retains { get; init; } = ["libtensorrt_rtx.so.1.7.1"];

        public void Load(string directory, string pluginFileName, Action<string> retained)
        {
            LoadedFrom.Add(directory);
            foreach (string name in LoadsNothing ? [] : Retains)
            {
                retained(Path.Join(directory, name));
            }

            if (LoadThrowsAfterRetaining is not null)
            {
                throw LoadThrowsAfterRetaining;
            }
        }

        public void Register(string name, string path)
        {
            LoadedBeforeRegister = LoadedFrom.Count > 0;
            if (RegisterThrows is not null)
            {
                _threw = true;
                throw RegisterThrows;
            }

            _threw = false;
            Registered.Add((name, path));
        }

        public int DeviceCount() => _threw ? DevicesAfterThrow : Registered.Count > 0 ? DevicesAfterRegister : DevicesBefore;
    }
}
