using Trackdub.Inference.Runtime.TensorRtRtx;

namespace Trackdub.Inference.Tests;

public sealed class TensorRtRtxRegistrationLedgerTests
{
    [Fact]
    public void The_first_registration_and_the_runtime_it_loaded_are_kept()
    {
        string onDisk = "1.7.1";
        var ledger = new TensorRtRtxRegistrationLedger(_ => onDisk);

        ledger.Record(TensorRtRtxRegistrationSource.Wsl2Plugin, "/wsl2.so");
        onDisk = "1.8.1";
        TensorRtRtxRegistration current = ledger.Record(TensorRtRtxRegistrationSource.DirectoryOverride, "/override.so");

        Assert.Equal(new(TensorRtRtxRegistrationSource.Wsl2Plugin, "/wsl2.so", "1.7.1"), current);
    }

    [Fact]
    public void An_unattributed_record_gives_way_to_the_bootstrap_that_registered()
    {
        var ledger = new TensorRtRtxRegistrationLedger(static _ => "1.8.1");

        ledger.Record(TensorRtRtxRegistrationSource.Unattributed, libraryPath: null);
        ledger.Record(TensorRtRtxRegistrationSource.DirectoryOverride, "/override.so");
        ledger.Record(TensorRtRtxRegistrationSource.Unattributed, libraryPath: null);

        Assert.Equal(TensorRtRtxRegistrationSource.DirectoryOverride, ledger.Current?.Source);
    }

    [Fact]
    public void The_active_fingerprint_follows_the_loaded_runtime()
    {
        string pinned = TensorRtRtxProviderConstants.BundledTrtRtxRuntimeVersion;

        Assert.Equal(TensorRtRtxProviderConstants.BundledFingerprintVersion, Active(registered: false));
        Assert.Equal(TensorRtRtxProviderConstants.BundledFingerprintVersion, Active(registered: true, pinned));
        Assert.Contains("+trt-rtx-1.7.1", Active(registered: true, "1.7.1"), StringComparison.Ordinal);
        Assert.Null(Active(registered: true, runtimeVersion: null));

        static string? Active(bool registered, string? runtimeVersion = null) =>
            TensorRtRtxProviderConstants.ActiveFingerprintVersionFor(
                registered ? new(TensorRtRtxRegistrationSource.Catalog, "/plugin.so", runtimeVersion) : null);
    }

    [Fact]
    public void On_Linux_the_loaded_runtime_is_read_instead_of_the_one_beside_the_plugin()
    {
        string? version = TensorRtRtxLoadedRuntime.ReadVersion(
            "/override/plugin.so",
            isWindows: false,
            static () => ["/stock/libtensorrt_rtx.so.1.7.1"],
            static _ => true,
            static path => path.StartsWith("/stock", StringComparison.Ordinal) ? "1.7.1" : "1.8.1");

        Assert.Equal("1.7.1", version);
    }

    [Fact]
    public void Two_loaded_runtime_versions_are_not_guessed_between()
    {
        string? version = TensorRtRtxLoadedRuntime.ReadVersion(
            "/override/plugin.so",
            isWindows: false,
            static () => ["/stock/libtensorrt_rtx.so.1.7.1", "/override/libtensorrt_rtx.so.1.8.1"],
            static _ => true,
            TensorRtRtxLoadedRuntime.VersionFromFileName);

        Assert.Null(version);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void The_runtime_beside_the_plugin_is_read_when_none_is_loaded(bool isWindows)
    {
        Assert.Equal("1.8.1", Read(present: true));
        Assert.Null(Read(present: false));

        string? Read(bool present) => TensorRtRtxLoadedRuntime.ReadVersion(
            Path.Join("bundle", "plugin"), isWindows, static () => [], _ => present, static _ => "1.8.1");
    }

    [Theory]
    [InlineData("/x/libtensorrt_rtx.so.1.7.1", true, "1.7.1")]
    [InlineData("/x/libtensorrt_rtx.so.1", true, null)]
    [InlineData("/x/tensorrt_rtx_1_8.dll", true, null)]
    [InlineData("/x/libtensorrt_onnxparser_rtx.so.1.8.1", false, "1.8.1")]
    public void Runtime_libraries_are_recognized_by_name(string path, bool isRuntime, string? version)
    {
        Assert.Equal(isRuntime, TensorRtRtxLoadedRuntime.IsRuntimeLibrary(path));
        Assert.Equal(version, TensorRtRtxLoadedRuntime.VersionFromFileName(path));
    }
}
