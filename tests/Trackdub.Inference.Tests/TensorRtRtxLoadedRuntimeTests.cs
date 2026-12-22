using Trackdub.Inference.Runtime.TensorRtRtx;

namespace Trackdub.Inference.Tests;

[Collection(LinMlTensorRtRtxRegistrationRecordCollection.Name)]
public sealed class TensorRtRtxLoadedRuntimeTests
{
    [Fact]
    public void The_first_directory_registration_is_kept()
    {
        TensorRtRtxDirectoryRegistration? previous = TensorRtRtxDirectoryRegistration.Current;
        try
        {
            TensorRtRtxDirectoryRegistration.SetForTesting(new("/first/plugin.so", "1.7.1"));
            TensorRtRtxDirectoryRegistration.Record("/second/plugin.so");

            Assert.Equal(new("/first/plugin.so", "1.7.1"), TensorRtRtxDirectoryRegistration.Current);
        }
        finally
        {
            TensorRtRtxDirectoryRegistration.SetForTesting(previous);
        }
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
                registered ? new("/plugin.so", runtimeVersion) : null);
    }

    [Theory]
    [InlineData(false, new[] { "1.7.1" }, "1.7.1")]
    [InlineData(false, new[] { "1.7.1", "1.8.1" }, null)]
    [InlineData(false, new string[0], null)]
    [InlineData(true, new string[0], "1.8.1")]
    [InlineData(true, new[] { "1.8.1" }, "1.8.1")]
    [InlineData(true, new[] { "1.7.1" }, null)]
    [InlineData(true, null, null)]
    [InlineData(false, null, null)]
    public void The_version_is_known_only_when_every_runtime_in_play_agrees(bool isWindows, string[]? loaded, string? expected)
    {
        string plugin = Path.Join("bundle", "plugin");

        string? version = TensorRtRtxLoadedRuntime.ReadVersion(
            plugin, isWindows, () => loaded, static path => path.StartsWith("bundle", StringComparison.Ordinal) ? "1.8.1" : path);

        Assert.Equal(expected, version);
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
