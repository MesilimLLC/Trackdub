using System.Reflection;
using LinML.Catalog;
using Trackdub.Inference.Onnx.ExecutionProviders.LinMl;
using Trackdub.Inference.Runtime.TensorRtRtx;

namespace Trackdub.Inference.Tests;

/// <summary>
/// Linux installs the plugin through LinML.Catalog rather than the manifest, so its pin must
/// match ours. The catalog keeps its package specs internal, hence the reflection.
/// </summary>
[System.Runtime.Versioning.SupportedOSPlatform("linux")]
public sealed class LinMlTensorRtRtxPinTests
{
    [Fact]
    public void LinMl_catalog_plugin_version_matches_the_pinned_version() =>
        Assert.Equal(TensorRtRtxProviderConstants.BundledVersionLinux, SpecValue("TensorrtRtx", "Version"));

    [Fact]
    public void LinMl_catalog_runtime_marker_matches_the_pinned_runtime() =>
        Assert.Equal(
            $"libtensorrt_rtx.so.{TensorRtRtxProviderConstants.BundledTrtRtxRuntimeVersionLinux}",
            SpecValue("TensorrtRtx", "VersionMarkerFile"));

    [Fact]
    public void Wsl2_install_hint_names_the_build_LinML_ships() =>
        Assert.Contains(
            $"ep-trt-rtx-wsl2-{SpecValue("TensorrtRtxWsl2", "Version")}",
            LinMlWsl2TensorRtRtxPlugin.InstallHint,
            StringComparison.Ordinal);

    private static string SpecValue(string specName, string propertyName)
    {
        const BindingFlags Statics = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static;
        Type type = typeof(ExecutionProviderCatalog).Assembly.GetType("LinML.Catalog.KnownPlugins", throwOnError: true)!;
        object spec = (type.GetProperty(specName, Statics)?.GetValue(null) ?? type.GetField(specName, Statics)?.GetValue(null))
            ?? throw new InvalidOperationException($"LinML.Catalog has no package spec named {specName}.");
        return (string)spec.GetType().GetProperty(propertyName)!.GetValue(spec)!;
    }
}
