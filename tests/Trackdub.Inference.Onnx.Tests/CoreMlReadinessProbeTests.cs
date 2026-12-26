using System.Runtime.Versioning;
using Trackdub.Inference.Onnx.ExecutionProviders.Mac;

namespace Trackdub.Inference.Onnx.Tests;

[SupportedOSPlatform("macos10.15")]
public sealed class CoreMlReadinessProbeTests
{
    [Fact]
    public async Task ProbeAsync_OnMacOs_VerifiesNativeProviderAndCpuFallbackDisabledSmoke()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Core ML readiness is macOS-only.");

        var probe = new CoreMlReadinessProbe();
        CoreMlReadinessReport report = await probe.ProbeAsync(TestContext.Current.CancellationToken);
        CoreMlReadinessReport cached = await probe.ProbeAsync(TestContext.Current.CancellationToken);

        Assert.Same(report, cached);
        Assert.True(report.IsSupportedPlatform);
        Assert.True(report.IsReady, report.Detail);
        Assert.True(report.IsOrtProviderListed, report.Detail);
        Assert.True(report.CanAppendSessionOptions, report.Detail);
        Assert.True(report.SmokeTestPassed, report.Detail);
    }
}
