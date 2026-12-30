using Trackdub.Domain;
using Trackdub.Inference.Apple;

namespace Trackdub.Inference.Apple.Tests;

public sealed class AppleNativeExecutionReportingTests
{
    [Theory]
    [InlineData("cpu", "automatic", "automatic")]
    [InlineData("cpu", "gpu", "gpu")]
    [InlineData("coreml", "ane", "coreml")]
    public void ResolveRequestedProvider_PrefersExplicitProvider(string provider, string accel, string expected)
    {
        Assert.Equal(expected, AppleNativeExecutionReporting.ResolveRequestedProvider(provider, accel));
    }

    [Fact]
    public void ResolveActualProvider_CompilePlanOnlyCpu_DoesNotClaimRequestedGpu()
    {
        var accel = new AppleWorkerAccelerationEvidence(
            Requested: "gpu",
            Planned: "cpu",
            Verified: null,
            VerificationLevel: RuntimeExecutionVerificationLevels.CompilePlanOnly,
            Detail: "plan");

        string? actual = AppleNativeExecutionReporting.ResolveActualProvider(
            inferenceSucceeded: true,
            requestedAcceleration: "gpu",
            accel: accel);

        Assert.Equal("cpu", actual);
    }

    [Fact]
    public void ResolveActualProvider_CompilePlanOnlyGpuListed_DoesNotClaimGpu()
    {
        var accel = new AppleWorkerAccelerationEvidence(
            Requested: "gpu",
            Planned: "gpu+cpu",
            Verified: null,
            VerificationLevel: RuntimeExecutionVerificationLevels.CompilePlanOnly,
            Detail: "plan");

        string? actual = AppleNativeExecutionReporting.ResolveActualProvider(
            inferenceSucceeded: true,
            requestedAcceleration: "gpu",
            accel: accel);

        Assert.Equal("cpu", actual);
    }

    [Fact]
    public void ResolveActualProvider_CompilePlanOnlyAutomatic_DoesNotClaimAccelerator()
    {
        var accel = new AppleWorkerAccelerationEvidence(
            Requested: "automatic",
            Planned: "ane+gpu+cpu",
            Verified: null,
            VerificationLevel: RuntimeExecutionVerificationLevels.CompilePlanOnly,
            Detail: "plan");

        string? actual = AppleNativeExecutionReporting.ResolveActualProvider(
            inferenceSucceeded: true,
            requestedAcceleration: "automatic",
            accel: accel);

        Assert.Equal("cpu", actual);
    }

    [Fact]
    public void ResolveActualProvider_RuntimeVerified_UsesVerifiedToken()
    {
        var accel = new AppleWorkerAccelerationEvidence(
            Requested: "gpu",
            Planned: "gpu+cpu",
            Verified: "gpu",
            VerificationLevel: RuntimeExecutionVerificationLevels.RuntimeAttested,
            Detail: "verified");

        string? actual = AppleNativeExecutionReporting.ResolveActualProvider(
            inferenceSucceeded: true,
            requestedAcceleration: "gpu",
            accel: accel);

        Assert.Equal("gpu", actual);
    }

    [Fact]
    public void TryBuildUnavailableAccelerationCaveat_DescribesMissingGpuRoute()
    {
        string? caveat = AppleNativeExecutionReporting.TryBuildUnavailableAccelerationCaveat("ane", "cpu");
        Assert.NotNull(caveat);
        Assert.Contains("unavailable", caveat, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("cpu", caveat, StringComparison.Ordinal);
    }
}
