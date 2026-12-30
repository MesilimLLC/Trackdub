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

        Assert.Null(actual);
    }

    [Fact]
    public void ResolveActualProvider_CompilePlanOnlyGpuListed_DoesNotClaimGpuOrCpu()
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

        Assert.Null(actual);
    }

    [Fact]
    public void ResolveActualProvider_CompilePlanOnlyAutomatic_DoesNotClaimAcceleratorOrCpu()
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

        Assert.Null(actual);
    }

    [Fact]
    public void ResolveActualProvider_EnforcedCpuRequest_ReportsCpu()
    {
        var accel = new AppleWorkerAccelerationEvidence(
            Requested: "cpu",
            Planned: "ane+gpu+cpu",
            Verified: null,
            VerificationLevel: RuntimeExecutionVerificationLevels.CompilePlanOnly,
            Detail: "plan");

        string? actual = AppleNativeExecutionReporting.ResolveActualProvider(
            inferenceSucceeded: true,
            requestedAcceleration: "cpu",
            accel: accel,
            cpuOnlyConfigurationEnforced: true);

        Assert.Equal("cpu", actual);
    }

    [Fact]
    public void ResolveActualProvider_SpeechAnalyzerCpuRequest_DoesNotClaimCpu()
    {
        var accel = new AppleWorkerAccelerationEvidence(
            Requested: "cpu",
            Planned: "ane_and_bnns_asset_metadata",
            Verified: null,
            VerificationLevel: RuntimeExecutionVerificationLevels.AssetMetadataOnly,
            Detail: "asset");

        string? actual = AppleNativeExecutionReporting.ResolveActualProvider(
            inferenceSucceeded: true,
            requestedAcceleration: "cpu",
            accel: accel);

        Assert.Null(actual);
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
    public void ResolveActualProvider_NpuRequest_UsesNormalizedAneToken()
    {
        var accel = new AppleWorkerAccelerationEvidence(
            Requested: "npu",
            Planned: "ane+cpu",
            Verified: null,
            VerificationLevel: RuntimeExecutionVerificationLevels.SelectedProviderOnly,
            Detail: "selected");

        string? actual = AppleNativeExecutionReporting.ResolveActualProvider(
            inferenceSucceeded: true,
            requestedAcceleration: "npu",
            accel: accel);

        Assert.Equal("ane", actual);
    }

    [Fact]
    public void TryBuildUnavailableAccelerationCaveat_DescribesMissingGpuRoute()
    {
        string? caveat = AppleNativeExecutionReporting.TryBuildUnavailableAccelerationCaveat(
            "ane",
            "cpu",
            RuntimeExecutionVerificationLevels.CompilePlanOnly);
        Assert.NotNull(caveat);
        Assert.Contains("unavailable", caveat, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("cpu", caveat, StringComparison.Ordinal);
        Assert.Contains("CompilePlanOnly", caveat, StringComparison.Ordinal);
    }

    [Fact]
    public void TryBuildUnavailableAccelerationCaveat_RecognizesSpeechAnalyzerAneMetadata()
    {
        string? caveat = AppleNativeExecutionReporting.TryBuildUnavailableAccelerationCaveat(
            "ane",
            "ane_and_bnns_asset_metadata",
            RuntimeExecutionVerificationLevels.AssetMetadataOnly);

        Assert.Null(caveat);
    }

    [Fact]
    public void TryBuildUnavailableAccelerationCaveat_MissingPlan_DoesNotClaimHardwareUnavailable()
    {
        string? caveat = AppleNativeExecutionReporting.TryBuildUnavailableAccelerationCaveat(
            "ane",
            plannedAcceleration: null,
            RuntimeExecutionVerificationLevels.Unverified);

        Assert.NotNull(caveat);
        Assert.Contains("could not be checked", caveat, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("unavailable on this host", caveat, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("CompilePlanOnly", caveat, StringComparison.Ordinal);
    }

    [Fact]
    public void TryBuildUnavailableAccelerationCaveat_AssetMetadata_DoesNotClaimGpuUnavailable()
    {
        string? caveat = AppleNativeExecutionReporting.TryBuildUnavailableAccelerationCaveat(
            "gpu",
            "ane_and_bnns_asset_metadata",
            RuntimeExecutionVerificationLevels.AssetMetadataOnly);

        Assert.Null(caveat);
    }
}
