using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed class AppleBackendIdentityTests
{
    [Fact]
    public void ExecutionProviderKind_DoesNotContainAppleNative()
    {
        string[] names = Enum.GetNames<ExecutionProviderKind>();
        Assert.DoesNotContain(names, name => name.Contains("Apple", StringComparison.OrdinalIgnoreCase));
        Assert.Contains(nameof(ExecutionProviderKind.CoreMl), names);
    }

    [Fact]
    public void AppleNative_WithNullVerifiedAcceleration_IsValidAcrossPlanSummaryAndEvidence()
    {
        var plan = new StageRuntimePlan
        {
            Stage = RuntimeStage.Asr,
            Status = StageRuntimePlanStatus.Ready,
            ModelId = "apple/speech-analyzer-en",
            EngineFamily = "speech-analyzer",
            BackendId = RuntimeBackendIds.AppleNative,
            BackendVersion = "macOS-27.3/asset-3100.53002.200000",
            RequestedAcceleration = RuntimeAccelerationKind.Automatic,
            PlannedAcceleration = RuntimeAccelerationKind.Ane,
            VerifiedAcceleration = null,
            ExecutionVerificationLevel = RuntimeExecutionVerificationLevels.AssetMetadataOnly,
        };

        Assert.Equal(RuntimeBackendIds.AppleNative, plan.BackendId);
        Assert.Null(plan.VerifiedAcceleration);
        Assert.Null(plan.ExecutionProvider);

        var summary = new StageRuntimeExecutionSummary(
            RequestedProvider: "apple-native",
            SelectedProvider: "apple-native",
            ModelId: plan.ModelId,
            BackendId: RuntimeBackendIds.AppleNative,
            BackendVersion: plan.BackendVersion,
            RequestedAcceleration: RuntimeAccelerationKind.Automatic,
            PlannedAcceleration: RuntimeAccelerationKind.Ane,
            VerifiedAcceleration: null,
            ExecutionVerificationLevel: RuntimeExecutionVerificationLevels.AssetMetadataOnly);

        Assert.Equal(RuntimeBackendIds.AppleNative, summary.BackendId);
        Assert.Null(summary.VerifiedAcceleration);
        Assert.Equal(RuntimeAccelerationKind.Ane, summary.PlannedAcceleration);
    }

    [Theory]
    [InlineData(RuntimeExecutionVerificationLevels.AssetMetadataOnly, RuntimeAccelerationKind.Ane)]
    [InlineData(RuntimeExecutionVerificationLevels.CompilePlanOnly, RuntimeAccelerationKind.Gpu)]
    public void AssetAndMlComputePlanEvidence_MapOnlyToPlannedAccelerationNeverVerified(
        string verificationLevel,
        RuntimeAccelerationKind planned)
    {
        RuntimeAccelerationEvidence evidence = RuntimeAccelerationEvidence.FromPlannedEvidence(
            requestedAcceleration: RuntimeAccelerationKind.Automatic,
            plannedAcceleration: planned,
            verificationLevel: verificationLevel,
            detail: "Static compile or asset metadata only.");

        Assert.Equal(planned, evidence.PlannedAcceleration);
        Assert.Null(evidence.VerifiedAcceleration);
        Assert.True(evidence.HasConsistentVerification);
        Assert.False(RuntimeExecutionVerificationLevels.IsRuntimeVerified(evidence.VerificationLevel));

        var inconsistent = evidence with { VerifiedAcceleration = planned };
        Assert.False(inconsistent.HasConsistentVerification);
    }

    [Fact]
    public void UmaCapacityOrAdmissionTelemetry_CannotSetVerifiedAcceleration()
    {
        RuntimeAccelerationEvidence umaEvidence = RuntimeAccelerationEvidence.FromUmaTelemetryOnly(
            requestedAcceleration: RuntimeAccelerationKind.Automatic,
            detail: "Apple Silicon 16 GiB unified RAM admission budget.");

        Assert.Null(umaEvidence.PlannedAcceleration);
        Assert.Null(umaEvidence.VerifiedAcceleration);
        Assert.Equal(RuntimeExecutionVerificationLevels.Unverified, umaEvidence.VerificationLevel);
        Assert.True(umaEvidence.HasConsistentVerification);

        var invalidClaim = umaEvidence with { VerifiedAcceleration = RuntimeAccelerationKind.Gpu };
        Assert.False(invalidClaim.HasConsistentVerification);
    }

    [Fact]
    public void SmokeVerdictKey_PreservesLegacyOnnxStableStringsAndSeparatesNativeBackends()
    {
        var legacy = new SmokeVerdictKey(
            ModelSha256: "ABC123",
            ExecutionProvider: ExecutionProviderKind.CoreMl,
            GpuArchitecture: NvidiaGpuArchitectureBucket.Unknown,
            DriverVersion: "macOS-27.3",
            TrtRtxEpVersion: null,
            OrtRuntimeVersion: "1.24.0");

        Assert.Equal("abc123|CoreMl", legacy.EntryId);
        Assert.Equal("Unknown|macOS-27.3|unknown|1.24.0", legacy.EnvironmentFingerprint);
        Assert.Equal("abc123|CoreMl|Unknown|macOS-27.3|unknown|1.24.0", legacy.ToStableString());

        var explicitOnnx = legacy with { BackendId = RuntimeBackendIds.Onnx };
        Assert.Equal(legacy.ToStableString(), explicitOnnx.ToStableString());

        var nativeAsset = new SmokeVerdictKey(
            ModelSha256: null,
            ExecutionProvider: ExecutionProviderKind.CoreMl,
            GpuArchitecture: NvidiaGpuArchitectureBucket.Unknown,
            DriverVersion: "macOS-27.3",
            TrtRtxEpVersion: null,
            OrtRuntimeVersion: null,
            BackendId: RuntimeBackendIds.AppleNative,
            BackendVersion: "speech-3100.53002.200000",
            VerifiedAcceleration: null,
            ExecutionVerificationLevel: RuntimeExecutionVerificationLevels.AssetMetadataOnly);

        Assert.NotEqual(legacy.ToStableString(), nativeAsset.ToStableString());
        Assert.StartsWith("apple-native|os-asset|CoreMl|unverified|AssetMetadataOnly|", nativeAsset.ToStableString(), StringComparison.Ordinal);
        Assert.EndsWith("|speech-3100.53002.200000", nativeAsset.EnvironmentFingerprint, StringComparison.Ordinal);

        var nativeVerifiedGpu = nativeAsset with
        {
            VerifiedAcceleration = RuntimeAccelerationKind.Gpu,
            ExecutionVerificationLevel = RuntimeExecutionVerificationLevels.RuntimeAttested,
        };
        Assert.Equal(nativeAsset.EnvironmentFingerprint, nativeVerifiedGpu.EnvironmentFingerprint);
        Assert.NotEqual(nativeAsset.EntryId, nativeVerifiedGpu.EntryId);
        Assert.NotEqual(nativeAsset.ToStableString(), nativeVerifiedGpu.ToStableString());
    }

    [Fact]
    public void StageRuntimeExecutionSummary_PreservesPr886RequestedSelectedAndFallbackDetails()
    {
        var whisperFallback = new StageRuntimeExecutionSummary(
            RequestedProvider: "coreml",
            SelectedProvider: "cpu",
            ModelId: "openai/whisper-large-v3-turbo",
            ModelAlias: "whisper-large-v3-turbo",
            ModelVariant: "default",
            BootstrapDetail: "CoreML disabled by macOS 27 Whisper guard; fell back to CPU.",
            BackendId: RuntimeBackendIds.Onnx,
            RequestedAcceleration: RuntimeAccelerationKind.Gpu,
            VerifiedAcceleration: RuntimeAccelerationKind.Cpu,
            ExecutionVerificationLevel: RuntimeExecutionVerificationLevels.SelectedProviderOnly);

        Assert.Equal("coreml", whisperFallback.RequestedProvider);
        Assert.Equal("cpu", whisperFallback.SelectedProvider);
        Assert.Contains("macOS 27 Whisper guard", whisperFallback.BootstrapDetail);
        Assert.Equal(RuntimeBackendIds.Onnx, whisperFallback.BackendId);
    }
}
