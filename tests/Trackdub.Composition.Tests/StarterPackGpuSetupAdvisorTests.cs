using Trackdub.Composition.StarterPacks;
using Trackdub.Contracts;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Contracts.StarterPacks;
using Trackdub.Domain;
using Trackdub.Domain.StageRuns;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Composition.Tests;

public sealed class StarterPackGpuSetupAdvisorTests
{
    [Fact]
    public void ResolveRecommendedRuntimeKind_prefers_tensorrt_for_nvidia_hardware()
    {
        var hardware = new HardwareProfile(
            "windows",
            "x64",
            HasGpu: true,
            GpuDescription: "NVIDIA GeForce RTX 5070");

        var stages = new[]
        {
            CreateStage("vad", "directml", "cpu"),
        };

        StarterPackGpuRuntimeKind kind =
            StarterPackGpuSetupAdvisor.ResolveRecommendedRuntimeKind(hardware, stages);

        Assert.Equal(StarterPackGpuRuntimeKind.NvidiaTensorRtRtx, kind);
    }

    [Fact]
    public void ResolveRecommendedRuntimeKind_prefers_amdgpu_for_windows_amd_hardware()
    {
        var hardware = new HardwareProfile(
            "windows",
            "x64",
            HasGpu: true,
            GpuDescription: "AMD Radeon RX 7900 XTX");

        var stages = new[]
        {
            CreateStage("vad", "directml", "cpu"),
        };

        StarterPackGpuRuntimeKind kind =
            StarterPackGpuSetupAdvisor.ResolveRecommendedRuntimeKind(hardware, stages);

        Assert.Equal(StarterPackGpuRuntimeKind.AmdGpu, kind);
    }

    [Fact]
    public void ResolveRecommendedRuntimeKind_prefers_migraphx_for_linux_amd_hardware()
    {
        var hardware = new HardwareProfile(
            "linux",
            "x64",
            HasGpu: true,
            GpuDescription: "AMD Radeon RX 7900 XTX");

        var stages = new[]
        {
            CreateStage("vad", "directml", "cpu"),
        };

        StarterPackGpuRuntimeKind kind =
            StarterPackGpuSetupAdvisor.ResolveRecommendedRuntimeKind(hardware, stages);

        Assert.Equal(StarterPackGpuRuntimeKind.AmdMigraphx, kind);
    }

    [Fact]
    public void ResolveRecommendedRuntimeKind_keeps_explicit_migraphx_pin_as_legacy()
    {
        var hardware = new HardwareProfile(
            "windows",
            "x64",
            HasGpu: true,
            GpuDescription: "AMD Radeon RX 7900 XTX");

        var stages = new[]
        {
            CreateStage("vad", "migraphx", "cpu"),
        };

        StarterPackGpuRuntimeKind kind =
            StarterPackGpuSetupAdvisor.ResolveRecommendedRuntimeKind(hardware, stages);

        Assert.Equal(StarterPackGpuRuntimeKind.AmdMigraphx, kind);
    }

    [Fact]
    public void ResolveRecommendedRuntimeKind_prefers_openvino_for_intel_hardware()
    {
        var hardware = new HardwareProfile(
            "windows",
            "x64",
            HasGpu: true,
            GpuDescription: "Intel(R) Arc(TM) A770 Graphics");

        StarterPackGpuRuntimeKind kind = StarterPackGpuSetupAdvisor.ResolveRecommendedRuntimeKind(
            hardware,
            [CreateStage("vad", "directml", "cpu")]);

        Assert.Equal(StarterPackGpuRuntimeKind.IntelOpenVino, kind);
    }

    [Fact]
    public void ResolveRecommendedRuntimeKind_prefers_qnn_for_qualcomm_hardware()
    {
        var hardware = new HardwareProfile(
            "windows",
            "arm64",
            HasGpu: true,
            GpuDescription: "Qualcomm Adreno GPU");

        StarterPackGpuRuntimeKind kind = StarterPackGpuSetupAdvisor.ResolveRecommendedRuntimeKind(
            hardware,
            [CreateStage("vad", "directml", "cpu")]);

        Assert.Equal(StarterPackGpuRuntimeKind.QualcommQnn, kind);
    }

    [Fact]
    public void BuildCompatibilityWarnings_lists_runtime_plan_for_runnable_stages()
    {
        var report = new StarterPackCompatibilityReport(
            "premium",
            "default",
            "balanced_gpu",
            [
                CreateStage("silero-vad", "trt-rtx", "directml", resolvedVariant: "fp16", fallbackApplied: true, reason: "native_cuda_disabled_on_windows"),
                CreateStage("phi-4-mini", "trt-rtx", "trt-rtx", resolvedVariant: "gpu-int4", fallbackApplied: false, reason: null),
            ],
            AllStagesRunnable: true,
            AnyFallbackApplied: true);

        IReadOnlyList<string>? warnings = StarterPackPresentationService.BuildCompatibilityWarnings(report, gpuSetup: null);

        Assert.NotNull(warnings);
        Assert.Equal("Runtime plan", warnings![0]);
        Assert.Contains("silero-vad: fp16 on directml", warnings);
        Assert.Contains("phi-4-mini: gpu-int4 on trt-rtx", warnings);
        Assert.DoesNotContain(warnings, line => line.Contains("Native CUDA", StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public void BuildCompatibilityWarnings_suppresses_per_stage_lines_when_gpu_setup_present()
    {
        var gpuSetup = new StarterPackGpuSetupHint(
            StarterPackGpuRuntimeKind.NvidiaTensorRtRtx,
            CanInstall: true,
            RequiresGpuVariantOptimization: false,
            GpuFallbackStageCount: 3);

        IReadOnlyList<string>? warnings = StarterPackPresentationService.BuildCompatibilityWarnings(
            new StarterPackCompatibilityReport(
                "premium",
                "default",
                "balanced_gpu",
                [CreateStage("vad", "directml", "cpu")],
                AllStagesRunnable: true,
                AnyFallbackApplied: true),
            gpuSetup);

        Assert.Null(warnings);
    }

    [Fact]
    public async Task ResolveAsync_offers_the_tensorrt_rtx_install_to_linux_nvidia_after_a_fallback()
    {
        StarterPackGpuSetupHint? hint = await CreateAdvisor("linux", PluginState())
            .ResolveAsync(CreateReport(CreateStage("vad", "trt-rtx", "cpu")));

        Assert.NotNull(hint);
        Assert.Equal(StarterPackGpuRuntimeKind.NvidiaTensorRtRtx, hint!.RuntimeKind);
        Assert.True(hint.CanInstall);
        Assert.Equal(1, hint.GpuFallbackStageCount);
    }

    [Theory]
    [InlineData("windows")]
    [InlineData("linux")]
    public async Task ResolveAsync_offers_the_missing_plugin_before_anything_falls_back(string operatingSystem)
    {
        StarterPackGpuSetupHint? hint = await CreateAdvisor(operatingSystem, PluginState())
            .ResolveAsync(CreateReport(CreateStage("vad", "directml", "directml", fallbackApplied: false, reason: null)));

        Assert.NotNull(hint);
        Assert.Equal(StarterPackGpuRuntimeKind.NvidiaTensorRtRtx, hint!.RuntimeKind);
        Assert.True(hint.CanInstall);
        Assert.False(hint.RequiresGpuVariantOptimization);
        Assert.Equal(0, hint.GpuFallbackStageCount);
    }

    [Fact]
    public async Task ResolveAsync_keeps_the_variant_nudge_when_it_also_offers_the_missing_plugin()
    {
        StarterPackGpuSetupHint? hint = await CreateAdvisor("windows", PluginState())
            .ResolveAsync(CreateReport(CreateStage("vad", "directml", "directml", reason: "variant_not_installed")));

        Assert.NotNull(hint);
        Assert.Equal(StarterPackGpuRuntimeKind.NvidiaTensorRtRtx, hint!.RuntimeKind);
        Assert.True(hint.CanInstall);
        Assert.True(hint.RequiresGpuVariantOptimization);
        Assert.Equal(0, hint.GpuFallbackStageCount);
    }

    [Theory]
    [InlineData(TensorRtRtxReadinessBlocker.None, true, true)]
    [InlineData(TensorRtRtxReadinessBlocker.GpuVendorMismatch, false, false)]
    [InlineData(TensorRtRtxReadinessBlocker.EpRegisterFailed, false, true)]
    public async Task ResolveAsync_stays_quiet_without_a_fallback_unless_the_plugin_is_missing(
        TensorRtRtxReadinessBlocker blocker,
        bool isReady,
        bool isEligible)
    {
        StarterPackGpuSetupHint? hint = await CreateAdvisor("windows", PluginState(blocker, isReady, isEligible))
            .ResolveAsync(CreateReport(CreateStage("vad", "directml", "directml", fallbackApplied: false, reason: null)));

        Assert.Null(hint);
    }

    [Fact]
    public async Task ResolveAsync_makes_no_offer_without_a_local_compatibility_report()
    {
        Assert.Null(await CreateAdvisor("windows", PluginState()).ResolveAsync(compatibilityReport: null));
    }

    [Fact]
    public async Task ResolveAsync_makes_no_early_offer_when_the_probe_fails()
    {
        StarterPackGpuSetupHint? hint = await CreateThrowingAdvisor(new InvalidOperationException("probe failed"))
            .ResolveAsync(CreateReport(CreateStage("vad", "directml", "directml", fallbackApplied: false, reason: null)));

        Assert.Null(hint);
    }

    [Fact]
    public async Task ResolveAsync_cannot_install_after_a_fallback_when_the_probe_fails()
    {
        StarterPackGpuSetupHint? hint = await CreateThrowingAdvisor(new InvalidOperationException("probe failed"))
            .ResolveAsync(CreateReport(CreateStage("asr", "trt-rtx", "cpu")));

        Assert.NotNull(hint);
        Assert.False(hint.CanInstall);
        Assert.Equal(1, hint.GpuFallbackStageCount);
    }

    [Fact]
    public async Task ResolveAsync_still_propagates_cancellation_from_the_probe()
    {
        StarterPackGpuSetupAdvisor advisor = CreateThrowingAdvisor(new OperationCanceledException());

        await Assert.ThrowsAsync<OperationCanceledException>(() => advisor.ResolveAsync(
            CreateReport(CreateStage("vad", "directml", "directml", fallbackApplied: false, reason: null))));
    }

    private static StarterPackGpuSetupAdvisor CreateThrowingAdvisor(Exception failure) =>
        new(
            new FixedHardware(new HardwareProfile(
                "windows", "x64", HasGpu: true, GpuDescription: "NVIDIA GeForce RTX 5070")),
            tensorRtRtxReadiness: new ThrowingTensorRtRtxReadiness(failure));

    private sealed class ThrowingTensorRtRtxReadiness(Exception failure) : ITensorRtRtxRuntimeReadinessService
    {
        public Task<TensorRtRtxRuntimeReadinessSnapshot> ProbeAsync(
            bool allowProviderDownloads,
            CancellationToken cancellationToken = default) =>
            Task.FromException<TensorRtRtxRuntimeReadinessSnapshot>(failure);
    }

    private static StarterPackGpuSetupAdvisor CreateAdvisor(
        string operatingSystem,
        TensorRtRtxRuntimeReadinessSnapshot snapshot) =>
        new(
            new FixedHardware(new HardwareProfile(
                operatingSystem, "x64", HasGpu: true, GpuDescription: "NVIDIA GeForce RTX 5070")),
            tensorRtRtxReadiness: new FixedTensorRtRtxReadiness(snapshot));

    private static TensorRtRtxRuntimeReadinessSnapshot PluginState(
        TensorRtRtxReadinessBlocker blocker = TensorRtRtxReadinessBlocker.EpNotPresent,
        bool isReady = false,
        bool isEligible = true) =>
        new(
            IsSupportedPlatform: true,
            IsReady: isReady,
            ProviderId: null,
            RouteDisplay: "EP ABI plugin",
            StatusLabel: "status",
            Blocker: blocker,
            Detail: "detail",
            IsHardwareEligible: isEligible,
            IsOrtProviderListed: isReady,
            IsRegisteredWithOrt: isReady,
            CanInstallWinMlProvider: !isReady && isEligible,
            InstallHint: null);

    private static StarterPackCompatibilityReport CreateReport(params StageCompatibilityEntry[] stages) =>
        new(
            "premium",
            "default",
            "balanced_gpu",
            stages,
            AllStagesRunnable: true,
            AnyFallbackApplied: stages.Any(stage => stage.FallbackApplied));

    private sealed class FixedHardware(HardwareProfile profile) : IHardwareProfileProvider
    {
        public Task<HardwareProfile> GetCurrentAsync(CancellationToken cancellationToken) =>
            Task.FromResult(profile);
    }

    private sealed class FixedTensorRtRtxReadiness(TensorRtRtxRuntimeReadinessSnapshot snapshot)
        : ITensorRtRtxRuntimeReadinessService
    {
        public Task<TensorRtRtxRuntimeReadinessSnapshot> ProbeAsync(
            bool allowProviderDownloads,
            CancellationToken cancellationToken = default) => Task.FromResult(snapshot);
    }

    private static StageCompatibilityEntry CreateStage(
        string alias,
        string requestedEp,
        string resolvedEp,
        string resolvedVariant = "default",
        bool fallbackApplied = true,
        string? reason = "ep_unavailable") =>
        new(
            StageNames.Vad,
            alias,
            "default",
            requestedEp,
            resolvedVariant,
            resolvedEp,
            FallbackApplied: fallbackApplied,
            FallbackReason: reason,
            Runnable: true);
}
