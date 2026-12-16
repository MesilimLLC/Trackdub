using Trackdub.Contracts;
using Trackdub.Contracts.Diagnostics;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class InferenceTuningConsumerTests
{
    [Theory]
    [InlineData(false, "on", "off")]
    [InlineData(true, "off", "on")]
    [InlineData(null, "off", "off")]
    [InlineData(null, null, null)]
    public void CudaGraph_saved_preference_beats_environment(bool? preference, string? env, string? expected) =>
        Assert.Equal(expected, OnnxExecutionSessionFactory.ResolveCudaGraphOverride(preference, env));

    [Fact]
    public void CudaGraph_saved_false_overrides_env_on_in_built_options()
    {
        string? resolved = OnnxExecutionSessionFactory.ResolveCudaGraphOverride(false, "1");
        var options = OnnxExecutionSessionFactory.BuildTensorRtRtxOptionsWithOverride(null, true, resolved);
        Assert.Equal("0", options["enable_cuda_graph"]);
    }

    [Fact]
    public void Worker_environment_carries_only_saved_preferences()
    {
        Assert.Empty(new InferenceTuningValues().ToWorkerEnvironment());

        IReadOnlyDictionary<string, string> env = new InferenceTuningValues(
            WarmEnginesAfterModelInstall: false,
            UseEcoQos: true,
            CpuInferenceMaxConcurrency: 3,
            EnableCpuMemoryArena: false,
            EnableTensorRtRtxCudaGraphs: false).ToWorkerEnvironment();

        Assert.Equal("1", env["TRACKDUB_ECOQOS"]);
        Assert.Equal("3", env["TRACKDUB_CPU_INFERENCE_MAX_CONCURRENCY"]);
        Assert.Equal("1", env["TRACKDUB_DISABLE_CPU_MEM_ARENA"]);
        Assert.Equal("off", env["TRACKDUB_TRT_RTX_CUDA_GRAPHS"]);
        Assert.Equal(4, env.Count);
    }

    [Fact]
    public void Worker_environment_explicit_false_ecoqos_overrides_inherited_value() =>
        Assert.Equal("0", new InferenceTuningValues(UseEcoQos: false).ToWorkerEnvironment()["TRACKDUB_ECOQOS"]);
}

[Collection(nameof(InferenceTuningStateCollection))]
public sealed class SessionOptionsFingerprintTuningTests : IDisposable
{
    public SessionOptionsFingerprintTuningTests() => InferenceTuning.Reset();

    public void Dispose() => InferenceTuning.Reset();

    private static string Fingerprint(InferenceTuningValues? tuning) =>
        OnnxExecutionSessionFactory.BuildSessionOptionsFingerprintForTuning(
            Trackdub.Domain.ExecutionProviderKind.Cpu,
            Trackdub.Contracts.ApplicationContracts.WindowsMlExecutionDevicePolicy.Explicit,
            additionalTrtOptions: null,
            tuning: tuning);

    [Fact]
    public void Arena_preference_changes_the_pool_key_fingerprint()
    {
        string arenaOn = Fingerprint(new InferenceTuningValues(EnableCpuMemoryArena: true));
        string arenaOff = Fingerprint(new InferenceTuningValues(EnableCpuMemoryArena: false));

        Assert.NotEqual(arenaOn, arenaOff);
    }

    [Fact]
    public void Captured_snapshot_wins_over_a_later_published_preference()
    {
        var captured = new InferenceTuningValues(EnableCpuMemoryArena: true);
        string before = Fingerprint(captured);

        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = false });

        Assert.Equal(before, Fingerprint(captured));
        Assert.NotEqual(before, Fingerprint(null));
    }
}

public sealed class WorkerTuningRefreshTests
{
    [Fact]
    public void Unchanged_environment_does_not_restart_the_worker() =>
        Assert.False(Trackdub.Inference.Onnx.Worker.InferenceWorkerClient.TuningEnvironmentChanged(
            new InferenceTuningValues(UseEcoQos: false).ToWorkerEnvironment(),
            new InferenceTuningValues(UseEcoQos: false).ToWorkerEnvironment()));

    [Fact]
    public void Changed_or_added_or_removed_preferences_restart_the_idle_worker()
    {
        var started = new InferenceTuningValues(UseEcoQos: false).ToWorkerEnvironment();
        Assert.True(Trackdub.Inference.Onnx.Worker.InferenceWorkerClient.TuningEnvironmentChanged(
            started, new InferenceTuningValues(UseEcoQos: true).ToWorkerEnvironment()));
        Assert.True(Trackdub.Inference.Onnx.Worker.InferenceWorkerClient.TuningEnvironmentChanged(
            started, new InferenceTuningValues(UseEcoQos: false, CpuInferenceMaxConcurrency: 2).ToWorkerEnvironment()));
        Assert.True(Trackdub.Inference.Onnx.Worker.InferenceWorkerClient.TuningEnvironmentChanged(
            started, new InferenceTuningValues().ToWorkerEnvironment()));
    }
}

public sealed class DnnlPlacementResolutionTests
{
    [Fact]
    public void Pooled_selection_with_missing_metadata_uses_its_cpu_fallback_disabled_state()
    {
        using var options = new Microsoft.ML.OnnxRuntime.SessionOptions();
        var selection = new OnnxExecutionSessionFactory.SessionOptionsSelection(
            options,
            Trackdub.Domain.ExecutionProviderKind.Dnnl)
        {
            CpuFallbackDisabled = true,
        };

        Assert.Equal(Trackdub.Domain.ExecutionProviderKind.Dnnl,
            OnnxExecutionSessionFactory.ResolveDnnlPlacement(null, () => true, selection));
        Assert.Equal(Trackdub.Domain.ExecutionProviderKind.Cpu,
            OnnxExecutionSessionFactory.ResolveDnnlPlacement(null, () => false, selection));
    }

    [Fact]
    public void Missing_metadata_with_verified_provider_and_cpu_fallback_disabled_reports_dnnl() =>
        Assert.Equal(Trackdub.Domain.ExecutionProviderKind.Dnnl,
            OnnxExecutionSessionFactory.ResolveDnnlPlacement(null, () => true, cpuFallbackDisabled: true));

    [Fact]
    public void Missing_metadata_with_cpu_fallback_available_reports_cpu_even_if_smoke_passed() =>
        Assert.Equal(Trackdub.Domain.ExecutionProviderKind.Cpu,
            OnnxExecutionSessionFactory.ResolveDnnlPlacement(null, () => true));

    [Fact]
    public void Missing_metadata_with_unverified_provider_reports_cpu() =>
        Assert.Equal(Trackdub.Domain.ExecutionProviderKind.Cpu,
            OnnxExecutionSessionFactory.ResolveDnnlPlacement(null, () => false, cpuFallbackDisabled: true));

    [Fact]
    public void All_null_device_entries_are_unavailable_metadata_not_cpu_evidence()
    {
        Assert.Equal(Trackdub.Domain.ExecutionProviderKind.Dnnl,
            OnnxExecutionSessionFactory.ResolveDnnlPlacement([null], () => true, cpuFallbackDisabled: true));
        Assert.Equal(Trackdub.Domain.ExecutionProviderKind.Cpu,
            OnnxExecutionSessionFactory.ResolveDnnlPlacement([null], () => true));
        Assert.Equal(Trackdub.Domain.ExecutionProviderKind.Cpu,
            OnnxExecutionSessionFactory.ResolveDnnlPlacement([null], () => false, cpuFallbackDisabled: true));
    }

    [Fact]
    public void Empty_list_for_a_zero_input_graph_never_reports_dnnl_from_the_smoke() =>
        Assert.Equal(Trackdub.Domain.ExecutionProviderKind.Cpu,
            OnnxExecutionSessionFactory.ResolveDnnlPlacement([], () => throw new InvalidOperationException()));

    [Fact]
    public void Reported_cpu_only_placement_is_not_overridden_by_provider_verification() =>
        Assert.Equal(Trackdub.Domain.ExecutionProviderKind.Cpu,
            OnnxExecutionSessionFactory.ResolveDnnlPlacement(["CPUExecutionProvider"], () => true));

    [Fact]
    public void Reported_dnnl_placement_reports_dnnl_without_probing() =>
        Assert.Equal(Trackdub.Domain.ExecutionProviderKind.Dnnl,
            OnnxExecutionSessionFactory.ResolveDnnlPlacement(["DnnlExecutionProvider"], () => throw new InvalidOperationException()));
}
