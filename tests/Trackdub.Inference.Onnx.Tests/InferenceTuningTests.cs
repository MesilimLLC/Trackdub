using Trackdub.Contracts.Diagnostics;
using Xunit;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class InferenceTuningTests
{
    [Theory]
    [InlineData(true, "off", "on")]
    [InlineData(false, "on", "off")]
    [InlineData(null, "off", "off")]
    [InlineData(null, null, null)]
    public void Saved_cuda_graph_preference_precedes_environment(
        bool? preference,
        string? environmentValue,
        string? expectedOverride)
    {
        Assert.Equal(
            expectedOverride,
            OnnxExecutionSessionFactory.ResolveCudaGraphOverride(
                new InferenceTuningValues { EnableTensorRtRtxCudaGraphs = preference },
                environmentValue));
    }

    [Fact]
    public void Saved_cuda_graph_preference_overrides_the_call_site_and_profile()
    {
        var profile = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["enable_cuda_graph"] = "0",
        };

        IReadOnlyDictionary<string, string> options = OnnxExecutionSessionFactory.BuildTensorRtRtxOptions(
            profile,
            enableCudaGraph: true,
            tuning: new InferenceTuningValues { EnableTensorRtRtxCudaGraphs = true });

        Assert.Equal("1", options["enable_cuda_graph"]);
    }

    [Fact]
    public void Worker_environment_contains_saved_settings_and_omits_unset_values()
    {
        var tuning = new InferenceTuningValues
        {
            WarmEnginesAfterModelInstall = false,
            UseEcoQos = true,
            CpuInferenceMaxConcurrency = 4,
            EnableCpuMemoryArena = false,
            EnableTensorRtRtxCudaGraphs = true,
        };

        IReadOnlyDictionary<string, string> environment = tuning.ToWorkerEnvironment();

        Assert.Equal("1", environment[TrackdubEnvironmentVariables.EcoQos]);
        Assert.Equal("4", environment[TrackdubEnvironmentVariables.CpuInferenceMaxConcurrency]);
        Assert.Equal("1", environment[TrackdubEnvironmentVariables.DisableCpuMemoryArena]);
        Assert.Equal("on", environment[TrackdubEnvironmentVariables.TensorRtRtxCudaGraphs]);
        Assert.DoesNotContain(TrackdubEnvironmentVariables.EngineAutoWarm, environment.Keys);
        Assert.Empty(new InferenceTuningValues().ToWorkerEnvironment());
    }
}
