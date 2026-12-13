using Trackdub.Contracts;
using Trackdub.Contracts.Diagnostics;
using Trackdub.Domain;
using Trackdub.Domain.Benchmarking;

namespace Trackdub.Inference.Onnx.Tests;

[CollectionDefinition(nameof(InferenceTuningStateCollection), DisableParallelization = true)]
public sealed class InferenceTuningStateCollection;

[Collection(nameof(InferenceTuningStateCollection))]
public sealed class BenchmarkRunGuardsTests : IDisposable
{
    private static readonly BenchmarkRequest s_compareRequest = new(
        "model.onnx",
        "report.json",
        BenchmarkProviderPreference.TensorRtRtx,
        RunCount: 1,
        Execution: new BenchmarkExecutionSettings(
            TensorRtRtx: new BenchmarkTensorRtRtxSettings(CudaGraphMode: BenchmarkCudaGraphMode.Compare)));

    public BenchmarkRunGuardsTests() => InferenceTuning.Reset();

    public void Dispose() => InferenceTuning.Reset();

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Compare_is_refused_when_a_saved_preference_is_published_after_the_first_check(bool saved)
    {
        // First check: nothing published yet, so it passes.
        BenchmarkRunGuards.ValidateCudaGraphOverride(s_compareRequest, s_compareRequest.Execution!);

        // Provider registration loads settings and publishes the saved preference.
        InferenceTuning.Apply(StudioSettings.Default with { EnableTensorRtRtxCudaGraphs = saved });

        var exception = Assert.Throws<NotSupportedException>(() =>
            BenchmarkRunGuards.ValidateCudaGraphOverride(s_compareRequest, s_compareRequest.Execution!));
        Assert.Contains(OnnxExecutionSessionFactory.CudaGraphsOverrideEnvironmentVariable, exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Compare_is_allowed_when_no_saved_preference_and_no_environment_override()
    {
        InferenceTuning.Apply(StudioSettings.Default with { EnableTensorRtRtxCudaGraphs = null });

        BenchmarkRunGuards.ValidateCudaGraphOverride(s_compareRequest, s_compareRequest.Execution!);
    }
}
