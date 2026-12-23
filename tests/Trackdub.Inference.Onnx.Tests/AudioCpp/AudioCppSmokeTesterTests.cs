using Trackdub.Domain;
using Trackdub.Inference.Onnx.AudioCpp;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Tests.AudioCpp;

public sealed class AudioCppSmokeTesterTests
{
    [Fact]
    public async Task Vulkan_is_tested_by_separating_a_short_clip()
    {
        FakeSamAudioCppRuntime runtime = new();

        ExecutionProviderSmokeTestResult result = await RunAsync(runtime, ExecutionProviderKind.Vulkan);

        Assert.True(result.Passed, result.Detail);
        Assert.Equal(["model.gguf"], runtime.OpenedModels);
        Assert.Equal([1], runtime.PlannedDevices);
        Assert.Equal(1, Assert.Single(runtime.Runs).Steps);
        Assert.Equal(1, runtime.Disposed);
    }

    [Fact]
    public async Task Output_that_is_not_finite_fails_the_test()
    {
        FakeSamAudioCppRuntime runtime = new()
        {
            Separate = static samples => new SamAudioCppStems([.. samples.Select(static _ => float.NaN)], samples),
        };

        Assert.False((await RunAsync(runtime, ExecutionProviderKind.Vulkan)).Passed);
        Assert.Equal(1, runtime.Disposed);
    }

    [Fact]
    public async Task A_model_that_does_not_load_fails_the_test_with_the_reason()
    {
        FakeSamAudioCppRuntime runtime = new() { OpenFailure = new InvalidOperationException("out of memory") };

        ExecutionProviderSmokeTestResult result = await RunAsync(runtime, ExecutionProviderKind.Vulkan);

        Assert.False(result.Passed);
        Assert.Contains("out of memory", result.Detail, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Cancelling_while_the_model_loads_separates_nothing()
    {
        using CancellationTokenSource cancellation = new();
        FakeSamAudioCppRuntime runtime = new() { Opening = cancellation.Cancel };

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => RunAsync(runtime, ExecutionProviderKind.Vulkan, cancellation.Token));

        Assert.Empty(runtime.Runs);
        Assert.Equal(1, runtime.Disposed);
    }

    [Fact]
    public async Task Cancelling_while_the_clip_is_separated_does_not_pass()
    {
        using CancellationTokenSource cancellation = new();
        FakeSamAudioCppRuntime runtime = new()
        {
            Separate = samples =>
            {
                cancellation.Cancel();
                return new SamAudioCppStems(samples, samples);
            },
        };

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => RunAsync(runtime, ExecutionProviderKind.Vulkan, cancellation.Token));

        Assert.Equal(1, runtime.Disposed);
    }

    [Fact]
    public async Task Other_providers_go_to_the_onnx_runtime_tester()
    {
        FakeSamAudioCppRuntime runtime = new();

        ExecutionProviderSmokeTestResult result = await RunAsync(runtime, ExecutionProviderKind.Cuda);

        Assert.Equal("onnx", result.Detail);
        Assert.Empty(runtime.OpenedModels);
    }

    private static Task<ExecutionProviderSmokeTestResult> RunAsync(
        FakeSamAudioCppRuntime runtime, ExecutionProviderKind provider, CancellationToken? cancellationToken = null) =>
        new AudioCppSmokeTester(new OnnxTester(), runtime)
            .SmokeTestAsync(Request(provider), cancellationToken ?? TestContext.Current.CancellationToken);

    private static ExecutionProviderSmokeTestRequest Request(ExecutionProviderKind provider) =>
        new(RuntimeStage.Separation, "id", "alias", "sam-audio-vulkan", "default", provider, "root", "model.gguf") { DeviceIndex = 1 };

    private sealed class OnnxTester : IExecutionProviderSmokeTester
    {
        public Task<ExecutionProviderSmokeTestResult> SmokeTestAsync(
            ExecutionProviderSmokeTestRequest request, CancellationToken cancellationToken = default) =>
            Task.FromResult(new ExecutionProviderSmokeTestResult(true, "onnx"));
    }
}
