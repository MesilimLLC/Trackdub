using Microsoft.Extensions.Logging.Abstractions;
using Trackdub.Contracts.Serving;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Onnx.Runtime;
using Trackdub.Inference.Onnx.Serving;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Tests;

#if WINDOWS
/// <summary>Real DirectML sessions, so they need a GPU and skip without one.</summary>
public sealed class SessionAdapterWiringTests : IDisposable
{
    private readonly string modelPath = Path.Join(Path.GetTempPath(), $"session-adapter-{Guid.NewGuid():N}.onnx");

    public SessionAdapterWiringTests() =>
        File.WriteAllBytes(modelPath, TestOnnxModels.BuildUnaryModel("x", "y", [1], opType: "Relu"));

    public void Dispose() => File.Delete(modelPath);

    [Fact]
    public async Task UnplannedDirectMlLease_IsCountedOnTheAdapterItRunsOn()
    {
        using InferenceSessionPool pool = await PoolNamingTheRealAdapterCardBAsync();

        using OnnxExecutionSessionFactory.SingleSessionLease lease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(Request(pool), modelPath);

        AssertRanOnDirectMl(lease.SelectedProvider);
        Assert.Equal("card-b", ResidentCard(pool));
    }

    [Fact]
    public async Task ResidentHostDirectMlSession_IsCountedOnTheAdapterItRunsOn()
    {
        using InferenceSessionPool pool = await PoolNamingTheRealAdapterCardBAsync();
        using var host = new ResidentInferenceHost(
            _ => Task.FromResult<IReadOnlyList<ExecutionProviderKind>>([ExecutionProviderKind.DirectMl]), pool);

        ResidentModelInfo info = await host.LoadAsync(
            new ResidentModelSpec("adapter-wiring", modelPath, ExecutionProviderKind.DirectMl),
            TestContext.Current.CancellationToken);

        AssertRanOnDirectMl(info.SelectedProvider);
        Assert.Equal("card-b", ResidentCard(pool));
    }

    [Fact]
    public async Task PlannedDirectMlLease_KeepsThePlannedCard()
    {
        using InferenceSessionPool pool = await PoolNamingTheRealAdapterCardBAsync();

        using OnnxExecutionSessionFactory.SingleSessionLease lease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(Request(pool) with { DeviceIndex = 0, HardwareBindingKey = "card-a" }, modelPath);

        AssertRanOnDirectMl(lease.SelectedProvider);
        Assert.Equal("card-a", ResidentCard(pool));
    }

    [Fact]
    public async Task DxgiAdapterZero_IsOneOfTheEnumeratedCards()
    {
        IReadOnlyList<DeviceEntry> real = await RealDevicesWithGpuAsync();

        long? luid = WindowsDeviceEnumerator.QueryDxgiAdapterLuid(0);

        Assert.NotNull(new GpuAdapterAddress(luid, null).FindIn(real));
        Assert.Null(WindowsDeviceEnumerator.QueryDxgiAdapterLuid(uint.MaxValue));
    }

    private static OnnxExecutionSessionFactory.PooledSessionRequest Request(InferenceSessionPool pool) => new()
    {
        EngineFamily = "adapter-wiring",
        Provider = ExecutionProviderKind.DirectMl,
        CancellationToken = TestContext.Current.CancellationToken,
        HasExplicitProviderPreference = true,
        Pool = pool,
    };

    // Reports whichever real adapter the session names as "card-b" at index 1, so a pass shows the
    // address matched the DXGI enumeration and was not simply ordinal 0.
    private static async Task<InferenceSessionPool> PoolNamingTheRealAdapterCardBAsync()
    {
        IReadOnlyList<DeviceEntry> real = await RealDevicesWithGpuAsync();
        return new InferenceSessionPool(
            maxSessions: 8,
            memoryBudgetMb: 1_000_000,
            adapterDeviceSource: () => address => address.FindIn(real) is null ? null : Gpu(1, "card-b"));
    }

    private static async Task<IReadOnlyList<DeviceEntry>> RealDevicesWithGpuAsync()
    {
        IReadOnlyList<DeviceEntry> real = await new WindowsDeviceEnumerator(
                new NullOpenVinoAvailabilityProvider(), NullLogger<WindowsDeviceEnumerator>.Instance)
            .GetDevicesAsync(TestContext.Current.CancellationToken);
        Assert.SkipUnless(
            real.Any(d => d.Kind is DeviceKind.DiscreteGpu or DeviceKind.IntegratedGpu),
            "No DXGI GPU adapter.");
        return real;
    }

    private static void AssertRanOnDirectMl(string provider) =>
        Assert.SkipUnless(provider == "dml", $"DirectML is not available here (ran on {provider}).");

    private static string? ResidentCard(InferenceSessionPool pool) =>
        Assert.Single(
            pool.CaptureResourceSnapshot(1, 0, [Gpu(0, "card-a"), Gpu(1, "card-b")]).DeviceMemory,
            d => d.ResidentMb > 0).HardwareBindingKey;

    private static DeviceEntry Gpu(int index, string bindingKey) =>
        new(DeviceKind.DiscreteGpu, index, $"gpu-{index}", "NVIDIA", 8192, 0, [ExecutionProviderKind.DirectMl])
        {
            HardwareBindingKey = bindingKey
        };
}
#endif
