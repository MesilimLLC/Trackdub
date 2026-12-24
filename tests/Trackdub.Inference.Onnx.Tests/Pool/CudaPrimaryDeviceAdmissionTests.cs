using Microsoft.ML.OnnxRuntime;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.Tests.Pool;

public sealed class CudaPrimaryDeviceAdmissionTests
{
    // CUDA device 0 is deliberately not enumerator index 0.
    private static readonly CudaPrimaryDevice DeviceZero = new(1, "card-b");

    [Fact]
    public async Task OrdinalCudaReservation_EvictsIdleModelBoundToCudaDeviceZero()
    {
        using InferenceSessionPool pool = Pool(() => DeviceZero);
        using ExternalMemoryReservation bound = await ReserveAsync(pool, deviceId: 1, "card-b");
        int evictions = 0;
        Assert.True(await bound.TrySetIdleEvictionCallbackAsync(() =>
        {
            evictions++;
            bound.Dispose();
            return true;
        }, TestContext.Current.CancellationToken));

        using ExternalMemoryReservation samAudio = await ReserveAsync(pool, deviceId: 0, bindingKey: null);

        Assert.Equal(1, evictions);
    }

    [Theory]
    [InlineData("card-a")]
    [InlineData(null)]
    public async Task OrdinalCudaReservation_DoesNotShareWithAnotherCard(string? primaryKey)
    {
        using InferenceSessionPool pool = Pool(() => primaryKey is null ? null : new CudaPrimaryDevice(0, primaryKey));
        using ExternalMemoryReservation bound = await ReserveAsync(pool, deviceId: 1, "card-b", ExecutionProviderKind.DirectMl);
        bool evicted = false;
        Assert.True(await bound.TrySetIdleEvictionCallbackAsync(() => evicted = true, TestContext.Current.CancellationToken));

        using ExternalMemoryReservation samAudio = await ReserveAsync(pool, deviceId: 0, bindingKey: null);

        Assert.False(evicted);
    }

    [Fact]
    public async Task CudaReservationPlannedForAnotherCard_IsReportedOnCudaDeviceZero()
    {
        using InferenceSessionPool pool = Pool(() => DeviceZero);
        using ExternalMemoryReservation planned = await ReserveAsync(pool, deviceId: 0, "card-a");

        var snapshot = pool.CaptureResourceSnapshot(1, 0, [Gpu(0, "card-a"), Gpu(1, "card-b")]);

        Assert.Equal([0L, 60L], snapshot.DeviceMemory.OrderBy(d => d.DeviceIndex).Select(d => (long)d.ExternalMb));
    }

    [Fact]
    public async Task CudaDeviceZeroWithoutBindingKey_IsReportedUnderItsEnumeratorIndex()
    {
        using InferenceSessionPool pool = Pool(() => new CudaPrimaryDevice(1, null));
        using ExternalMemoryReservation samAudio = await ReserveAsync(pool, deviceId: 0, bindingKey: null);

        var snapshot = pool.CaptureResourceSnapshot(1, 0, [Gpu(0, null), Gpu(1, null)]);

        Assert.Equal([0L, 60L], snapshot.DeviceMemory.OrderBy(d => d.DeviceIndex).Select(d => (long)d.ExternalMb));
    }

    [Fact]
    public async Task UnidentifiedCudaReservation_IsReportedWithoutNamingACard()
    {
        using InferenceSessionPool pool = Pool(() => null);
        using ExternalMemoryReservation samAudio = await ReserveAsync(pool, deviceId: 0, bindingKey: null);

        var snapshot = pool.CaptureResourceSnapshot(1, 0, [Gpu(0, "card-a"), Gpu(1, "card-b")]);

        var row = Assert.Single(snapshot.DeviceMemory, d => d.ExternalMb > 0);
        Assert.Null(row.HardwareBindingKey);
        Assert.Equal(3, snapshot.DeviceMemory.Count);
    }

    [Fact]
    public async Task ReservationBeforeRegistration_DoesNotFixTheAnswer()
    {
        Func<CudaPrimaryDevice?>? registered = null;
        using var pool = new InferenceSessionPool(
            maxSessions: 8, memoryBudgetMb: 100, cudaPrimaryDeviceSource: () => registered);
        (await ReserveAsync(pool, deviceId: 0, bindingKey: null)).Dispose();

        registered = () => DeviceZero;
        using ExternalMemoryReservation later = await ReserveAsync(pool, deviceId: 0, bindingKey: null);

        var snapshot = pool.CaptureResourceSnapshot(1, 0, [Gpu(0, "card-a"), Gpu(1, "card-b")]);
        Assert.Equal([0L, 60L], snapshot.DeviceMemory.OrderBy(d => d.DeviceIndex).Select(d => (long)d.ExternalMb));
    }

    [Fact]
    public async Task LaterRegistration_ReplacesTheEarlierAnswer()
    {
        Func<CudaPrimaryDevice?> registered = () => new CudaPrimaryDevice(0, "card-a");
        using var pool = new InferenceSessionPool(
            maxSessions: 8, memoryBudgetMb: 100, cudaPrimaryDeviceSource: () => registered);
        (await ReserveAsync(pool, deviceId: 0, bindingKey: null)).Dispose();

        registered = () => DeviceZero;
        using ExternalMemoryReservation later = await ReserveAsync(pool, deviceId: 0, bindingKey: null);

        var snapshot = pool.CaptureResourceSnapshot(1, 0, [Gpu(0, "card-a"), Gpu(1, "card-b")]);
        Assert.Equal([0L, 60L], snapshot.DeviceMemory.OrderBy(d => d.DeviceIndex).Select(d => (long)d.ExternalMb));
    }

    [Fact]
    public async Task FailedLookup_IsAskedAgain()
    {
        int calls = 0;
        using InferenceSessionPool pool = Pool(
            () => ++calls == 1 ? throw new InvalidOperationException("driver") : DeviceZero);
        (await ReserveAsync(pool, deviceId: 0, bindingKey: null)).Dispose();

        using ExternalMemoryReservation later = await ReserveAsync(pool, deviceId: 0, bindingKey: null);

        var snapshot = pool.CaptureResourceSnapshot(1, 0, [Gpu(0, "card-a"), Gpu(1, "card-b")]);
        Assert.Equal([0L, 60L], snapshot.DeviceMemory.OrderBy(d => d.DeviceIndex).Select(d => (long)d.ExternalMb));
    }

    [Fact]
    public async Task SuccessfulLookup_IsAskedOnce()
    {
        int calls = 0;
        using InferenceSessionPool pool = Pool(() =>
        {
            calls++;
            return DeviceZero;
        });

        (await ReserveAsync(pool, deviceId: 0, bindingKey: null)).Dispose();
        (await ReserveAsync(pool, deviceId: 0, bindingKey: null)).Dispose();

        Assert.Equal(1, calls);
    }

    [Fact]
    public async Task ThrowingSource_IsTreatedAsUnidentified()
    {
        using InferenceSessionPool pool = Pool(() => throw new InvalidOperationException("driver"));

        using ExternalMemoryReservation samAudio = await ReserveAsync(pool, deviceId: 0, bindingKey: null);

        Assert.NotNull(samAudio);
    }

    [Fact]
    public async Task BundleSpanningRegistration_LeavesNoPendingMemory()
    {
        Func<CudaPrimaryDevice?>? registered = null;
        using var pool = new InferenceSessionPool(
            maxSessions: 8, memoryBudgetMb: 1_000_000, cudaPrimaryDeviceSource: () => registered);
        byte[] model = TestOnnxModels.BuildUnaryModel("input", "output", [1]);
        SessionLeaseRequest Graph(string hash) => new(
            new SessionPoolKey("matrix-test", null, null, ExecutionProviderKind.Cuda, hash, 0, "default", "options"),
            _ =>
            {
                registered = () => DeviceZero;
                return Task.FromResult(CreateSession(model));
            });

        using (await pool.GetLeaseBundleAsync([Graph("a"), Graph("b")], TestContext.Current.CancellationToken))
        {
        }

        var snapshot = pool.CaptureResourceSnapshot(1, 0, [Gpu(0, "card-a"), Gpu(1, "card-b")]);
        Assert.All(snapshot.DeviceMemory, d => Assert.Equal(0, d.PendingMb));
    }

    [Fact]
    public void Match_FindsTheAdapterByLuidOrPciAddress()
    {
        DeviceEntry[] devices =
        [
            Gpu(0, "card-a") with { AdapterLuid = 10, PciAddress = "0000:01:00.0" },
            Gpu(1, "card-b") with { AdapterLuid = 20, PciAddress = "0000:0a:00.0" },
        ];

        Assert.Equal(DeviceZero, CudaPrimaryDeviceResolver.Match(devices, new(20, null)));
        Assert.Equal(DeviceZero, CudaPrimaryDeviceResolver.Match(devices, new(null, "0000:0A:00.0")));
        Assert.Null(CudaPrimaryDeviceResolver.Match(devices, new(30, null)));
        Assert.Null(CudaPrimaryDeviceResolver.Match(devices, null));
    }

    // The pool owns and disposes the sessions its factories return.
    private static InferenceSession CreateSession(byte[] model) => new(model);

    private static InferenceSessionPool Pool(Func<CudaPrimaryDevice?> primary) =>
        new(maxSessions: 8, memoryBudgetMb: 100, cudaPrimaryDeviceSource: () => primary);

    private static Task<ExternalMemoryReservation> ReserveAsync(
        InferenceSessionPool pool,
        int deviceId,
        string? bindingKey,
        ExecutionProviderKind provider = ExecutionProviderKind.Cuda) =>
        pool.ReserveExternalAsync(
                new(provider, deviceId, 60, HardwareBindingKey: bindingKey),
                TestContext.Current.CancellationToken)
            .WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken);

    private static DeviceEntry Gpu(int index, string? bindingKey) =>
        new(DeviceKind.DiscreteGpu, index, $"gpu-{index}", "NVIDIA", 8192, 0, [ExecutionProviderKind.Cuda])
        {
            HardwareBindingKey = bindingKey
        };
}
