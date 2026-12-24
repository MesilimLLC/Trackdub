using Microsoft.ML.OnnxRuntime;
using Trackdub.Contracts.Benchmarking;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.Tests.Pool;

public sealed class CudaPrimaryDeviceAdmissionTests
{
    // CUDA device 0 is deliberately not enumerator index 0.
    private static readonly CudaPrimaryDevice DeviceZero = new(1, "card-b");

    [Theory]
    [InlineData(ExecutionProviderKind.Cuda)]
    [InlineData(ExecutionProviderKind.TensorRt)]
    public async Task OrdinalReservation_EvictsIdleModelBoundToCudaDeviceZero(ExecutionProviderKind provider)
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

        using ExternalMemoryReservation samAudio = await ReserveAsync(pool, deviceId: 0, bindingKey: null, provider);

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
    public async Task CancellingSource_FaultsThatReservationOnly()
    {
        int calls = 0;
        using InferenceSessionPool pool = Pool(
            () => ++calls == 1 ? throw new OperationCanceledException() : DeviceZero);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => ReserveAsync(pool, deviceId: 0, bindingKey: null));

        using ExternalMemoryReservation later = await ReserveAsync(pool, deviceId: 0, bindingKey: null);
        Assert.NotNull(later);
    }

    [Theory]
    [InlineData(ExecutionProviderKind.Cuda, null)]
    [InlineData(ExecutionProviderKind.TensorRTRtx, "card-a")]
    public async Task CreatedSessionMovingToCudaDeviceZero_IsNotChargedTwice(
        ExecutionProviderKind planned,
        string? plannedCard)
    {
        bool created = false;
        using var pool = new InferenceSessionPool(
            maxSessions: 8,
            memoryBudgetMb: 100,
            processGpuMemoryReader: () => new GpuReader(() => created ? 60L * 1024 * 1024 : 0),
            // A CUDA session planned on an unidentified card learns the answer only after it exists.
            cudaPrimaryDeviceSource: () => () => created || plannedCard is not null ? DeviceZero : null);

        using SessionLease lease = await LeaseAsync(pool, Key(planned, plannedCard), () =>
        {
            created = true;
            return ExecutionProviderKind.Cuda;
        });

        var snapshot = pool.CaptureResourceSnapshot(1, 0, [Gpu(0, "card-a"), Gpu(1, "card-b")]);
        Assert.Equal([0L, 60L], snapshot.DeviceMemory.OrderBy(d => d.DeviceIndex).Take(2).Select(d => (long)d.ResidentMb));
        Assert.All(snapshot.DeviceMemory, d => Assert.Equal(0, d.PendingMb));
    }

    [Fact]
    public async Task LookupCancellingAfterCreate_LeavesNoPendingMemory()
    {
        bool created = false;
        using InferenceSessionPool pool = Pool(
            () => created ? throw new OperationCanceledException() : null);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            LeaseAsync(pool, Key(ExecutionProviderKind.Cuda, null), () =>
            {
                created = true;
                return ExecutionProviderKind.Cuda;
            }));

        var snapshot = pool.CaptureResourceSnapshot(1, 0, [Gpu(0, "card-a")]);
        Assert.All(snapshot.DeviceMemory, d => Assert.Equal(0, d.PendingMb));
    }

    [Fact]
    public async Task BundleGraphMovingCards_ReleasesItsHeldCreditAtOnce()
    {
        InferenceSessionPool? held = null;
        using var pool = new InferenceSessionPool(
            maxSessions: 8,
            memoryBudgetMb: 1_000,
            // Nothing is found until the bundle holds its credit, so the graphs are then redirected.
            cudaPrimaryDeviceSource: () => () =>
                held!.CaptureResourceSnapshot(1, 0, []).DeviceMemory.Any(d => d.PendingMb > 0) ? DeviceZero : null);
        held = pool;
        byte[] model = TestOnnxModels.BuildUnaryModel("input", "output", [1]);
        var bothCreating = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var finishCreating = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        int creating = 0;
        SessionLeaseRequest Graph(string hash) => new(
            Key(ExecutionProviderKind.Cuda, null, hash),
            async _ =>
            {
                if (Interlocked.Increment(ref creating) == 2)
                {
                    bothCreating.SetResult();
                }

                await finishCreating.Task;
                return CreateSession(model);
            });

        Task<SessionLeaseBundle> bundle = pool.GetLeaseBundleAsync(
            [Graph("a"), Graph("b")], TestContext.Current.CancellationToken);
        await bothCreating.Task.WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken);
        var snapshot = pool.CaptureResourceSnapshot(1, 0, [Gpu(0, "card-a"), Gpu(1, "card-b")]);
        finishCreating.SetResult();
        using SessionLeaseBundle leases = await bundle;

        Assert.Equal(120, snapshot.DeviceMemory.Sum(d => d.PendingMb));
    }

    [Theory]
    [InlineData(0x2F04u, true)]
    [InlineData(0x2204u, false)]
    public async Task FilteredReservation_MovesOnlyWhenCudaDeviceZeroHasTheIdentity(uint plannedModel, bool moves)
    {
        using InferenceSessionPool pool = Pool(() => new CudaPrimaryDevice(1, "card-b", 0x10DE, 0x2F04));

        using ExternalMemoryReservation genAi = await pool.ReserveExternalAsync(
            new(ExecutionProviderKind.Cuda, 0, 60, HardwareBindingKey: "card-a", CudaDeviceFilter: (0x10DE, plannedModel)),
            TestContext.Current.CancellationToken);

        var snapshot = pool.CaptureResourceSnapshot(1, 0, [Gpu(0, "card-a"), Gpu(1, "card-b")]);
        Assert.Equal(
            moves ? [0L, 60L] : [60L, 0L],
            snapshot.DeviceMemory.OrderBy(d => d.DeviceIndex).Select(d => (long)d.ExternalMb));
    }

    [Theory]
    [InlineData(ExecutionProviderKind.Cuda, true, true)]
    [InlineData(ExecutionProviderKind.Cuda, false, false)]
    [InlineData(ExecutionProviderKind.TensorRTRtx, true, false)]
    public void CudaDeviceFilter_AppliesOnlyToACudaPlugin(
        ExecutionProviderKind provider,
        bool cudaPluginPossible,
        bool filtered) =>
        Assert.Equal(
            filtered ? (0x10DEu, 0x2F04u) : null,
            GenAiModelPool.CudaDeviceFilter(provider, 0x10DE, 0x2F04, cudaPluginPossible));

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
        DeviceEntry identified = devices[0] with { HardwareVendorId = 0x10DE, HardwareDeviceId = 0x2F04 };
        Assert.Equal(
            new CudaPrimaryDevice(0, "card-a", 0x10DE, 0x2F04),
            CudaPrimaryDeviceResolver.Match([identified], new(10, null)));
    }

    private static SessionPoolKey Key(ExecutionProviderKind provider, string? bindingKey, string hash = "model") =>
        new("matrix-test", null, null, provider, hash, 0, "default", "options")
        {
            EstimatedVramMb = 60,
            HardwareBindingKey = bindingKey,
        };

    private static Task<SessionLease> LeaseAsync(
        InferenceSessionPool pool,
        SessionPoolKey key,
        Func<ExecutionProviderKind> create)
    {
        byte[] model = TestOnnxModels.BuildUnaryModel("input", "output", [1]);
        return pool.GetLeaseReportingProviderAsync(
                key,
                _ =>
                {
                    ExecutionProviderKind provider = create();
                    return Task.FromResult(new CreatedPoolSession(CreateSession(model), provider));
                },
                TestContext.Current.CancellationToken)
            .WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken);
    }

    private sealed class GpuReader(Func<long> bytes) : IProcessGpuMemoryReader
    {
        public string UnavailableReason => "Test double.";

        public long? ReadDedicatedGpuMemoryBytes() => bytes();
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
