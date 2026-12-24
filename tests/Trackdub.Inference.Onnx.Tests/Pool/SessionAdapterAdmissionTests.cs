using Microsoft.ML.OnnxRuntime;
using Trackdub.Contracts.Hardware;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.Tests.Pool;

public sealed class SessionAdapterAdmissionTests
{
    // The card under test is deliberately not enumerator index 0.
    private static readonly DeviceEntry[] Cards =
    [
        Gpu(0, "card-a") with { AdapterLuid = 10, PciAddress = "0000:01:00.0" },
        Gpu(1, "card-b") with { AdapterLuid = 20, PciAddress = "0000:0a:00.0" },
    ];

    private static readonly GpuAdapterAddress CardA = new(10, null);
    private static readonly GpuAdapterAddress CardB = new(20, null);

    [Theory]
    [InlineData(ExecutionProviderKind.DirectMl)]
    [InlineData(ExecutionProviderKind.TensorRTRtx)]
    public async Task UnplannedSession_EvictsIdleModelBoundToTheSameCard(ExecutionProviderKind provider)
    {
        using InferenceSessionPool pool = Pool(() => Find);
        using ExternalMemoryReservation bound = await ReserveBoundToCardBAsync(pool);
        int evictions = 0;
        Assert.True(await bound.TrySetIdleEvictionCallbackAsync(() =>
        {
            evictions++;
            bound.Dispose();
            return true;
        }, TestContext.Current.CancellationToken));

        using SessionLease lease = await LeaseAsync(pool, provider, CardB);

        Assert.Equal(1, evictions);
    }

    [Theory]
    [InlineData(10L)]
    [InlineData(30L)]
    [InlineData(null)]
    public async Task UnplannedSession_DoesNotShareWithACardItIsNotOn(long? luid)
    {
        using InferenceSessionPool pool = Pool(() => Find);
        using ExternalMemoryReservation bound = await ReserveBoundToCardBAsync(pool);
        bool evicted = false;
        Assert.True(await bound.TrySetIdleEvictionCallbackAsync(() => evicted = true, TestContext.Current.CancellationToken));

        using SessionLease lease = await LeaseAsync(
            pool, ExecutionProviderKind.DirectMl, luid is null ? null : new(luid, null));

        Assert.False(evicted);
    }

    [Fact]
    public async Task FallbackSession_IsChargedToTheCardItWasCreatedOn()
    {
        using InferenceSessionPool pool = Pool(() => Find);

        using SessionLease lease = await LeaseAsync(
            pool, ExecutionProviderKind.TensorRTRtx, CardB, ExecutionProviderKind.DirectMl, CardA);

        Assert.Equal([60L, 0L], ResidentByCard(pool));
    }

    [Fact]
    public async Task FallbackSessionOnAnUnknownAdapter_DoesNotInheritTheKeysCard()
    {
        using InferenceSessionPool pool = Pool(() => Find);

        using SessionLease lease = await LeaseAsync(
            pool, ExecutionProviderKind.TensorRTRtx, CardB, ExecutionProviderKind.DirectMl, createdAdapter: null);

        var row = Assert.Single(Snapshot(pool), d => d.ResidentMb > 0);
        Assert.Null(row.HardwareBindingKey);
    }

    [Fact]
    public async Task ResolverRegisteredAfterAnEarlierAdmission_IsStillUsed()
    {
        Func<GpuAdapterAddress, DeviceEntry?>? registered = null;
        using InferenceSessionPool pool = Pool(() => registered);
        (await LeaseAsync(pool, ExecutionProviderKind.DirectMl, CardB, hash: "early")).Dispose();

        registered = Find;
        using SessionLease later = await LeaseAsync(pool, ExecutionProviderKind.DirectMl, CardB, hash: "late");

        Assert.Equal(60, Snapshot(pool).Single(d => d.HardwareBindingKey == "card-b").ResidentMb);
    }

    [Fact]
    public async Task ThrowingResolver_IsTreatedAsUnidentified()
    {
        using InferenceSessionPool pool = Pool(() => _ => throw new InvalidOperationException("adapter"));

        using SessionLease lease = await LeaseAsync(pool, ExecutionProviderKind.DirectMl, CardB);

        var row = Assert.Single(Snapshot(pool), d => d.ResidentMb > 0);
        Assert.Null(row.HardwareBindingKey);
    }

    [Fact]
    public void FindIn_MatchesByLuidOrPciAddress()
    {
        Assert.Equal(Cards[1], CardB.FindIn(Cards));
        Assert.Equal(Cards[1], new GpuAdapterAddress(null, "0000:0A:00.0").FindIn(Cards));
        Assert.Null(new GpuAdapterAddress(30, null).FindIn(Cards));
    }

    [Theory]
    [InlineData("4294967298", 4294967298L)]
    [InlineData("18446744069414584325", -4294967291L)]
    public void FromOrtDeviceMetadata_ReadsTheUnsignedLuid(string luid, long expected)
    {
        var metadata = new Dictionary<string, string> { ["LUID"] = luid };

        Assert.Equal(new GpuAdapterAddress(expected, null), GpuAdapterAddress.FromOrtDeviceMetadata(metadata));
    }

    [Fact]
    public void FromOrtDeviceMetadata_ReadsThePciBusId()
    {
        var metadata = new Dictionary<string, string> { ["pci_bus_id"] = "0000:0a:00.0" };

        Assert.Equal(new GpuAdapterAddress(null, "0000:0a:00.0"), GpuAdapterAddress.FromOrtDeviceMetadata(metadata));
    }

    [Fact]
    public void FromOrtDeviceMetadata_NamesNothingWhenTheDeviceReportsNeither() =>
        Assert.Null(GpuAdapterAddress.FromOrtDeviceMetadata(new Dictionary<string, string>()));

    private static DeviceEntry? Find(GpuAdapterAddress address) => address.FindIn(Cards);

    // The pool owns and disposes the sessions its factories return.
    private static InferenceSession CreateSession() =>
        new(TestOnnxModels.BuildUnaryModel("input", "output", [1]));

    private static InferenceSessionPool Pool(Func<Func<GpuAdapterAddress, DeviceEntry?>?> resolver) =>
        new(maxSessions: 8, memoryBudgetMb: 100, adapterDeviceSource: resolver);

    private static Task<ExternalMemoryReservation> ReserveBoundToCardBAsync(InferenceSessionPool pool) =>
        pool.ReserveExternalAsync(
                new(ExecutionProviderKind.DirectMl, 1, 60, HardwareBindingKey: "card-b"),
                TestContext.Current.CancellationToken)
            .WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken);

    private static Task<SessionLease> LeaseAsync(
        InferenceSessionPool pool,
        ExecutionProviderKind provider,
        GpuAdapterAddress? adapter,
        ExecutionProviderKind? createdProvider = null,
        GpuAdapterAddress? createdAdapter = null,
        string hash = "model")
    {
        var key = new SessionPoolKey("adapter-test", null, null, provider, hash, 0, "default", "options")
        {
            SessionAdapter = adapter,
            EstimatedVramMb = 60,
        };
        return pool.GetLeaseReportingProviderAsync(
                key,
                _ => Task.FromResult(new CreatedPoolSession(
                    CreateSession(),
                    createdProvider ?? provider,
                    createdProvider is null ? adapter : createdAdapter)),
                TestContext.Current.CancellationToken)
            .WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken);
    }

    private static IReadOnlyList<DeviceMemorySnapshot> Snapshot(InferenceSessionPool pool) =>
        pool.CaptureResourceSnapshot(1, 0, Cards).DeviceMemory;

    private static IEnumerable<long> ResidentByCard(InferenceSessionPool pool) =>
        Snapshot(pool).OrderBy(d => d.DeviceIndex).Select(d => (long)d.ResidentMb);

    private static DeviceEntry Gpu(int index, string bindingKey) =>
        new(DeviceKind.DiscreteGpu, index, $"gpu-{index}", "NVIDIA", 8192, 0, [ExecutionProviderKind.DirectMl])
        {
            HardwareBindingKey = bindingKey
        };
}
