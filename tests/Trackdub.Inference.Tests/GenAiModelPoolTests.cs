using System.Collections.Concurrent;
using Microsoft.ML.OnnxRuntimeGenAI;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Contracts.Benchmarking;
using Trackdub.Domain;
using Trackdub.Inference.Onnx;
using Trackdub.Inference.Onnx.Pool;
using Xunit;

namespace Trackdub.Inference.Tests;

/// <summary>
/// Lifecycle tests for <see cref="GenAiModelPool"/> using fake resources — no native
/// <see cref="Model"/> construction or model downloads.
/// </summary>
public class GenAiModelPoolTests
{
    private static readonly TimeSpan HangGuard = TimeSpan.FromSeconds(30);

    private static InferenceSessionPool NewAdmissionPool(
        long hostBudgetMb = 100, long acceleratorBudgetMb = 100) =>
        new(maxSessions: 8, memoryBudgetMb: acceleratorBudgetMb, hostMemoryBudgetMb: hostBudgetMb);

    private static GenAiModelKey Key(
        string identity,
        long estimatedMb = 64,
        ExecutionProviderKind provider = ExecutionProviderKind.Cpu,
        string? modelId = "m1",
        string? variant = "v1",
        int? deviceId = null,
        DeviceKind? plannedDeviceKind = null,
        uint? hardwareVendorId = null,
        uint? hardwareDeviceId = null,
        string root = "/models/root",
        string? hardwareBindingKey = null,
        string? engineFamily = null,
        bool requirePreferredExecutionProvider = false) =>
        new(
            identity,
            modelId,
            variant,
            provider,
            deviceId,
            plannedDeviceKind,
            hardwareVendorId,
            hardwareDeviceId,
            estimatedMb,
            root,
            hardwareBindingKey: hardwareBindingKey,
            engineFamily: engineFamily,
            requirePreferredExecutionProvider: requirePreferredExecutionProvider);

    private static TaskCompletionSource StartSignal(
        ConcurrentDictionary<string, TaskCompletionSource> starts,
        GenAiModelKey key) =>
        starts.GetOrAdd(
            key.ModelRootIdentity,
            static _ => new(TaskCreationOptions.RunContinuationsAsynchronously));

    private static Func<GenAiModelKey, CancellationToken, Task<IGenAiModelResource>> TrackingFactory(
        List<FakeGenAiModelResource> created)
    {
        return (_, _) =>
        {
            var resource = new FakeGenAiModelResource();
            lock (created)
            {
                created.Add(resource);
            }
            return Task.FromResult<IGenAiModelResource>(resource);
        };
    }

    // CoreML accepts no selected device, so no macOS device entry offers a PCI identity for it.
    [Fact]
    public async Task GetLeaseAsync_RequiredCoreMlWithoutHardwareIdentity_IsNotRejectedForIt()
    {
        (_, string message) = await LoadMissingModelAsync(ExecutionProviderKind.CoreMl, required: true);

        Assert.DoesNotContain("hardware identity is incomplete", message);
    }

    // Windows device entries carry no PCI identity for the NVIDIA providers,
    // so requiring one of them must not require an identity.
    [Theory]
    [InlineData(ExecutionProviderKind.Cuda)]
    [InlineData(ExecutionProviderKind.TensorRt)]
    [InlineData(ExecutionProviderKind.TensorRTRtx)]
    public async Task GetLeaseAsync_RequiredNvidiaProviderWithoutHardwareIdentity_LoadsLikeAnOptionalOne(
        ExecutionProviderKind provider)
    {
        (Type, string) optional = await LoadMissingModelAsync(provider, required: false);
        (Type, string) required = await LoadMissingModelAsync(provider, required: true);

        Assert.Equal(optional, required);
    }

    [Fact]
    public async Task GetLeaseAsync_RequiredDirectMlWithoutHardwareIdentity_IsRejected()
    {
        (_, string message) = await LoadMissingModelAsync(ExecutionProviderKind.DirectMl, required: true);

        Assert.Contains("hardware identity is incomplete", message);
    }

    private static async Task<(Type, string)> LoadMissingModelAsync(ExecutionProviderKind provider, bool required)
    {
        using var admission = NewAdmissionPool(hostBudgetMb: 4096, acceleratorBudgetMb: 4096);
        using var pool = new GenAiModelPool(admission);
        var key = GenAiModelKey.Create(
            Path.Join(Path.GetTempPath(), "trackdub-missing-genai-model"),
            provider,
            requirePreferredExecutionProvider: required);

        Exception failure = await Assert.ThrowsAnyAsync<Exception>(
            () => pool.GetLeaseAsync(key, CancellationToken.None).WaitAsync(HangGuard));
        return (failure.GetType(), failure.Message);
    }

    [Fact]
    public async Task GetLeaseAsync_SameKey_ReusesSingleFactoryAndResource()
    {
        using var admission = NewAdmissionPool();
        var created = new List<FakeGenAiModelResource>();
        using var pool = new GenAiModelPool(admission, TrackingFactory(created));
        var key = Key("a");

        using (GenAiModelLease first = await pool.GetLeaseAsync(key, CancellationToken.None))
        {
            Assert.NotNull(first.Resource);
        }

        using GenAiModelLease second = await pool.GetLeaseAsync(key, CancellationToken.None)
            .WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Single(created);
        Assert.Same(created[0], second.Resource);
    }

    [Fact]
    public async Task GetLeaseAsync_CachedTokenizer_ReusedAcrossLeases_AndDroppedOnEviction()
    {
        using var admission = NewAdmissionPool();
        var created = new List<FakeGenAiModelResource>();
        using var pool = new GenAiModelPool(admission, TrackingFactory(created), maxEntries: 1);
        int tokenizerCreates = 0;

        FakeCachedTokenizer TokenizerFor(GenAiModelLease lease) =>
            lease.GetOrCreateCachedTokenizer<FakeCachedTokenizer>(_ =>
            {
                tokenizerCreates++;
                return new FakeCachedTokenizer();
            });

        FakeCachedTokenizer first;
        using (GenAiModelLease lease = await pool.GetLeaseAsync(Key("a"), CancellationToken.None))
        {
            first = TokenizerFor(lease);
        }

        using (GenAiModelLease lease = await pool.GetLeaseAsync(Key("a"), CancellationToken.None))
        {
            Assert.Same(first, TokenizerFor(lease));
        }

        Assert.Equal(1, tokenizerCreates);
        Assert.Equal(0, first.DisposeCount);

        // Capacity 1: leasing another key evicts the idle first entry, which must
        // drop (dispose) its cached tokenizer with the pooled model.
        using (GenAiModelLease lease = await pool.GetLeaseAsync(Key("b"), CancellationToken.None))
        {
            _ = lease;
        }

        Assert.Equal(1, first.DisposeCount);

        using (GenAiModelLease lease = await pool.GetLeaseAsync(Key("a"), CancellationToken.None))
        {
            Assert.NotSame(first, TokenizerFor(lease));
        }

        Assert.Equal(2, tokenizerCreates);
    }

    [Fact]
    public async Task GetLeaseAsync_CapacityTwo_KeepsTokenizerCachesWithTheirEntries()
    {
        using var admission = NewAdmissionPool(hostBudgetMb: 400);
        var created = new List<FakeGenAiModelResource>();
        using var pool = new GenAiModelPool(admission, TrackingFactory(created), maxEntries: 2);
        var keyA = Key("cache-a");
        var keyB = Key("cache-b");

        using GenAiModelLease a = await pool.GetLeaseAsync(keyA, CancellationToken.None);
        FakeCachedTokenizer tokenizerA = a.GetOrCreateCachedTokenizer(_ => new FakeCachedTokenizer());
        FakeCachedTokenizer tokenizerB;
        using (GenAiModelLease b = await pool.GetLeaseAsync(keyB, CancellationToken.None))
        {
            tokenizerB = b.GetOrCreateCachedTokenizer(_ => new FakeCachedTokenizer());
            Assert.NotSame(tokenizerA, tokenizerB);
        }

        using (GenAiModelLease b = await pool.GetLeaseAsync(keyB, CancellationToken.None))
        {
            Assert.Same(tokenizerB, b.GetOrCreateCachedTokenizer(_ => new FakeCachedTokenizer()));
        }

        a.Dispose();
        using (await pool.GetLeaseAsync(Key("cache-c"), CancellationToken.None).WaitAsync(HangGuard))
        {
            Assert.Equal(1, tokenizerA.DisposeCount + tokenizerB.DisposeCount);
            GenAiModelKey survivorKey = tokenizerA.DisposeCount == 0 ? keyA : keyB;
            FakeCachedTokenizer survivor = tokenizerA.DisposeCount == 0 ? tokenizerA : tokenizerB;
            using GenAiModelLease lease = await pool.GetLeaseAsync(survivorKey, CancellationToken.None)
                .WaitAsync(HangGuard);
            Assert.Same(survivor, lease.GetOrCreateCachedTokenizer(_ => new FakeCachedTokenizer()));
        }
    }

    [Fact]
    public async Task Dispose_ThrowingTokenizer_StillDisposesModelAndReservation()
    {
        using var admission = NewAdmissionPool(hostBudgetMb: 100);
        var created = new List<FakeGenAiModelResource>();
        var pool = new GenAiModelPool(admission, TrackingFactory(created), maxEntries: 1);
        using (GenAiModelLease lease = await pool.GetLeaseAsync(Key("throwing"), CancellationToken.None))
        {
            lease.GetOrCreateCachedTokenizer(_ => new ThrowingTokenizer());
        }

        Assert.Throws<AggregateException>(pool.Dispose);
        Assert.Equal(1, created[0].DisposeCount);
        using var replacement = new GenAiModelPool(admission, TrackingFactory(created), maxEntries: 1);
        using GenAiModelLease next = await replacement.GetLeaseAsync(Key("replacement", estimatedMb: 80), CancellationToken.None)
            .WaitAsync(HangGuard);
    }

    [Fact]
    public async Task Dispose_MultipleThrowingTokenizers_DisposesAllEntriesAndAggregatesFailures()
    {
        using var admission = NewAdmissionPool(hostBudgetMb: 400);
        var created = new List<FakeGenAiModelResource>();
        var pool = new GenAiModelPool(admission, TrackingFactory(created), maxEntries: 2);
        using (GenAiModelLease first = await pool.GetLeaseAsync(Key("throwing-a"), CancellationToken.None))
        {
            first.GetOrCreateCachedTokenizer(_ => new ThrowingTokenizer());
        }

        using (GenAiModelLease second = await pool.GetLeaseAsync(Key("throwing-b"), CancellationToken.None))
        {
            second.GetOrCreateCachedTokenizer(_ => new ThrowingTokenizer());
        }

        AggregateException failure = Assert.Throws<AggregateException>(pool.Dispose);

        Assert.Equal(2, failure.InnerExceptions.Count);
        Assert.All(failure.InnerExceptions, ex => Assert.IsType<InvalidOperationException>(ex));
        Assert.Equal(2, created.Count);
        Assert.All(created, resource => Assert.Equal(1, resource.DisposeCount));
    }

    [Fact]
    public async Task GetLeaseAsync_SameKey_ConcurrentWaiter_SerializesWithoutDisposing()
    {
        using var admission = NewAdmissionPool();
        var created = new List<FakeGenAiModelResource>();
        using var pool = new GenAiModelPool(admission, TrackingFactory(created));
        var key = Key("b");

        using GenAiModelLease first = await pool.GetLeaseAsync(key, CancellationToken.None);

        Task<GenAiModelLease> waiter = pool.GetLeaseAsync(key, CancellationToken.None);
        await Task.Delay(150);
        Assert.False(waiter.IsCompleted);

        // A cancelled waiter does not disturb the active lease or its resource.
        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(200));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => pool.GetLeaseAsync(key, cts.Token));
        Assert.Equal(0, created[0].DisposeCount);
        Assert.Single(created);

        first.Dispose();
        using GenAiModelLease second = await waiter.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Same(created[0], second.Resource);
    }

    [Fact]
    public async Task GetLeaseAsync_ABASequenceAtCapacityTwo_LoadsAOnce()
    {
        using var admission = NewAdmissionPool(hostBudgetMb: 400);
        var created = new List<FakeGenAiModelResource>();
        using var pool = new GenAiModelPool(admission, TrackingFactory(created), maxEntries: 2);
        var keyA = Key("seq-a");
        var keyB = Key("seq-b");

        IGenAiModelResource firstA;
        using (GenAiModelLease lease = await pool.GetLeaseAsync(keyA, CancellationToken.None))
        {
            firstA = lease.Resource;
        }

        using (await pool.GetLeaseAsync(keyB, CancellationToken.None))
        {
        }

        using GenAiModelLease secondA = await pool.GetLeaseAsync(keyA, CancellationToken.None)
            .WaitAsync(HangGuard);

        // A stayed resident across B: no reload, no disposal.
        Assert.Equal(2, created.Count);
        Assert.Same(firstA, secondA.Resource);
        Assert.All(created, resource => Assert.Equal(0, resource.DisposeCount));
    }

    [Fact]
    public async Task GetLeaseAsync_PastCapacityTwo_EvictsAndDisposesOldestIdle()
    {
        using var admission = NewAdmissionPool(hostBudgetMb: 400);
        var created = new List<FakeGenAiModelResource>();
        using var pool = new GenAiModelPool(admission, TrackingFactory(created), maxEntries: 2);

        using (await pool.GetLeaseAsync(Key("cap-a"), CancellationToken.None))
        {
        }

        using (await pool.GetLeaseAsync(Key("cap-b"), CancellationToken.None))
        {
        }

        using GenAiModelLease third = await pool.GetLeaseAsync(Key("cap-c"), CancellationToken.None)
            .WaitAsync(HangGuard);

        Assert.Equal(3, created.Count);
        // Exactly one idle entry was evicted and disposed (A/B release ticks can share a
        // millisecond, so which of them is "oldest" is not deterministic).
        Assert.Equal(1, created[0].DisposeCount + created[1].DisposeCount);
        Assert.Equal(0, created[2].DisposeCount);
        Assert.Same(created[2], third.Resource);
    }

    [Fact]
    public async Task TryGetWarmupLeaseAsync_AtCapacityTwo_DoesNotEvictResidentIdleModels()
    {
        using var admission = NewAdmissionPool(hostBudgetMb: 400);
        var created = new List<FakeGenAiModelResource>();
        using var pool = new GenAiModelPool(admission, TrackingFactory(created), maxEntries: 2);
        var capture = new BenchmarkPhaseCapture();
        using IDisposable? activation = BenchmarkPhaseCapture.Activate(capture);

        IGenAiModelResource firstA;
        using (GenAiModelLease lease = await pool.GetLeaseAsync(Key("warm-a"), CancellationToken.None))
        {
            firstA = lease.Resource;
        }

        using (await pool.GetLeaseAsync(Key("warm-b"), CancellationToken.None))
        {
        }

        // Review scenario: the next stage's warmup starts before the current stage
        // re-leases its resident-but-idle model (here A, the oldest idle). At capacity
        // the warmup must skip instead of evicting A for its slot.
        GenAiModelLease? warmup = await pool
            .TryGetWarmupLeaseAsync(Key("warm-c"), CancellationToken.None)
            .WaitAsync(HangGuard);

        Assert.Null(warmup);
        Assert.Equal(2, created.Count); // no warmup factory ran
        Assert.All(created, resource => Assert.Equal(0, resource.DisposeCount));
        Assert.Equal(1L, capture.SnapshotCounters()["genAiModelWarmupSkipped"]);

        // The current stage's model is still resident: same resource, no reload.
        using GenAiModelLease current = await pool.GetLeaseAsync(Key("warm-a"), CancellationToken.None)
            .WaitAsync(HangGuard);
        Assert.Same(firstA, current.Resource);
        Assert.Equal(2, created.Count);
    }

    [Fact]
    public async Task TryGetWarmupLeaseAsync_FreeSlot_CreatesAndKeepsResidentModelWarm()
    {
        using var admission = NewAdmissionPool(hostBudgetMb: 400);
        var created = new List<FakeGenAiModelResource>();
        using var pool = new GenAiModelPool(admission, TrackingFactory(created), maxEntries: 2);

        using (await pool.GetLeaseAsync(Key("slot-a"), CancellationToken.None))
        {
        }

        // One of two slots is free: the warmup creates its model normally.
        IGenAiModelResource warmed;
        using (GenAiModelLease? warmup = await pool
                   .TryGetWarmupLeaseAsync(Key("slot-b"), CancellationToken.None)
                   .WaitAsync(HangGuard))
        {
            Assert.NotNull(warmup);
            warmed = warmup!.Resource;
        }

        Assert.Equal(2, created.Count);
        Assert.All(created, resource => Assert.Equal(0, resource.DisposeCount));

        // Already-resident fast path: warming the same model again leases it in place.
        using (GenAiModelLease? again = await pool
                   .TryGetWarmupLeaseAsync(Key("slot-b"), CancellationToken.None)
                   .WaitAsync(HangGuard))
        {
            Assert.NotNull(again);
            Assert.Same(warmed, again!.Resource);
        }

        Assert.Equal(2, created.Count);

        // And the real stage acquire reuses the warmed model.
        using GenAiModelLease stage = await pool.GetLeaseAsync(Key("slot-b"), CancellationToken.None)
            .WaitAsync(HangGuard);
        Assert.Same(warmed, stage.Resource);
    }

    [Fact]
    public async Task TryGetWarmupLeaseAsync_AdmissionWouldEvict_SkipsDespiteFreeEntrySlot()
    {
        // Entry capacity is 2, but the 100 MB host bucket holds only one 80 MB model:
        // admitting the warmup would evict the resident idle model through external
        // admission even though an entry slot is free.
        using var admission = NewAdmissionPool(hostBudgetMb: 100);
        var created = new List<FakeGenAiModelResource>();
        using var pool = new GenAiModelPool(admission, TrackingFactory(created), maxEntries: 2);

        IGenAiModelResource resident;
        using (GenAiModelLease lease = await pool.GetLeaseAsync(
                   Key("budget-a", estimatedMb: 80), CancellationToken.None))
        {
            resident = lease.Resource;
        }

        GenAiModelLease? warmup = await pool
            .TryGetWarmupLeaseAsync(Key("budget-b", estimatedMb: 80), CancellationToken.None)
            .WaitAsync(HangGuard);

        Assert.Null(warmup);
        Assert.Single(created);
        Assert.Equal(0, created[0].DisposeCount);

        using GenAiModelLease current = await pool.GetLeaseAsync(
                Key("budget-a", estimatedMb: 80), CancellationToken.None)
            .WaitAsync(HangGuard);
        Assert.Same(resident, current.Resource);
    }

    [Theory]
    [InlineData(9170, 16384, 1)] // RTX 5070 12 GB scaled budgets: only the largest model fits
    [InlineData(4096, 4096, 1)]
    [InlineData(24172, 4096, 2)] // budget holds two largest-model estimates
    [InlineData(40000, 4096, 3)]
    [InlineData(1_000_000, 1_000_000, 3)] // capped at the pipeline's GenAI stage count
    public void GenAiModelPoolCapacity_ScalesWithBudget(long acceleratorMb, long hostMb, int expected)
    {
        Assert.Equal(expected, GenAiModelPoolCapacity.Resolve(acceleratorMb, hostMb));
    }

    [Fact]
    public void GenAiModelPoolCapacity_ExplicitOverrideAlwaysWins()
    {
        Assert.Equal(2, GenAiModelPoolCapacity.Resolve(4096, 4096, overrideEntries: 2));
        Assert.Equal(1, GenAiModelPoolCapacity.Resolve(1_000_000, 1_000_000, overrideEntries: 1));
    }

    [Fact]
    public void GenAiModelPool_DefaultCapacity_ResolvesFromAdmissionBudgets()
    {
        using var smallAdmission = NewAdmissionPool(hostBudgetMb: 100, acceleratorBudgetMb: 100);
        using var smallPool = new GenAiModelPool(smallAdmission, TrackingFactory([]));
        Assert.Equal(1, smallPool.MaxEntries);

        using var largeAdmission = NewAdmissionPool(hostBudgetMb: 30000, acceleratorBudgetMb: 30000);
        using var largePool = new GenAiModelPool(largeAdmission, TrackingFactory([]));
        Assert.Equal(2, largePool.MaxEntries);
    }

    [Fact]
    public async Task GetLeaseAsync_AtCapacity_EvictsOldestIdleBeforeNewFactoryPublishes()
    {
        using var admission = NewAdmissionPool();
        var created = new List<FakeGenAiModelResource>();
        using var pool = new GenAiModelPool(admission, TrackingFactory(created), maxEntries: 1);

        GenAiModelLease first = await pool.GetLeaseAsync(Key("a"), CancellationToken.None);
        first.Dispose(); // idle now

        // maxEntries=1: the second create must evict and dispose the idle first resource.
        using GenAiModelLease second = await pool.GetLeaseAsync(Key("b"), CancellationToken.None)
            .WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(2, created.Count);
        Assert.Equal(1, created[0].DisposeCount);
        Assert.Equal(0, created[1].DisposeCount);
    }

    [Fact]
    public async Task GetLeaseAsync_AllEntriesBusy_WaitsAndCancels_WithoutEphemeralCreate()
    {
        using var admission = NewAdmissionPool();
        var created = new List<FakeGenAiModelResource>();
        using var pool = new GenAiModelPool(admission, TrackingFactory(created), maxEntries: 1);

        GenAiModelLease held = await pool.GetLeaseAsync(Key("a"), CancellationToken.None);

        // The only entry is leased: a different key can only wait — no ephemeral create.
        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(300));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => pool.GetLeaseAsync(Key("b"), cts.Token));
        Assert.Single(created);

        held.Dispose();
        using GenAiModelLease after = await pool.GetLeaseAsync(Key("b"), CancellationToken.None)
            .WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(2, created.Count);
        Assert.Equal(1, created[0].DisposeCount); // evicted to make room
    }

    [Fact]
    public async Task GetLeaseAsync_FactoryFailure_ReleasesExternalReservation()
    {
        using var admission = NewAdmissionPool(hostBudgetMb: 100);
        int calls = 0;
        using var pool = new GenAiModelPool(
            admission,
            (_, _) =>
            {
                calls++;
                return Task.FromException<IGenAiModelResource>(
                    new InvalidOperationException("synthetic native load failure"));
            });

        await Assert.ThrowsAsync<InvalidOperationException>(
            () => pool.GetLeaseAsync(Key("a", estimatedMb: 80), CancellationToken.None));
        Assert.Equal(1, calls);

        // A full-budget external reservation succeeds only if the failed create left no
        // pending or live accounting behind.
        using ExternalMemoryReservation probe = await admission.ReserveExternalAsync(new(ExecutionProviderKind.Cpu, null, 100), CancellationToken.None)
            .WaitAsync(TimeSpan.FromSeconds(5));
        Assert.NotNull(probe);
    }

    [Fact]
    public async Task OnnxAdmission_EvictsIdleGenAiReservation()
    {
        using var admission = NewAdmissionPool(hostBudgetMb: 100);
        var created = new List<FakeGenAiModelResource>();
        using var pool = new GenAiModelPool(admission, TrackingFactory(created));
        var onnxKey = new SessionPoolKey("eng", null, null, ExecutionProviderKind.Cpu, "gen1", 0, "default")
        {
            EstimatedVramMb = 80,
        };

        GenAiModelLease lease = await pool.GetLeaseAsync(Key("a", estimatedMb: 80), CancellationToken.None);
        lease.Dispose(); // idle and eviction-eligible

        using SessionLease onnx = await admission.GetLeaseAsync(
            onnxKey, _ => Task.FromResult(InferenceSessionPoolTests.CreateMinimalSession()),
            CancellationToken.None).WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(1, created[0].DisposeCount);
        Assert.NotNull(onnx.Session);
    }

    [Fact]
    public async Task StageEndEviction_RetainsGenAiResidentByEngineFamily()
    {
        using var admission = NewAdmissionPool(hostBudgetMb: 200);
        var resources = new Dictionary<string, FakeGenAiModelResource>(StringComparer.Ordinal);
        using var pool = new GenAiModelPool(
            admission,
            (key, _) =>
            {
                var resource = new FakeGenAiModelResource();
                resources.Add(key.ModelRootIdentity, resource);
                return Task.FromResult<IGenAiModelResource>(resource);
            },
            maxEntries: 2);
        GenAiModelKey retainedKey = Key(
            "retained", estimatedMb: 40, modelId: "shared", variant: "fp16", engineFamily: "next-engine");
        GenAiModelKey otherFamilyKey = Key(
            "other", estimatedMb: 40, modelId: "shared", variant: "fp16", engineFamily: "other-engine");
        Assert.Equal("next-engine", retainedKey.EngineFamily);
        Assert.Equal("other-engine", otherFamilyKey.EngineFamily);

        using (await pool.GetLeaseAsync(retainedKey, CancellationToken.None)) { }
        using (await pool.GetLeaseAsync(otherFamilyKey, CancellationToken.None)) { }

        Assert.Equal(1, admission.EvictIdleExternalReservationsExcept(
            new StageModelResidency("next-engine", "shared", "fp16", ExecutionProviderKind.Cpu)));
        Assert.Equal(0, resources[retainedKey.ModelRootIdentity].DisposeCount);
        Assert.Equal(1, resources[otherFamilyKey.ModelRootIdentity].DisposeCount);

        using GenAiModelLease retainedAgain = await pool.GetLeaseAsync(retainedKey, CancellationToken.None);
        Assert.Same(resources[retainedKey.ModelRootIdentity], retainedAgain.Resource);
        Assert.Equal(2, resources.Count);
    }

    [Fact]
    public async Task OnnxAdmission_CannotEvictBusyGenAi_UntilLeaseReleased()
    {
        using var admission = NewAdmissionPool(hostBudgetMb: 100);
        var created = new List<FakeGenAiModelResource>();
        using var pool = new GenAiModelPool(admission, TrackingFactory(created));
        var onnxKey = new SessionPoolKey("eng", null, null, ExecutionProviderKind.Cpu, "gen2", 0, "default")
        {
            EstimatedVramMb = 80,
        };

        using GenAiModelLease held = await pool.GetLeaseAsync(Key("a", estimatedMb: 80), CancellationToken.None);

        // The 80 MB request cannot fit while the 80 MB GenAI lease is held. Follow the
        // same acquire through release instead of racing cancellation against stall detection.
        Task<SessionLease> pending = admission.GetLeaseAsync(
            onnxKey, _ => Task.FromResult(InferenceSessionPoolTests.CreateMinimalSession()), CancellationToken.None);
        Assert.False(pending.IsCompleted, "Admission should wait for the busy GenAI lease.");
        Assert.Equal(0, created[0].DisposeCount);

        held.Dispose();
        using SessionLease onnx = await pending.AwaitWithHangGuard("admission did not complete after the busy lease was released");
        Assert.Equal(1, created[0].DisposeCount);
        Assert.NotNull(onnx.Session);
    }

    [Fact]
    public async Task Dispose_IdleAndLeasedEntries_LeavesSafeTeardown()
    {
        // Host budget 200 fits both 64MB reservations — entry "a" stays leased (busy), so
        // admission cannot evict it and "b" must fit alongside rather than replacing it.
        using var admission = NewAdmissionPool(hostBudgetMb: 200);
        var created = new List<FakeGenAiModelResource>();
        var pool = new GenAiModelPool(admission, TrackingFactory(created), maxEntries: 2);

        GenAiModelLease leased = await pool.GetLeaseAsync(Key("a"), CancellationToken.None);
        using GenAiModelLease idle = await pool.GetLeaseAsync(Key("b"), CancellationToken.None);
        idle.Dispose(); // b idle, a still leased

        pool.Dispose();
        pool.Dispose(); // idempotent

        Assert.Equal(1, created[1].DisposeCount); // idle b disposed by teardown
        Assert.Equal(0, created[0].DisposeCount); // leased a waits for its lease

        leased.Dispose(); // returning lease disposes the evicted entry
        Assert.Equal(1, created[0].DisposeCount);

        await Assert.ThrowsAsync<ObjectDisposedException>(
            () => pool.GetLeaseAsync(Key("c"), CancellationToken.None));
    }

    [Fact]
    public void GenAiModelKey_Equality_AndNormalization()
    {
        var temp = Path.Join(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(temp);
        try
        {
            File.WriteAllText(Path.Join(temp, "genai_config.json"), "{}");

            var a = GenAiModelKey.Create(temp, ExecutionProviderKind.Cpu, "QWEN", "BF16");
            var b = GenAiModelKey.Create(temp, ExecutionProviderKind.Cpu, "qwen", "bf16");
            var c = GenAiModelKey.Create(temp, ExecutionProviderKind.DirectMl, "qwen", "bf16");
            var d = GenAiModelKey.Create(temp, ExecutionProviderKind.Cpu, "other", "bf16");
            var e = GenAiModelKey.Create(temp, ExecutionProviderKind.Cpu, "qwen", "int8");
            var f = GenAiModelKey.Create(temp, ExecutionProviderKind.Cpu, "qwen", "bf16", engineFamily: "phi-genai");
            var g = GenAiModelKey.Create(temp, ExecutionProviderKind.Cpu, "qwen", "bf16", engineFamily: "qwen-genai");
            var gpuA = GenAiModelKey.Create(
                temp, ExecutionProviderKind.DirectMl, "qwen", "bf16", deviceId: 1,
                plannedDeviceKind: DeviceKind.DiscreteGpu, hardwareVendorId: 0x10DE, hardwareDeviceId: 0x2684);
            var gpuB = GenAiModelKey.Create(
                temp, ExecutionProviderKind.DirectMl, "qwen", "bf16", deviceId: 1,
                plannedDeviceKind: DeviceKind.DiscreteGpu, hardwareVendorId: 0x10DE, hardwareDeviceId: 0x2704);
            var sameModelOtherBinding = GenAiModelKey.Create(
                temp, ExecutionProviderKind.DirectMl, "qwen", "bf16", deviceId: 1,
                plannedDeviceKind: DeviceKind.DiscreteGpu, hardwareVendorId: 0x10DE, hardwareDeviceId: 0x2684,
                hardwareBindingKey: "hmac-sha256-v1:other-adapter");

            Assert.Equal(a, b);   // id/variant casing normalized
            Assert.Equal(a.GetHashCode(), b.GetHashCode());
            Assert.NotEqual(a, c); // provider discriminates
            Assert.NotEqual(a, d); // model id discriminates
            Assert.NotEqual(a, e); // variant discriminates
            Assert.NotEqual(f, g); // engine family discriminates external-resident retention
            Assert.NotEqual(gpuA, gpuB); // planned physical adapter discriminates
            Assert.NotEqual(gpuA, sameModelOtherBinding); // opaque physical identity also discriminates

            var otherRoot = GenAiModelKey.Create(
                Path.Join(temp, "sub"), ExecutionProviderKind.Cpu, "qwen", "bf16");
            Assert.NotEqual(a, otherRoot); // root identity discriminates
        }
        finally
        {
            Directory.Delete(temp, recursive: true);
        }
    }

    [Fact]
    public async Task GenAiModelKey_AsyncIdentity_TracksWeightReplacementAtSamePath()
    {
        string root = Path.Join(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        string weightsPath = Path.Join(root, "model.onnx_data");
        DateTime timestamp = DateTime.UtcNow.AddMinutes(-5);
        try
        {
            File.WriteAllText(Path.Join(root, "genai_config.json"), "{}");
            File.WriteAllBytes(weightsPath, [0x01, 0x02, 0x03, 0x04]);
            File.SetLastWriteTimeUtc(weightsPath, timestamp);
            GenAiModelKey before = await GenAiModelKey.CreateAsync(root, ExecutionProviderKind.Cpu);

            File.WriteAllBytes(weightsPath, [0x05, 0x06, 0x07, 0x08]);
            File.SetLastWriteTimeUtc(weightsPath, timestamp);
            new SessionPoolModelContentHashCacheInvalidator().Invalidate(weightsPath);
            GenAiModelKey after = await GenAiModelKey.CreateAsync(root, ExecutionProviderKind.Cpu);

            Assert.NotEqual(before.ModelRootIdentity, after.ModelRootIdentity);
        }
        finally
        {
            new SessionPoolModelContentHashCacheInvalidator().Invalidate(weightsPath);
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void GenAiModelKey_Estimate_FloorsAndTracksSize()
    {
        Assert.Equal(1024, GenAiModelKey.EstimateMemoryMb(null));
        Assert.Equal(1024, GenAiModelKey.EstimateMemoryMb("/nonexistent/path/that/does/not/exist"));

        var temp = Path.Join(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(temp);
        try
        {
            Assert.Equal(1024, GenAiModelKey.EstimateMemoryMb(temp)); // empty root floors

            File.WriteAllText(Path.Join(temp, "a.bin"), "tiny");
            Assert.Equal(1024, GenAiModelKey.EstimateMemoryMb(temp)); // small still floors

            // Sparse-ish large file: 600MB -> 2*600+256 = 1456 MB.
            string bigPath = Path.Join(temp, "weights.bin");
            using (var stream = new FileStream(bigPath, FileMode.Create))
            {
                stream.SetLength(600L * 1024 * 1024);
            }
            Assert.Equal(1456, GenAiModelKey.EstimateMemoryMb(temp));
        }
        finally
        {
            Directory.Delete(temp, recursive: true);
        }
    }

    [Fact]
    public async Task GetLeaseAsync_TwoColdKeysAtCapacity_ContenderNeverHangsOrCreatesEphemeral()
    {
        // TCS-barriered factories make the contention deterministic: A's creation is
        // mid-flight when B arrives at a full pool; B must wait on capacity (never an
        // ephemeral second create), then create exactly once after A's lease frees.
        using var admission = NewAdmissionPool(hostBudgetMb: 400);
        var factoryGates = new ConcurrentDictionary<string, TaskCompletionSource<IGenAiModelResource>>();
        var factoryStarts = new ConcurrentDictionary<string, TaskCompletionSource>(StringComparer.Ordinal);
        int factoryCalls = 0;
        using var pool = new GenAiModelPool(
            admission,
            (key, _) =>
            {
                // Count before signalling: a waiter that resumes on the signal must already
                // be able to read this call.
                Interlocked.Increment(ref factoryCalls);
                TaskCompletionSource<IGenAiModelResource> gate = factoryGates
                    .GetOrAdd(key.ModelRootIdentity, static _ => new());
                StartSignal(factoryStarts, key).TrySetResult();
                return gate.Task;
            },
            maxEntries: 1);

        var keyA = Key("race-a");
        var keyB = Key("race-b");
        TaskCompletionSource startA = StartSignal(factoryStarts, keyA);
        TaskCompletionSource startB = StartSignal(factoryStarts, keyB);

        // Await each factory's own start signal instead of polling factoryCalls for a fixed
        // duration: the wait ends the moment the factory runs, and this thread is released
        // rather than spinning for a budget the handoff may need that thread to meet.
        Task<GenAiModelLease> leaseA = pool.GetLeaseAsync(keyA, CancellationToken.None);
        await startA.Task.AwaitWithHangGuard("A's factory never started");

        Task<GenAiModelLease> leaseB = pool.GetLeaseAsync(keyB, CancellationToken.None);
        await Task.Delay(100); // probe window, not synchronization: room for B to create ephemerally
        Assert.False(leaseB.IsCompleted);
        Assert.False(startB.Task.IsCompleted); // B cannot even start its factory while capacity is busy
        Assert.Equal(1, Volatile.Read(ref factoryCalls));

        // Publish A; A stays leased so B still cannot create.
        factoryGates[keyA.ModelRootIdentity].SetResult(new FakeGenAiModelResource());
        using GenAiModelLease heldA = await leaseA.AwaitWithHangGuard("A's lease never resolved");
        await Task.Delay(100); // probe window, as above
        Assert.False(leaseB.IsCompleted);
        Assert.False(startB.Task.IsCompleted);
        Assert.Equal(1, Volatile.Read(ref factoryCalls));

        // Freeing A lets B evict it and create exactly once.
        heldA.Dispose();
        await startB.Task.AwaitWithHangGuard("B's factory never started after A's lease was freed");
        Assert.Equal(2, Volatile.Read(ref factoryCalls));
        factoryGates.GetOrAdd(keyB.ModelRootIdentity, static _ => new())
            .SetResult(new FakeGenAiModelResource());
        using GenAiModelLease finalB = await leaseB.AwaitWithHangGuard("B's lease never resolved");
        Assert.Equal(2, Volatile.Read(ref factoryCalls));
        Assert.NotNull(finalB.Resource);
    }

    [Fact]
    public async Task GetLeaseAsync_CancelledAfterFactoryStarts_DisposesResourceAndReservation()
    {
        // An injected factory may ignore the caller token entirely: the pool must still
        // throw cancellation and dispose both the completed resource and its reservation.
        using var admission = NewAdmissionPool(hostBudgetMb: 100);
        var factoryStarted = new TaskCompletionSource();
        var completeFactory = new TaskCompletionSource<IGenAiModelResource>();
        using var pool = new GenAiModelPool(
            admission,
            (_, _) =>
            {
                factoryStarted.TrySetResult();
                return completeFactory.Task;
            });

        using var cts = new CancellationTokenSource();
        Task<GenAiModelLease> acquire = pool.GetLeaseAsync(Key("c1", estimatedMb: 80), cts.Token);
        await factoryStarted.Task.AwaitWithHangGuard("the factory never started");

        await cts.CancelAsync();
        var fake = new FakeGenAiModelResource();
        completeFactory.SetResult(fake);

        // The assertion is that cancellation is observed. The guard only bounds how long we
        // wait for that verdict, so a loaded runner cannot pass a five-second budget off as
        // the deadlock this test exists to catch.
        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => acquire.AwaitWithHangGuard("the cancelled acquire never reported cancellation"));
        Assert.Equal(1, fake.DisposeCount);

        // No hidden accounting: a full-bucket reservation must fit.
        using ExternalMemoryReservation probe = await admission.ReserveExternalAsync(new(ExecutionProviderKind.Cpu, null, 100), CancellationToken.None)
            .AwaitWithHangGuard("the post-cancellation accounting probe never completed");
        Assert.NotNull(probe);
    }

    [Fact]
    public async Task GetLeaseAsync_FactoryCompletesDuringPoolDispose_NothingPublishes()
    {
        using var admission = NewAdmissionPool(hostBudgetMb: 100);
        var factoryStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var completeFactory = new TaskCompletionSource<IGenAiModelResource>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var pool = new GenAiModelPool(
            admission,
            (_, _) =>
            {
                factoryStarted.TrySetResult();
                return completeFactory.Task;
            });

        Task<GenAiModelLease> acquire = pool.GetLeaseAsync(Key("d1", estimatedMb: 80), CancellationToken.None);
        await factoryStarted.Task.AwaitWithHangGuard("the factory never started");

        // Keep construction in flight while disposal marks the pool. Await disposal instead
        // of tying up a test worker polling a separate thread-pool work item.
        await Task.Run(pool.Dispose).AwaitWithHangGuard("disposal did not finish while the factory was in flight");
        Assert.True(pool.IsDisposed);

        var fake = new FakeGenAiModelResource();
        completeFactory.SetResult(fake);

        // The create observes disposal between factory completion and publish: the resource
        // and reservation are torn down and the acquire reports ODE instead of a lease.
        await Assert.ThrowsAsync<ObjectDisposedException>(
            () => acquire.AwaitWithHangGuard("the acquire never observed pool disposal"));
        Assert.Equal(1, fake.DisposeCount);

        using ExternalMemoryReservation probe = await admission.ReserveExternalAsync(new(ExecutionProviderKind.Cpu, null, 100), CancellationToken.None)
            .AwaitWithHangGuard("the post-disposal accounting probe never completed");
        Assert.NotNull(probe);
    }

    [Fact]
    public void GenAiModelKey_RevisionHash_DiscriminatesAndNormalizes()
    {
        var temp = Path.Join(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(temp);
        try
        {
            File.WriteAllText(Path.Join(temp, "genai_config.json"), "{}");
            const string revA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
            const string revB = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

            var a = GenAiModelKey.Create(temp, ExecutionProviderKind.Cpu, "m", "v", modelRevisionHash: revA);
            var aUpper = GenAiModelKey.Create(temp, ExecutionProviderKind.Cpu, "m", "v", modelRevisionHash: revA.ToUpperInvariant());
            var b = GenAiModelKey.Create(temp, ExecutionProviderKind.Cpu, "m", "v", modelRevisionHash: revB);
            var none = GenAiModelKey.Create(temp, ExecutionProviderKind.Cpu, "m", "v");

            Assert.Equal(a, aUpper);  // digest casing normalized
            Assert.NotEqual(a, b);    // same path/config/id/variant, different resolved revision
            Assert.NotEqual(a, none); // resolved revision vs fallback identity
        }
        finally
        {
            Directory.Delete(temp, recursive: true);
        }
    }

    [Fact]
    public async Task GetLeaseAsync_RecordsHitMissCreateCounters()
    {
        var capture = new BenchmarkPhaseCapture();
        using IDisposable? activation = BenchmarkPhaseCapture.Activate(capture);
        using var admission = NewAdmissionPool();
        var created = new List<FakeGenAiModelResource>();
        using var pool = new GenAiModelPool(admission, TrackingFactory(created));
        var key = Key("ctr");

        // Cold request: exactly one miss classification, one create, zero hits.
        using (await pool.GetLeaseAsync(key, CancellationToken.None))
        {
        }

        IReadOnlyDictionary<string, long> counts = capture.SnapshotCounters();
        Assert.Equal(1L, counts["genAiModelMiss"]);
        Assert.Equal(1L, counts["genAiModelCreate"]);
        Assert.False(counts.ContainsKey("genAiModelHit"));

        // Warm request: one hit, still one create and one miss cumulatively.
        using (await pool.GetLeaseAsync(key, CancellationToken.None))
        {
        }

        counts = capture.SnapshotCounters();
        Assert.Equal(1L, counts["genAiModelMiss"]);
        Assert.Equal(1L, counts["genAiModelHit"]);
        Assert.Equal(1L, counts["genAiModelCreate"]);
    }

    [Fact]
    public async Task GetLeaseAsync_MissNotDoubleCounted_WhenEntryAppearsDuringWait()
    {
        using var admission = NewAdmissionPool();
        var capture = new BenchmarkPhaseCapture();
        using IDisposable? activation = BenchmarkPhaseCapture.Activate(capture);
        var factoryStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var factoryReady = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var pool = new GenAiModelPool(
            admission,
            async (_, _) =>
            {
                factoryStarted.SetResult();
                await factoryReady.Task.ConfigureAwait(false);
                return new FakeGenAiModelResource();
            });
        var key = Key("ctr2");

        Task<GenAiModelLease> creator = pool.GetLeaseAsync(key, CancellationToken.None);
        await factoryStarted.Task.WaitAsync(HangGuard);

        // Waiter arrives mid-create: its request is a miss at arrival and must stay one miss.
        // The miss is recorded before the waiter's first await (the creator holds the create
        // gate), so it is observable as soon as GetLeaseAsync returns.
        Task<GenAiModelLease> waiter = pool.GetLeaseAsync(key, CancellationToken.None);
        Assert.False(waiter.IsCompleted);
        Assert.Equal(2L, capture.SnapshotCounters().GetValueOrDefault("genAiModelMiss"));

        // Completing the factory resumes the pool on thread-pool continuations, so these are
        // hang guards sized for a saturated CI runner, not timing assertions.
        factoryReady.SetResult();
        using GenAiModelLease first = await creator.WaitAsync(HangGuard);
        first.Dispose();
        using GenAiModelLease second = await waiter.WaitAsync(HangGuard);

        IReadOnlyDictionary<string, long> counts = capture.SnapshotCounters();
        Assert.Equal(1L, counts["genAiModelCreate"]);
        Assert.Equal(2L, counts["genAiModelMiss"]);
        Assert.False(counts.ContainsKey("genAiModelHit"));
    }

    [Fact]
    public async Task GetLeaseAsync_AdmissionDisposedMidCreate_RollsBackPublish()
    {
        var admission = NewAdmissionPool(hostBudgetMb: 100);
        var factoryStarted = new TaskCompletionSource();
        var completeFactory = new TaskCompletionSource<IGenAiModelResource>();
        var pool = new GenAiModelPool(
            admission,
            (_, _) =>
            {
                factoryStarted.TrySetResult();
                return completeFactory.Task;
            });

        Task<GenAiModelLease> acquire = pool.GetLeaseAsync(
            Key("x1", estimatedMb: 80), CancellationToken.None);
        await factoryStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // The reservation is live but its idle callback is not registered yet — admission
        // disposal must remove the accounting so publish-time registration fails.
        admission.Dispose();

        var fake = new FakeGenAiModelResource();
        completeFactory.SetResult(fake);

        // Rollback: acquire fails, the completed resource is disposed exactly once, and
        // nothing unaccounted stays published.
        await Assert.ThrowsAsync<ObjectDisposedException>(
            () => acquire.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal(1, fake.DisposeCount);

        await Assert.ThrowsAsync<ObjectDisposedException>(
            () => pool.GetLeaseAsync(Key("x2"), CancellationToken.None)
                .WaitAsync(TimeSpan.FromSeconds(5)));

        pool.Dispose();
    }

    private sealed class ThrowingTokenizer : IDisposable
    {
        public void Dispose() => throw new InvalidOperationException("Tokenizer disposal failed.");
    }

    private sealed class FakeCachedTokenizer : IDisposable
    {
        private int disposeCount;

        public int DisposeCount => Volatile.Read(ref disposeCount);

        public void Dispose() => Interlocked.Increment(ref disposeCount);
    }

    private sealed class FakeGenAiModelResource : IGenAiModelResource
    {
        private int disposeCount;

        public int DisposeCount => Volatile.Read(ref disposeCount);

        public Model Model => throw new NotSupportedException("Fake resource has no native model.");

        public void Dispose() => Interlocked.Increment(ref disposeCount);
    }
}
