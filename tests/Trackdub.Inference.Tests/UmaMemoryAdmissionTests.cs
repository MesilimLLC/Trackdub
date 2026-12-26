using Trackdub.Domain;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Tests;

[Collection("InferenceSessionPool")]
public sealed class UmaMemoryAdmissionTests
{
    [Theory]
    [InlineData(8_192, 3_072)]   // 8 GB Mac: reserves 5,120 MB for macOS + UI
    [InlineData(16_384, 9_831)]  // 16 GB Mac: reserves 6,553 MB (~40%) for macOS + UI
    [InlineData(24_576, 15_975)] // 24 GB Mac: reserves 8,601 MB (~35%) for macOS + UI
    [InlineData(32_768, 22_938)] // 32 GB Mac: reserves 9,830 MB (~30%) for macOS + UI
    public void ScaleUnifiedMemoryBudgetMb_PreservesOsHeadroomAcrossMacTiers(long totalPhysicalMb, long expectedBudgetMb)
    {
        long actual = InferenceSessionPool.ScaleUnifiedMemoryBudgetMb(totalPhysicalMb);
        Assert.Equal(expectedBudgetMb, actual);
    }

    [Fact]
    public void ScaleUnifiedMemoryBudgetMb_On16GbHost_AdmitsParakeetAndBlocksQwen3Asr06b()
    {
        long budget16Gb = InferenceSessionPool.ScaleUnifiedMemoryBudgetMb(16_384);
        Assert.True(budget16Gb >= 5_118, $"Expected 16 GB UMA budget ({budget16Gb} MB) to admit Parakeet (~5,118 MB).");
        Assert.True(budget16Gb < 13_274, $"Expected 16 GB UMA budget ({budget16Gb} MB) to block Qwen3-ASR 0.6B (~13,274 MB).");
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void ScaleUnifiedMemoryBudgetMb_MissingTelemetry_FallsBackToHostFloor(long totalPhysicalMb)
    {
        Assert.Equal(
            InferenceSessionPool.HostMemoryBudgetFloorMb,
            InferenceSessionPool.ScaleUnifiedMemoryBudgetMb(totalPhysicalMb));
    }

    [Fact]
    public void EffectiveUnifiedBudgetMb_TightensUnderMemoryPressureWithoutDoubleSubtractingResidentSessions()
    {
        const long staticBudgetMb = 9_830;

        // Low available memory (2,500 MB) leaves 452 MB above the 2,048 MB OS reserve.
        Assert.Equal(452, InferenceSessionPool.EffectiveUnifiedBudgetMb(staticBudgetMb, 2_500, 0, hasExplicitOverride: false));

        // If 3,000 MB is already resident in the pool, it is added back so it isn't subtracted twice.
        Assert.Equal(3_452, InferenceSessionPool.EffectiveUnifiedBudgetMb(staticBudgetMb, 2_500, 3_000, hasExplicitOverride: false));

        // Ample available memory never raises the budget above the static cap.
        Assert.Equal(staticBudgetMb, InferenceSessionPool.EffectiveUnifiedBudgetMb(staticBudgetMb, 14_000, 0, hasExplicitOverride: false));
    }

    [Theory]
    [InlineData(null)]
    [InlineData(0L)]
    [InlineData(-100L)]
    public void EffectiveUnifiedBudgetMb_MissingLiveTelemetry_KeepsStaticBudget(long? availableMb)
    {
        Assert.Equal(9_830, InferenceSessionPool.EffectiveUnifiedBudgetMb(9_830, availableMb, 0, hasExplicitOverride: false));
    }

    [Fact]
    public void EffectiveUnifiedBudgetMb_ExplicitOverride_IgnoresDynamicPressureTightening()
    {
        Assert.Equal(12_288, InferenceSessionPool.EffectiveUnifiedBudgetMb(12_288, 1_500, 0, hasExplicitOverride: true));
    }

    [Fact]
    public async Task UnifiedMemoryPool_CpuAndCoreMl_ShareSingleBudgetAndEvictEachOther()
    {
        using var pool = new InferenceSessionPool(
            maxSessions: 8,
            memoryBudgetMb: 6_000,
            hostMemoryBudgetMb: 6_000,
            useUnifiedMemoryPool: true,
            availableHostMemoryMbReader: static () => 14_000);

        var cpuKey = new SessionPoolKey("uma-test", "m1", "v1", ExecutionProviderKind.Cpu, "cpu-1", 0, "default")
        {
            EstimatedVramMb = 3_500,
        };
        var coreMlKey = new SessionPoolKey("uma-test", "m2", "v1", ExecutionProviderKind.CoreMl, "cml-1", 0, "default")
        {
            EstimatedVramMb = 3_500,
        };

        using SessionLease cpuLease = await pool.GetLeaseAsync(
            cpuKey, _ => Task.FromResult(InferenceSessionPoolTests.CreateMinimalSession()), CancellationToken.None);

        // With 3,500 MB leased on CPU, Core ML cannot allocate another 3,500 MB out of a 6,000 MB unified pool.
        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(250));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => pool.GetLeaseAsync(coreMlKey, _ => Task.FromResult(InferenceSessionPoolTests.CreateMinimalSession()), cts.Token));

        // Once CPU releases, Core ML evicts the idle CPU session and fits in the shared pool.
        cpuLease.Dispose();
        using SessionLease coreMlLease = await pool.GetLeaseAsync(
            coreMlKey, _ => Task.FromResult(InferenceSessionPoolTests.CreateMinimalSession()), CancellationToken.None);
        Assert.NotNull(coreMlLease.Session);
        Assert.Equal(1, pool.ResidentCount);
    }

    [Fact]
    public async Task UnifiedMemoryPool_InsufficientLiveHeadroom_RejectsAdmission()
    {
        using var pool = new InferenceSessionPool(
            maxSessions: 8,
            memoryBudgetMb: 9_830,
            hostMemoryBudgetMb: 9_830,
            useUnifiedMemoryPool: true,
            availableHostMemoryMbReader: static () => 2_500);

        var key = new SessionPoolKey("uma-test", "m-pressure", "v1", ExecutionProviderKind.CoreMl, "p-1", 0, "default")
        {
            EstimatedVramMb = 1_024,
        };

        // Effective budget is (2,500 - 2,048) = 452 MB < 1,024 MB request.
        await Assert.ThrowsAsync<InvalidOperationException>(
            () => pool.GetLeaseAsync(key, _ => Task.FromResult(InferenceSessionPoolTests.CreateMinimalSession()), CancellationToken.None));
    }

    [Fact]
    public async Task UnifiedMemoryPool_ExplicitOverride_BypassesLiveHeadroomTightening()
    {
        using var pool = new InferenceSessionPool(
            maxSessions: 8,
            memoryBudgetMb: 9_830,
            hostMemoryBudgetMb: 9_830,
            useUnifiedMemoryPool: true,
            availableHostMemoryMbReader: static () => 2_500,
            hasExplicitUnifiedBudgetOverride: true);

        var key = new SessionPoolKey("uma-test", "m-override", "v1", ExecutionProviderKind.CoreMl, "o-1", 0, "default")
        {
            EstimatedVramMb = 1_024,
        };

        using SessionLease lease = await pool.GetLeaseAsync(
            key, _ => Task.FromResult(InferenceSessionPoolTests.CreateMinimalSession()), CancellationToken.None);
        Assert.NotNull(lease.Session);
    }

    [Fact]
    public async Task UnifiedMemoryPool_ExternalReservation_IsAddedBackToLiveBudget()
    {
        // Static cap 9,830 MB, live OS-available 6,000 MB, external model already resident at 4,000 MB.
        // Without external add-back: effective budget = (6,000 - 2,048) = 3,952 MB (blocks even 1,024 MB).
        // With external add-back:    effective budget = min(9,830, (6,000 - 2,048) + 4,000) = 7,952 MB
        // so 4,000 + 1,024 = 5,024 MB fits.
        long availableMb = 12_000;
        using var pool = new InferenceSessionPool(
            maxSessions: 8,
            memoryBudgetMb: 9_830,
            hostMemoryBudgetMb: 9_830,
            useUnifiedMemoryPool: true,
            availableHostMemoryMbReader: () => Volatile.Read(ref availableMb));

        using ExternalMemoryReservation external = await pool.ReserveExternalAsync(
            new ExternalReservationRequest(
                Provider: ExecutionProviderKind.CoreMl,
                DeviceId: 0,
                EstimatedMemoryMb: 4_000,
                EngineFamily: "genai-ext-test"),
            CancellationToken.None);
        Assert.NotNull(external);

        // Simulate OS-available memory dropping after the external model occupies RAM.
        Volatile.Write(ref availableMb, 6_000);

        var key = new SessionPoolKey("uma-test", "m-after-ext", "v1", ExecutionProviderKind.CoreMl, "ext-1", 0, "default")
        {
            EstimatedVramMb = 1_024,
        };

        using SessionLease lease = await pool.GetLeaseAsync(
            key, _ => Task.FromResult(InferenceSessionPoolTests.CreateMinimalSession()), CancellationToken.None);
        Assert.NotNull(lease.Session);
    }

    [Fact]
    public async Task UnifiedMemoryPool_PressureEviction_RetainsPendingDisposalAddBackWithinPass()
    {
        // Two idle 2,000 MB sessions are resident; OS reports 2,500 MB free while both occupy RAM.
        // Effective budget with both resident: min(9,830, (2,500 - 2,048) + 4,000) = 4,452 MB.
        // Requesting 1,500 MB needs 4,000 + 1,500 = 5,500 MB > 4,452 MB, so one idle session must be evicted.
        // Retaining pending disposal add-back keeps the pass budget at 4,452 MB while the evicted session
        // awaits disposal, so the remaining 2,000 + 1,500 = 3,500 MB fits without draining the second session.
        long availableMb = 12_000;
        using var pool = new InferenceSessionPool(
            maxSessions: 8,
            memoryBudgetMb: 9_830,
            hostMemoryBudgetMb: 9_830,
            useUnifiedMemoryPool: true,
            availableHostMemoryMbReader: () => Volatile.Read(ref availableMb));

        var k1 = new SessionPoolKey("uma-test", "idle-1", "v1", ExecutionProviderKind.CoreMl, "i1", 0, "default")
        {
            EstimatedVramMb = 2_000,
        };
        var k2 = new SessionPoolKey("uma-test", "idle-2", "v1", ExecutionProviderKind.CoreMl, "i2", 0, "default")
        {
            EstimatedVramMb = 2_000,
        };
        var k3 = new SessionPoolKey("uma-test", "incoming", "v1", ExecutionProviderKind.CoreMl, "i3", 0, "default")
        {
            EstimatedVramMb = 1_500,
        };

        using (SessionLease l1 = await pool.GetLeaseAsync(
            k1, _ => Task.FromResult(InferenceSessionPoolTests.CreateMinimalSession()), CancellationToken.None))
        {
        }

        using (SessionLease l2 = await pool.GetLeaseAsync(
            k2, _ => Task.FromResult(InferenceSessionPoolTests.CreateMinimalSession()), CancellationToken.None))
        {
        }

        Assert.Equal(2, pool.ResidentCount);

        // Simulate OS-available memory dropping once both 2,000 MB sessions are resident.
        Volatile.Write(ref availableMb, 2_500);

        using SessionLease l3 = await pool.GetLeaseAsync(
            k3, _ => Task.FromResult(InferenceSessionPoolTests.CreateMinimalSession()), CancellationToken.None);
        Assert.NotNull(l3.Session);
        Assert.Equal(2, pool.ResidentCount);
    }

    [Theory]
    [InlineData(null, null, 9_831L, 9_831L)]
    [InlineData(12_000L, null, 9_831L, 12_000L)]
    [InlineData(null, 8_000L, 9_831L, 8_000L)]
    [InlineData(12_000L, 8_000L, 9_831L, 8_000L)]
    [InlineData(6_000L, 10_000L, 9_831L, 6_000L)]
    public void ResolveUnifiedMemoryBudgetMb_AppliesOverridePrecedence(
        long? vramOverride,
        long? ramOverride,
        long defaultBudgetMb,
        long expectedBudgetMb) =>
        Assert.Equal(
            expectedBudgetMb,
            SharedPoolOptions.ResolveUnifiedMemoryBudgetMb(vramOverride, ramOverride, defaultBudgetMb));
}
