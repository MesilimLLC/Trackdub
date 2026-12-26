using Trackdub.Domain;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Tests;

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
}
