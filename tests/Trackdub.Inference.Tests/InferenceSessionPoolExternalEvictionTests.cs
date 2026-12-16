using Trackdub.Contracts;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Tests;

public sealed class InferenceSessionPoolExternalEvictionTests
{
    [Fact]
    public async Task EvictIdleExternalReservationsExcept_RetainsUpcomingStageResident()
    {
        using var pool = new InferenceSessionPool(maxSessions: 8, hostMemoryBudgetMb: 200);
        using ExternalMemoryReservation retained = await pool.ReserveExternalAsync(
            new(ExecutionProviderKind.Cpu, null, 40, ModelId: "next-model", Variant: "fp16", EngineFamily: "next-engine"),
            CancellationToken.None);
        ExternalMemoryReservation evicted = await pool.ReserveExternalAsync(
            new(ExecutionProviderKind.Cpu, null, 40, ModelId: "next-model", Variant: "fp16", EngineFamily: "other-engine"),
            CancellationToken.None);
        int retainedCallbackCalls = 0;
        int evictedCallbackCalls = 0;
        Assert.True(await retained.TrySetIdleEvictionCallbackAsync(() =>
        {
            retainedCallbackCalls++;
            retained.Dispose();
            return true;
        }));
        Assert.True(await evicted.TrySetIdleEvictionCallbackAsync(() =>
        {
            evictedCallbackCalls++;
            evicted.Dispose();
            return true;
        }));

        int count = pool.EvictIdleExternalReservationsExcept(new(
            "next-engine", "next-model", "fp16", ExecutionProviderKind.Cpu));

        Assert.Equal(1, count);
        Assert.Equal(0, retainedCallbackCalls);
        Assert.Equal(1, evictedCallbackCalls);
        Assert.True(await retained.TrySetIdleEvictionCallbackAsync(() => false));
        Assert.False(await evicted.TrySetIdleEvictionCallbackAsync(() => false));
    }

    [Fact]
    public async Task EvictIdleExternalReservationsExcept_EvictsReservationWithUnknownEngineFamily()
    {
        using var pool = new InferenceSessionPool(maxSessions: 8, hostMemoryBudgetMb: 100);
        using ExternalMemoryReservation unclassified = await pool.ReserveExternalAsync(
            new(ExecutionProviderKind.Cpu, null, 40, ModelId: "next-model", Variant: "fp16"),
            CancellationToken.None);
        int callbackCalls = 0;
        Assert.True(await unclassified.TrySetIdleEvictionCallbackAsync(() =>
        {
            callbackCalls++;
            unclassified.Dispose();
            return true;
        }));

        int evicted = pool.EvictIdleExternalReservationsExcept(new(
            "next-engine", "next-model", "fp16", ExecutionProviderKind.Cpu));

        Assert.Equal(1, evicted);
        Assert.Equal(1, callbackCalls);
        Assert.False(await unclassified.TrySetIdleEvictionCallbackAsync(() => false));
    }

    [Fact]
    public async Task EvictIdleExternalReservations_ReleasesIdleResidentsOnly()
    {
        using var pool = new InferenceSessionPool(
            maxSessions: 8, hostMemoryBudgetMb: 100);

        using ExternalMemoryReservation busy = await pool.ReserveExternalAsync(new(ExecutionProviderKind.Cpu, null, 40), CancellationToken.None);
        using ExternalMemoryReservation idle = await pool.ReserveExternalAsync(new(ExecutionProviderKind.Cpu, null, 40), CancellationToken.None);
        Assert.True(await busy.TrySetIdleEvictionCallbackAsync(() => false));
        Assert.True(await idle.TrySetIdleEvictionCallbackAsync(() => true));

        Assert.Equal(1, pool.EvictIdleExternalReservations());

        // The busy reservation must survive the sweep; the idle one must be gone.
        Assert.True(await busy.TrySetIdleEvictionCallbackAsync(() => false));
        Assert.False(await idle.TrySetIdleEvictionCallbackAsync(() => true));

        // Only the busy 40 MB remains accounted, so a non-evicting 60 MB request fits the 100 MB budget.
        using ExternalMemoryReservation? fits = await pool.TryReserveExternalWithoutEvictionAsync(
            new(ExecutionProviderKind.Cpu, null, 60), CancellationToken.None);
        Assert.NotNull(fits);
    }

    [Fact]
    public async Task EvictIdleExternalReservations_CountsCallbackThatDisposesItsToken()
    {
        using var pool = new InferenceSessionPool(
            maxSessions: 8, hostMemoryBudgetMb: 100);

        ExternalMemoryReservation resident = await pool.ReserveExternalAsync(new(ExecutionProviderKind.Cpu, null, 80), CancellationToken.None);
        Assert.True(await resident.TrySetIdleEvictionCallbackAsync(() =>
        {
            resident.Dispose();
            return true;
        }));

        Assert.Equal(1, pool.EvictIdleExternalReservations());
    }

    [Fact]
    public async Task EvictIdleExternalReservations_CancelingCallbackReleasesClaimForLaterPasses()
    {
        using var pool = new InferenceSessionPool(
            maxSessions: 8, hostMemoryBudgetMb: 100);

        using ExternalMemoryReservation resident = await pool.ReserveExternalAsync(new(ExecutionProviderKind.Cpu, null, 80), CancellationToken.None);
        int offers = 0;
        Assert.True(await resident.TrySetIdleEvictionCallbackAsync(() =>
        {
            offers++;
            throw new OperationCanceledException();
        }));

        Assert.Equal(0, pool.EvictIdleExternalReservations());
        Assert.Equal(0, pool.EvictIdleExternalReservations());

        // The first refusal released the claim, so the second pass offered the resident again.
        Assert.Equal(2, offers);
    }
}
