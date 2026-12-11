using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Tests;

public sealed class InferenceSessionPoolExternalEvictionTests
{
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
