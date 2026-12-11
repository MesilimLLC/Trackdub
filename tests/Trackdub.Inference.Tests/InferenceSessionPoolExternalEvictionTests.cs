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
}
