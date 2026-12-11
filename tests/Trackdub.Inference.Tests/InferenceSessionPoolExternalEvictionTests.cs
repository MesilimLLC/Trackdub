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
        ExternalMemoryReservation idle = await pool.ReserveExternalAsync(new(ExecutionProviderKind.Cpu, null, 40), CancellationToken.None);
        Assert.True(await busy.TrySetIdleEvictionCallbackAsync(() => false));
        Assert.True(await idle.TrySetIdleEvictionCallbackAsync(() => true));

        Assert.Equal(1, pool.EvictIdleExternalReservations());

        using ExternalMemoryReservation fits = await pool.ReserveExternalAsync(new(ExecutionProviderKind.Cpu, null, 60), CancellationToken.None)
            .WaitAsync(TimeSpan.FromSeconds(5));
        Assert.NotNull(fits);
        idle.Dispose();
    }
}
