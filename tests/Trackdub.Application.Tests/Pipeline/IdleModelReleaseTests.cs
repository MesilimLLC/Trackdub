using Trackdub.Application.Dubbing;
using Trackdub.Contracts;
using Trackdub.Contracts.ApplicationContracts;
using Xunit;

namespace Trackdub.Application.Tests.Pipeline;

public class IdleModelReleaseTests
{
    [Fact]
    public void BuildIdleModelRelease_NullWhenDisabledOrWithoutEvictor()
    {
        var evictor = new FakeEvictor();

        Assert.Null(DubbingPipelineEngine.BuildIdleModelRelease(enabled: false, evictor, logger: null));
        Assert.Null(DubbingPipelineEngine.BuildIdleModelRelease(enabled: true, evictor: null, logger: null));
    }

    [Fact]
    public async Task BuildIdleModelRelease_SweepsPooledThenExternalResidents()
    {
        var evictor = new FakeEvictor();
        Func<Task>? release = DubbingPipelineEngine.BuildIdleModelRelease(enabled: true, evictor, logger: null);

        Assert.NotNull(release);
        await release!();

        Assert.Equal(1, evictor.EvictAllCalls);
        Assert.Equal(1, evictor.ExternalCalls);
    }

    [Fact]
    public async Task BuildIdleModelRelease_FailureIsLoggedAndNeverThrows()
    {
        var logger = new FakeLogger();
        var evictor = new FakeEvictor { ExceptionToThrow = new InvalidOperationException("pool disposed") };
        Func<Task>? release = DubbingPipelineEngine.BuildIdleModelRelease(enabled: true, evictor, logger);
        Assert.NotNull(release);

        await release!();
        Assert.Single(logger.Warnings);
        Assert.IsType<InvalidOperationException>(logger.Warnings[0]);

        evictor.ExceptionToThrow = new OperationCanceledException();
        await release();
        Assert.Equal(2, logger.Warnings.Count);
    }

    private sealed class FakeEvictor : IInferenceSessionPoolEvictor
    {
        public int EvictAllCalls { get; private set; }

        public int ExternalCalls { get; private set; }

        public Exception? ExceptionToThrow { get; set; }

        public Task EvictAllIdleAsync(CancellationToken cancellationToken = default)
        {
            EvictAllCalls++;
            return ExceptionToThrow is null ? Task.CompletedTask : Task.FromException(ExceptionToThrow);
        }

        public Task<int> TrimToVramBudgetAsync(long targetVramMb, CancellationToken cancellationToken = default)
            => Task.FromResult(0);

        public Task<int> EvictIdleExternalResidentsAsync(CancellationToken cancellationToken = default)
        {
            ExternalCalls++;
            return ExceptionToThrow is null ? Task.FromResult(0) : Task.FromException<int>(ExceptionToThrow);
        }
    }

    private sealed class FakeLogger : IApplicationLogger
    {
        public List<Exception?> Warnings { get; } = [];

        public void LogDebug(string message)
        {
        }

        public void LogInformation(string message)
        {
        }

        public void LogWarning(string message, Exception? exception = null) => Warnings.Add(exception);

        public void LogError(string message, Exception? exception = null)
        {
        }
    }
}
