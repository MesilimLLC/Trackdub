using Trackdub.Application.Dubbing;
using Trackdub.Application.Pipeline;
using Trackdub.Application.Transcripts;
using Trackdub.Contracts;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Contracts.Dubbing;
using Trackdub.Domain;
using Trackdub.Domain.StageRuns;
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
        StageModelResidency retainedModel = TestResidency();
        Func<StageModelResidency?, Task>? release = DubbingPipelineEngine.BuildIdleModelRelease(
            enabled: true, evictor, logger: null);

        Assert.NotNull(release);
        await release!(retainedModel);

        Assert.Equal(1, evictor.SelectivePoolCalls);
        Assert.Equal(1, evictor.SelectiveExternalCalls);
        Assert.Same(retainedModel, evictor.LastRetainedModel);
    }

    [Fact]
    public async Task BuildIdleModelRelease_FailureIsLoggedAndNeverThrows()
    {
        var logger = new FakeLogger();
        var evictor = new FakeEvictor { ExceptionToThrow = new InvalidOperationException("pool disposed") };
        Func<StageModelResidency?, Task>? release = DubbingPipelineEngine.BuildIdleModelRelease(enabled: true, evictor, logger);
        Assert.NotNull(release);

        await release!(TestResidency());
        Assert.Equal(2, logger.Warnings.Count);
        Assert.All(logger.Warnings, warning => Assert.IsType<InvalidOperationException>(warning));

        evictor.ExceptionToThrow = new OperationCanceledException();
        await release(TestResidency());
        Assert.Equal(4, logger.Warnings.Count);
    }

    [Fact]
    public async Task BuildIdleModelRelease_PoolSweepFailureStillEvictsExternalResidents()
    {
        var logger = new FakeLogger();
        var evictor = new FakeEvictor { PoolSweepException = new InvalidOperationException("dispose failed") };
        Func<StageModelResidency?, Task>? release = DubbingPipelineEngine.BuildIdleModelRelease(enabled: true, evictor, logger);
        Assert.NotNull(release);

        await release!(TestResidency());

        Assert.Equal(1, evictor.SelectivePoolCalls);
        Assert.Equal(1, evictor.SelectiveExternalCalls);
        Assert.Single(logger.Warnings);
    }

    [Fact]
    public async Task RunScheduledStagesAsync_NextStageWaitsForAwaitedRelease()
    {
        var events = new List<string>();
        var releaseGate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var schedule = new DubbingPipelineEngine.StageSchedule(
            [StageNames.Vad, StageNames.Asr],
            new RuntimeModelSelections(
                AsrModelOverride.Auto,
                IsDevBuild: false,
                HardwareOverrides: new Dictionary<string, ExecutionProviderKind>()),
            new DubbingSessionOptions { SourceMediaPath = "/tmp/in.wav", TargetLanguageCode = "es" },
            new HashSet<string>());
        var callbacks = new DubbingPipelineEngine.StageCallbacks(
            (_, _) => Task.FromResult<StageOutcome?>(null),
            (stage, _) =>
            {
                events.Add($"exec:{stage}");
                return Task.FromResult(new StageOutcome
                {
                    StageName = stage,
                    Status = StageStatus.Succeeded,
                    StartTime = DateTimeOffset.UtcNow,
                    EndTime = DateTimeOffset.UtcNow,
                    ArtifactPaths = [],
                });
            },
            _ => { },
            Progress: null,
            ReleaseIdleModelsAsync: async _ =>
            {
                events.Add("release:start");
                await releaseGate.Task;
                events.Add("release:end");
            });

        Task run = DubbingPipelineEngine.RunScheduledStagesAsync(
            schedule, new ResidencyWarmupCoordinator(), callbacks, TestContext.Current.CancellationToken);
        await Task.Delay(50, TestContext.Current.CancellationToken);

        // While the release is pending, the run must not reach the next stage.
        Assert.False(run.IsCompleted);
        Assert.Equal(new[] { $"exec:{StageNames.Vad}", "release:start" }, events);

        releaseGate.SetResult();
        await run.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Equal(
            new[] { $"exec:{StageNames.Vad}", "release:start", "release:end", $"exec:{StageNames.Asr}", "release:start", "release:end" },
            events);
    }

    [Fact]
    public async Task RunScheduledStagesAsync_SingleEntryWarmupReleasesBeforeNextWarmupStarts()
    {
        var events = new List<string>();
        var coordinator = new ScriptedWarmupCoordinator(
            () => events.Add("warmup:start"),
            new StageWarmupResult(Attempted: true, Succeeded: true),
            allowsConcurrent: false);

        await DubbingPipelineEngine.RunScheduledStagesAsync(
            Schedule([StageNames.Vad, StageNames.Asr]),
            coordinator,
            Callbacks(events, (_, _) => Task.FromResult<StageOutcome?>(null)),
            TestContext.Current.CancellationToken);

        Assert.Equal(
            new[] { $"exec:{StageNames.Vad}", "release", "warmup:start", $"exec:{StageNames.Asr}", "release" },
            events);
    }

    [Fact]
    public async Task RunScheduledStagesAsync_RetainsNextStageModelThenEvictsItWhenSkipped()
    {
        var retainedModels = new List<StageModelResidency?>();
        var coordinator = new ResidencyWarmupCoordinator();
        var callbacks = new DubbingPipelineEngine.StageCallbacks(
            (stage, _) => Task.FromResult<StageOutcome?>(
                stage == StageNames.Asr ? Succeeded(stage) : null),
            (stage, _) => Task.FromResult(Succeeded(stage)),
            _ => { },
            Progress: null,
            ReleaseIdleModelsAsync: model =>
            {
                retainedModels.Add(model);
                return Task.CompletedTask;
            });

        await DubbingPipelineEngine.RunScheduledStagesAsync(
            Schedule([StageNames.Vad, StageNames.Asr, StageNames.Tts]),
            coordinator,
            callbacks,
            TestContext.Current.CancellationToken);

        Assert.Collection(
            retainedModels,
            model => Assert.Equal(ResidencyFor(RuntimeStage.Asr), model),
            model => Assert.Equal(ResidencyFor(RuntimeStage.Tts), model),
            model => Assert.Null(model));
    }

    [Fact]
    public async Task RunScheduledStagesAsync_BlockingGateSkipReleasesAllIdleModelsInsteadOfRetainingBlockedStageModel()
    {
        var retainedModels = new List<StageModelResidency?>();
        var callbacks = new DubbingPipelineEngine.StageCallbacks(
            (stage, _) => Task.FromResult<StageOutcome?>(
                stage == StageNames.Asr ? Failed(stage) : null),
            (stage, _) => Task.FromResult(Succeeded(stage)),
            _ => { },
            Progress: null,
            ReleaseIdleModelsAsync: model =>
            {
                retainedModels.Add(model);
                return Task.CompletedTask;
            });

        await DubbingPipelineEngine.RunScheduledStagesAsync(
            Schedule([StageNames.Vad, StageNames.Asr, StageNames.Translation]),
            new ResidencyWarmupCoordinator(),
            callbacks,
            TestContext.Current.CancellationToken);

        // Boundary after Vad retains ASR; the failed ASR blocks Translation, so nothing is retained.
        Assert.Equal(ResidencyFor(RuntimeStage.Asr), retainedModels[0]);
        Assert.Null(retainedModels[1]);
    }

    [Fact]
    public async Task RunScheduledStagesAsync_PrerequisiteFailedGateSkipDoesNotRetainBlockedStageModel()
    {
        var retainedModels = new List<StageModelResidency?>();
        var callbacks = new DubbingPipelineEngine.StageCallbacks(
            (stage, _) => Task.FromResult<StageOutcome?>(
                stage == StageNames.Asr
                    ? new StageOutcome
                    {
                        StageName = stage,
                        Status = StageStatus.Skipped,
                        ReasonCode = StageSkipReasonCodes.PrerequisiteFailed,
                        StartTime = DateTimeOffset.UtcNow,
                        EndTime = DateTimeOffset.UtcNow,
                        ArtifactPaths = [],
                    }
                    : null),
            (stage, _) => Task.FromResult(Succeeded(stage)),
            _ => { },
            Progress: null,
            ReleaseIdleModelsAsync: model =>
            {
                retainedModels.Add(model);
                return Task.CompletedTask;
            });

        await DubbingPipelineEngine.RunScheduledStagesAsync(
            Schedule([StageNames.Vad, StageNames.Asr, StageNames.Tts]),
            new ResidencyWarmupCoordinator(),
            callbacks,
            TestContext.Current.CancellationToken);

        // The prerequisite-failed ASR skip means TTS cannot run either: its model is not retained.
        Assert.Equal(ResidencyFor(RuntimeStage.Asr), retainedModels[0]);
        Assert.Null(retainedModels[1]);
    }

    [Fact]
    public async Task RunScheduledStagesAsync_FailedWarmupSkipReleasesBeforeNextExecutingStage()
    {
        var events = new List<string>();
        var coordinator = new ScriptedWarmupCoordinator(
            () => events.Add("warmup:start"),
            new StageWarmupResult(Attempted: true, Succeeded: false, Detail: "boom"),
            allowsConcurrent: false);

        await DubbingPipelineEngine.RunScheduledStagesAsync(
            Schedule([StageNames.Vad, StageNames.Asr, StageNames.Export]),
            coordinator,
            Callbacks(events, (_, _) => Task.FromResult<StageOutcome?>(null)),
            TestContext.Current.CancellationToken);

        Assert.Equal(
            new[] { $"exec:{StageNames.Vad}", "release", "warmup:start", "release", $"exec:{StageNames.Export}", "release" },
            events);
    }

    [Fact]
    public async Task RunScheduledStagesAsync_UnattemptedConcurrentWarmupStillSweepsIdleModelsRetainingKnownModel()
    {
        var events = new List<string>();
        var retainedModels = new List<StageModelResidency?>();
        var coordinator = new ScriptedWarmupCoordinator(
            () => events.Add("warmup:start"),
            new StageWarmupResult(Attempted: false, Succeeded: false, Detail: "memory pressure"),
            allowsConcurrent: true);
        var callbacks = new DubbingPipelineEngine.StageCallbacks(
            (_, _) => Task.FromResult<StageOutcome?>(null),
            (stage, _) =>
            {
                events.Add($"exec:{stage}");
                return Task.FromResult(Succeeded(stage));
            },
            _ => { },
            Progress: null,
            ReleaseIdleModelsAsync: model =>
            {
                events.Add("release");
                retainedModels.Add(model);
                return Task.CompletedTask;
            });

        await DubbingPipelineEngine.RunScheduledStagesAsync(
            Schedule([StageNames.Vad, StageNames.Asr]),
            coordinator,
            callbacks,
            TestContext.Current.CancellationToken);

        Assert.Contains($"exec:{StageNames.Asr}", events);
        Assert.Equal(TestResidency(), retainedModels[0]);
        Assert.True(events.IndexOf("release") < events.IndexOf($"exec:{StageNames.Asr}"));
    }

    [Fact]
    public async Task RunScheduledStagesAsync_GateSkippedFinalStageReleasesAllIdleModels()
    {
        var events = new List<string>();

        await DubbingPipelineEngine.RunScheduledStagesAsync(
            Schedule([StageNames.Vad]),
            warmupCoordinator: null,
            Callbacks(events, (stage, _) => Task.FromResult<StageOutcome?>(Succeeded(stage))),
            TestContext.Current.CancellationToken);

        Assert.Equal(new[] { "release" }, events);
    }

    [Fact]
    public async Task RunScheduledStagesAsync_WithoutCoordinatorReleasesAllIdleModelsBeforeNextModelStage()
    {
        var events = new List<string>();

        await DubbingPipelineEngine.RunScheduledStagesAsync(
            Schedule([StageNames.Vad, StageNames.Asr]),
            warmupCoordinator: null,
            Callbacks(events, (_, _) => Task.FromResult<StageOutcome?>(null)),
            TestContext.Current.CancellationToken);

        int firstRelease = events.IndexOf("release");
        Assert.True(firstRelease >= 0, "Expected a full idle-model sweep when no coordinator can name the next model.");
        Assert.True(firstRelease < events.IndexOf($"exec:{StageNames.Asr}"));
    }

    [Fact]
    public void EjectIdleModelsBetweenStages_DefaultFollowsEnvironmentVariable()
    {
        const string variable = "TRACKDUB_EJECT_IDLE_MODELS_BETWEEN_STAGES";
        string? previous = Environment.GetEnvironmentVariable(variable);
        try
        {
            Environment.SetEnvironmentVariable(variable, "1");
            Assert.True(Options().EjectIdleModelsBetweenStages);

            Environment.SetEnvironmentVariable(variable, "0");
            Assert.False(Options().EjectIdleModelsBetweenStages);

            Environment.SetEnvironmentVariable(variable, null);
            Assert.False(Options().EjectIdleModelsBetweenStages);
        }
        finally
        {
            Environment.SetEnvironmentVariable(variable, previous);
        }
    }

    [Fact]
    public async Task ResolveIdleModelRelease_ReleasesThroughEvictorFromServices()
    {
        var evictor = new FakeEvictor();
        var services = new FakeServices(new Dictionary<Type, object> { [typeof(IInferenceSessionPoolEvictor)] = evictor });

        Func<StageModelResidency?, Task>? release = DubbingPipelineEngine.ResolveIdleModelRelease(
            Options() with { EjectIdleModelsBetweenStages = true }, services);
        Assert.NotNull(release);
        await release!(null);

        Assert.Equal(1, evictor.SelectivePoolCalls);
        Assert.Equal(1, evictor.SelectiveExternalCalls);
    }

    [Fact]
    public void ResolveIdleModelRelease_NullWhenNotOptedInOrNoEvictorRegistered()
    {
        var services = new FakeServices(new Dictionary<Type, object> { [typeof(IInferenceSessionPoolEvictor)] = new FakeEvictor() });

        Assert.Null(DubbingPipelineEngine.ResolveIdleModelRelease(
            Options() with { EjectIdleModelsBetweenStages = false }, services));
        Assert.Null(DubbingPipelineEngine.ResolveIdleModelRelease(
            Options() with { EjectIdleModelsBetweenStages = true }, new FakeServices(new Dictionary<Type, object>())));
        Assert.Null(DubbingPipelineEngine.ResolveIdleModelRelease(
            Options() with { EjectIdleModelsBetweenStages = true }, services: null));
    }

    private static DubbingPipelineEngine.StageSchedule Schedule(string[] stages) =>
        new(
            stages,
            new RuntimeModelSelections(
                AsrModelOverride.Auto,
                IsDevBuild: false,
                HardwareOverrides: new Dictionary<string, ExecutionProviderKind>()),
            Options(),
            new HashSet<string>());

    private static DubbingSessionOptions Options() => new()
    {
        SourceMediaPath = "/tmp/in.wav",
        TargetLanguageCode = "es",
    };

    private static StageModelResidency TestResidency() => ResidencyFor(RuntimeStage.Asr);

    private static StageModelResidency ResidencyFor(RuntimeStage stage) => new(
        stage.ToString(),
        $"{stage}-model",
        "fp16",
        ExecutionProviderKind.Cpu);

    private static DubbingPipelineEngine.StageCallbacks Callbacks(
        List<string> events,
        Func<string, CancellationToken, Task<StageOutcome?>> gateStageAsync) =>
        new(
            gateStageAsync,
            (stage, _) =>
            {
                events.Add($"exec:{stage}");
                return Task.FromResult(Succeeded(stage));
            },
            _ => { },
            Progress: null,
            ReleaseIdleModelsAsync: _ =>
            {
                events.Add("release");
                return Task.CompletedTask;
            });

    private static StageOutcome Succeeded(string stageName) => new()
    {
        StageName = stageName,
        Status = StageStatus.Succeeded,
        StartTime = DateTimeOffset.UtcNow,
        EndTime = DateTimeOffset.UtcNow,
        ArtifactPaths = [],
    };

    private static StageOutcome Failed(string stageName) => new()
    {
        StageName = stageName,
        Status = StageStatus.Failed,
        StartTime = DateTimeOffset.UtcNow,
        EndTime = DateTimeOffset.UtcNow,
        ArtifactPaths = [],
    };

    private sealed class ScriptedWarmupCoordinator(
        Action onStart,
        StageWarmupResult result,
        bool allowsConcurrent) : IStageWarmupCoordinator
    {
        bool IStageWarmupCoordinator.AllowsConcurrentWarmup => allowsConcurrent;

        public Task<StageWarmupResult> WarmAsync(
            StageWarmupRequest request,
            CancellationToken cancellationToken = default)
        {
            onStart();
            return Task.FromResult(result with { ModelResidency = TestResidency() });
        }

        public Task<StageModelResidency?> ResolveModelResidencyAsync(
            StageWarmupRequest request,
            CancellationToken cancellationToken = default) => Task.FromResult<StageModelResidency?>(TestResidency());
    }

    private sealed class ResidencyWarmupCoordinator : IStageWarmupCoordinator
    {
        public Task<StageModelResidency?> ResolveModelResidencyAsync(
            StageWarmupRequest request,
            CancellationToken cancellationToken = default) =>
            Task.FromResult<StageModelResidency?>(ResidencyFor(request.Stage));

        public Task<StageWarmupResult> WarmAsync(
            StageWarmupRequest request,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(new StageWarmupResult(true, true)
            {
                ModelResidency = ResidencyFor(request.Stage),
            });
    }

    private sealed class FakeServices(Dictionary<Type, object> services) : IServiceProvider
    {
        public object? GetService(Type serviceType) => services.GetValueOrDefault(serviceType);
    }

    [Fact]
    public async Task RunScheduledStagesAsync_CancelledStageDoesNotRelease()
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(TestContext.Current.CancellationToken);
        int releases = 0;
        var schedule = new DubbingPipelineEngine.StageSchedule(
            [StageNames.Vad],
            new RuntimeModelSelections(
                AsrModelOverride.Auto,
                IsDevBuild: false,
                HardwareOverrides: new Dictionary<string, ExecutionProviderKind>()),
            new DubbingSessionOptions { SourceMediaPath = "/tmp/in.wav", TargetLanguageCode = "es" },
            new HashSet<string>());
        var callbacks = new DubbingPipelineEngine.StageCallbacks(
            (_, _) => Task.FromResult<StageOutcome?>(null),
            (stage, _) =>
            {
                cts.Cancel();
                return Task.FromResult(new StageOutcome
                {
                    StageName = stage,
                    Status = StageStatus.Failed,
                    StartTime = DateTimeOffset.UtcNow,
                    EndTime = DateTimeOffset.UtcNow,
                    ArtifactPaths = [],
                });
            },
            _ => { },
            Progress: null,
            ReleaseIdleModelsAsync: _ =>
            {
                releases++;
                return Task.CompletedTask;
            });

        await DubbingPipelineEngine.RunScheduledStagesAsync(schedule, null, callbacks, cts.Token);

        Assert.Equal(0, releases);
    }

    private sealed class FakeEvictor : IInferenceSessionPoolEvictor
    {
        public int EvictAllCalls { get; private set; }

        public int ExternalCalls { get; private set; }

        public int SelectivePoolCalls { get; private set; }

        public int SelectiveExternalCalls { get; private set; }

        public StageModelResidency? LastRetainedModel { get; private set; }

        public Exception? ExceptionToThrow { get; set; }

        public Exception? PoolSweepException { get; set; }

        public Task EvictAllIdleAsync(CancellationToken cancellationToken = default)
        {
            EvictAllCalls++;
            Exception? failure = PoolSweepException ?? ExceptionToThrow;
            return failure is null ? Task.CompletedTask : Task.FromException(failure);
        }

        public Task EvictIdleExceptAsync(
            StageModelResidency? retainedModel,
            CancellationToken cancellationToken = default)
        {
            SelectivePoolCalls++;
            LastRetainedModel = retainedModel;
            Exception? failure = PoolSweepException ?? ExceptionToThrow;
            return failure is null ? Task.CompletedTask : Task.FromException(failure);
        }

        public Task<int> TrimToVramBudgetAsync(long targetVramMb, CancellationToken cancellationToken = default)
            => Task.FromResult(0);

        public Task<int> EvictIdleExternalResidentsAsync(CancellationToken cancellationToken = default)
        {
            ExternalCalls++;
            return ExceptionToThrow is null ? Task.FromResult(0) : Task.FromException<int>(ExceptionToThrow);
        }

        public Task<int> EvictIdleExternalResidentsExceptAsync(
            StageModelResidency? retainedModel,
            CancellationToken cancellationToken = default)
        {
            SelectiveExternalCalls++;
            LastRetainedModel = retainedModel;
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
