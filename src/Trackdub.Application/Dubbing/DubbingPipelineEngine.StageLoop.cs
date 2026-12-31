using Microsoft.Extensions.DependencyInjection;
using Trackdub.Application.Pipeline;
using Trackdub.Application.Transcripts.Pipeline;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Contracts.Dubbing;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Domain.StageRuns;

namespace Trackdub.Application.Dubbing;

public sealed partial class DubbingPipelineEngine
{
    /// <summary>Session-scoped inputs every stage execution reads.</summary>
    private sealed record StageRunContext(
        IDubbingSession Session,
        DubbingSessionOptions Options,
        RuntimeModelSelections RuntimeSelections,
        Dictionary<string, string> ExecutionSnapshot,
        ResumeAssessment ResumeAssessment);

    private sealed record StageRunTelemetry(
        IProgress<PipelineProgressEvent>? Progress,
        Guid ProjectId,
        Guid RunId);

    /// <summary>The ordered stages for this run and where their outcomes are collected.</summary>
    private sealed record StageLoopPlan(
        string[] StagesToRun,
        IReadOnlySet<string> DeclinedOptionalStages,
        List<StageOutcome> StageOutcomes);

    /// <summary>The ordered stages to run, and the inputs for choosing which later stage to warm up next.</summary>
    internal sealed record StageSchedule(
        string[] StagesToRun,
        RuntimeModelSelections RuntimeSelections,
        DubbingSessionOptions Options,
        IReadOnlySet<string> DeclinedOptionalStages);

    /// <summary>A named stage together with the token governing its execution.</summary>
    private readonly record struct StageStep(string StageName, CancellationToken CancellationToken);

    /// <summary>The index of the next stage to warm up and the token governing that warmup.</summary>
    private readonly record struct WarmupStart(int NextIndex, CancellationToken CancellationToken);

    /// <summary>
    /// Per-stage hooks for <see cref="RunScheduledStagesAsync"/>: a gate that may return a skip
    /// outcome, the execution itself, where outcomes go, and where warmup skips are reported.
    /// </summary>
    internal sealed record StageCallbacks(
        Func<string, CancellationToken, Task<StageOutcome?>> GateStageAsync,
        Func<string, CancellationToken, Task<StageOutcome>> ExecuteStageAsync,
        Action<StageOutcome> RecordOutcome,
        IProgress<PipelineProgressEvent>? Progress,
        Func<StageModelResidency?, Task>? ReleaseIdleModelsAsync = null);

    /// <summary>
    /// Runs each requested stage in order, honoring cancellation, failed prerequisites,
    /// and artifact resume. Outcomes are appended to <see cref="StageLoopPlan.StageOutcomes"/>.
    /// </summary>
    private async Task RunStageLoopAsync(
        StageRunContext run,
        StageRunTelemetry telemetry,
        StageLoopPlan plan,
        CancellationToken cancellationToken)
    {
        var loop = new StageLoop(this, run, telemetry, plan);
        try
        {
            await RunScheduledStagesAsync(
                new StageSchedule(plan.StagesToRun, run.RuntimeSelections, run.Options, plan.DeclinedOptionalStages),
                run.Session.Services?.GetService<IStageWarmupCoordinator>(),
                new StageCallbacks(
                    (stageName, token) => loop.GateAsync(new StageStep(stageName, token)),
                    (stageName, token) => loop.ExecuteAsync(new StageStep(stageName, token)),
                    loop.Record,
                    telemetry.Progress,
                    CreateIdleModelRelease(run)),
                cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            await loop.DisposeAsync().ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Opt-in stage-end release: drops idle pooled ONNX sessions and external residents except
    /// the model selected for the next stage. Null when the run did not opt in or no evictor is
    /// registered. A failed release is logged and never fails the stage.
    /// </summary>
    private Func<StageModelResidency?, Task>? CreateIdleModelRelease(StageRunContext run) =>
        ResolveIdleModelRelease(run.Options, run.Session.Services);

    /// <summary>
    /// Resolves the opt-in release for a run's options and services; null when the run did not opt
    /// in or no evictor is registered.
    /// </summary>
    internal static Func<StageModelResidency?, Task>? ResolveIdleModelRelease(DubbingSessionOptions options, IServiceProvider? services) =>
        BuildIdleModelRelease(
            options.EjectIdleModelsBetweenStages,
            services?.GetService<IInferenceSessionPoolEvictor>(),
            services?.GetService<IApplicationLogger>());

    /// <summary>
    /// Builds the release action for an opted-in run, or null when disabled or when no evictor is
    /// registered. Every failure is logged and swallowed: the release runs with
    /// <see cref="CancellationToken.None"/>, so a cancellation it raises is an eviction failure.
    /// </summary>
    internal static Func<StageModelResidency?, Task>? BuildIdleModelRelease(
        bool enabled,
        IInferenceSessionPoolEvictor? evictor,
        IApplicationLogger? logger)
    {
        if (!enabled || evictor is null)
        {
            return null;
        }

        return async retainedModel =>
        {
            // Each eviction has its own guard so a failing pool sweep cannot skip the external residents.
            try
            {
                await evictor.EvictIdleExceptAsync(retainedModel, CancellationToken.None).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                logger?.LogWarning("Releasing idle pooled sessions at a stage boundary failed; memory remains held.", ex);
            }

            try
            {
                await evictor.EvictIdleExternalResidentsExceptAsync(retainedModel, CancellationToken.None)
                    .ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                logger?.LogWarning("Releasing idle external model residents at a stage boundary failed; memory remains held.", ex);
            }
        };
    }

    /// <summary>
    /// Releases idle models at a stage boundary while retaining the model selected for the
    /// upcoming model stage. Unknown identity is handled conservatively by skipping the sweep.
    /// </summary>
    private static async Task ReleaseAtBoundaryAsync(
        StageSchedule schedule,
        IStageWarmupCoordinator? warmupCoordinator,
        StageCallbacks callbacks,
        WarmupLookahead lookahead,
        int nextStageIndex,
        CancellationToken cancellationToken,
        bool nextStageBlocked)
    {
        if (cancellationToken.IsCancellationRequested ||
            callbacks.ReleaseIdleModelsAsync is not { } release)
        {
            return;
        }

        if (nextStageBlocked)
        {
            if (lookahead.HasPendingWarmup)
            {
                await lookahead.ObservePendingResultAsync(cancellationToken).ConfigureAwait(false);
            }

            if (!cancellationToken.IsCancellationRequested)
            {
                await release(null).ConfigureAwait(false);
            }

            return;
        }

        if (lookahead.HasPendingWarmup)
        {
            StageWarmupResult? warmup = await lookahead
                .ObservePendingResultAsync(cancellationToken).ConfigureAwait(false);
            // An attempted-and-failed warmup's stage is skipped, so its model must not be retained.
            // An unattempted warmup (declined under memory pressure) still lets its stage run.
            if (!cancellationToken.IsCancellationRequested
                && warmup is { ModelResidency: { } warmedModel }
                && warmup is not { Attempted: true, Succeeded: false })
            {
                await release(warmedModel).ConfigureAwait(false);
            }

            return;
        }

        string? nextModelStage = FindNextModelStage(schedule, nextStageIndex);
        if (nextModelStage is null)
        {
            if (!cancellationToken.IsCancellationRequested)
            {
                await release(null).ConfigureAwait(false);
            }

            return;
        }

        if (warmupCoordinator is null)
        {
            // No resolver can name the upcoming model, so keep the opt-in's full release.
            if (!cancellationToken.IsCancellationRequested)
            {
                await release(null).ConfigureAwait(false);
            }

            return;
        }

        if (!TryCreateWarmupRequest(schedule, nextModelStage, out StageWarmupRequest request))
        {
            return;
        }

        StageModelResidency? retained;
        try
        {
            retained = await warmupCoordinator
                .ResolveModelResidencyAsync(request, cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            return;
        }
        catch (Exception)
        {
            // A planning failure cannot justify evicting an unknown upcoming model.
            return;
        }

        if (!cancellationToken.IsCancellationRequested && retained is not null)
        {
            await release(retained).ConfigureAwait(false);
        }
    }

    private static string? FindNextModelStage(StageSchedule schedule, int startIndex)
    {
        for (int i = startIndex; i < schedule.StagesToRun.Length; i++)
        {
            string stageName = schedule.StagesToRun[i];
            if (!schedule.DeclinedOptionalStages.Contains(stageName)
                && MapStageNameToRuntimeStage(stageName) is not null)
            {
                return stageName;
            }
        }

        return null;
    }

    private static bool TryCreateWarmupRequest(
        StageSchedule schedule,
        string stageName,
        out StageWarmupRequest request)
    {
        if (MapStageNameToRuntimeStage(stageName) is not { } stage)
        {
            request = null!;
            return false;
        }

        request = new StageWarmupRequest(
            stage,
            schedule.RuntimeSelections,
            schedule.Options.SourceLanguageCode,
            schedule.Options.TargetLanguageCode,
            UnattendedVoiceSelection.RequestsVoiceCloning(schedule.Options));
        return true;
    }

    /// <summary>
    /// Releases at a stage boundary unless the run was cancelled: a cancelled stage still returns an
    /// outcome, and an uncancellable sweep would delay the cancellation.
    /// </summary>
    private static Task ReleaseAtBoundaryUnlessCancelledAsync(
        StageStep step,
        StageSchedule schedule,
        IStageWarmupCoordinator? warmupCoordinator,
        StageCallbacks callbacks,
        WarmupLookahead lookahead,
        int nextStageIndex,
        bool nextStageBlocked = false) =>
        step.CancellationToken.IsCancellationRequested
            ? Task.CompletedTask
            : ReleaseAtBoundaryAsync(
                schedule,
                warmupCoordinator,
                callbacks,
                lookahead,
                nextStageIndex,
                step.CancellationToken,
                nextStageBlocked);

    /// <summary>
    /// Stage sequence with next-stage warmup lookahead: the warmup for the next warmable
    /// stage is started (not awaited) immediately before the current stage executes, so
    /// its proving session create overlaps the current stage's work instead of sitting
    /// serially in the gap between stages. Each stage's gate runs before its pending
    /// warmup is joined, and a failed warmup verdict is applied only when the gate
    /// would let the stage execute: it skips that stage with
    /// <see cref="StageSkipReasonCodes.WarmupFailed"/> and the failure detail (the
    /// coordinator records no verdict for a failed smoke), while a passed or
    /// not-attempted warmup leaves execution untouched. Gate-skipped
    /// stages (cancelled, prerequisite-failed, declined, resume-valid) keep their
    /// gate outcome and start no new warmup, matching the previous post-stage
    /// scheduling for those paths.
    /// </summary>
    internal static async Task RunScheduledStagesAsync(
        StageSchedule schedule,
        IStageWarmupCoordinator? warmupCoordinator,
        StageCallbacks callbacks,
        CancellationToken cancellationToken)
    {
        var lookahead = new WarmupLookahead(warmupCoordinator, schedule);

        try
        {
            for (int i = 0; i < schedule.StagesToRun.Length; i++)
            {
                var step = new StageStep(schedule.StagesToRun[i], cancellationToken);

                // Gate first: a gate-skipped stage (cancelled, prerequisite-failed,
                // declined, resume-valid) keeps its gate outcome even when its
                // lookahead warmup failed — the warmup verdict applies only to a
                // stage that would actually execute.
                StageOutcome? gateOutcome = await callbacks.GateStageAsync(step.StageName, step.CancellationToken).ConfigureAwait(false);
                if (gateOutcome is not null)
                {
                    lookahead.DiscardIfTargeting(step);
                    callbacks.RecordOutcome(gateOutcome);

                    // The skipped model is no longer needed; preserve the following stage's
                    // model instead. Cancelled runs still release nothing.
                    await ReleaseAtBoundaryUnlessCancelledAsync(
                        step,
                        schedule,
                        warmupCoordinator,
                        callbacks,
                        lookahead,
                        i + 1,
                        nextStageBlocked: IsBlockingPrerequisiteOutcome(gateOutcome) || IsPrerequisiteFailedSkip(gateOutcome)).ConfigureAwait(false);

                    continue;
                }

                StageOutcome? warmupSkip = await lookahead
                    .TakeFailedVerdictAsync(step, callbacks.Progress)
                    .ConfigureAwait(false);
                if (warmupSkip is not null)
                {
                    callbacks.RecordOutcome(warmupSkip);
                    await ReleaseAtBoundaryUnlessCancelledAsync(
                        step,
                        schedule,
                        warmupCoordinator,
                        callbacks,
                        lookahead,
                        i + 1,
                        nextStageBlocked: IsBlockingPrerequisiteOutcome(warmupSkip)).ConfigureAwait(false);
                    continue;
                }

                lookahead.StartConcurrentIfAllowed(new WarmupStart(i + 1, cancellationToken));
                StageOutcome outcome = await callbacks.ExecuteStageAsync(step.StageName, step.CancellationToken).ConfigureAwait(false);
                callbacks.RecordOutcome(outcome);

                await ReleaseAtBoundaryUnlessCancelledAsync(
                    step,
                    schedule,
                    warmupCoordinator,
                    callbacks,
                    lookahead,
                    i + 1,
                    nextStageBlocked: IsBlockingPrerequisiteOutcome(outcome)).ConfigureAwait(false);

                lookahead.StartIfIdle(new WarmupStart(i + 1, cancellationToken));
            }
        }
        finally
        {
            await lookahead.ObserveRemainingAsync(cancellationToken).ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Gate, execution and outcome bookkeeping for one run's stage loop, including the
    /// optional TTS prefetch that overlaps translation.
    /// </summary>
    private sealed class StageLoop(
        DubbingPipelineEngine engine,
        StageRunContext run,
        StageRunTelemetry telemetry,
        StageLoopPlan plan) : IAsyncDisposable
    {
        private string? _failedPrerequisiteStage;
        private TtsStreamingPrefetch? _ttsPrefetch;

        public async Task<StageOutcome?> GateAsync(StageStep step)
        {
            if (step.CancellationToken.IsCancellationRequested)
                return Skip(step.StageName, "CANCELLED", "Cancelled");

            if (_failedPrerequisiteStage is not null)
            {
                return Skip(
                    step.StageName,
                    StageSkipReasonCodes.PrerequisiteFailed,
                    $"Skipped due to failed prerequisite: {_failedPrerequisiteStage}");
            }

            // Optional stages whose model the user declined during pre-flight provisioning
            // would fail mid-run without the model.
            if (plan.DeclinedOptionalStages.Contains(step.StageName))
            {
                return Skip(
                    step.StageName,
                    StageSkipReasonCodes.OptionalModelDeclined,
                    "Skipped — optional model setup declined");
            }

            bool hasValidArtifacts = await run.ResumeAssessment
                .IsResumableAsync(step.StageName, step.CancellationToken)
                .ConfigureAwait(false);
            return hasValidArtifacts
                ? Skip(step.StageName, StageSkipReasonCodes.ExistingArtifactsValid, "Skipped — valid artifacts from prior run")
                : null;
        }

        public async Task<StageOutcome> ExecuteAsync(StageStep step)
        {
            await StartTtsPrefetchIfOverlappingAsync(step).ConfigureAwait(false);

            StageOutcome outcome = await engine.ExecuteStageAsync(
                run,
                telemetry,
                step,
                _ttsPrefetch).ConfigureAwait(false);

            // Executing a stage may invalidate downstream artifacts or stale marks, so
            // subsequent gates must re-read the project state before trusting a verdict.
            run.ResumeAssessment.InvalidateAfterStateChange();

            if (IsTtsPrefetchSpent(step, outcome))
            {
                await DisposeAsync().ConfigureAwait(false);
            }

            return outcome;
        }

        public void Record(StageOutcome outcome)
        {
            plan.StageOutcomes.Add(outcome);
            if (IsBlockingPrerequisiteOutcome(outcome))
            {
                _failedPrerequisiteStage = outcome.StageName;
            }
        }

        public async ValueTask DisposeAsync()
        {
            if (_ttsPrefetch is null)
                return;

            await _ttsPrefetch.DisposeAsync().ConfigureAwait(false);
            _ttsPrefetch = null;
        }

        private StageOutcome Skip(string stageName, string reasonCode, string message)
        {
            ReportProgress(
                telemetry.Progress,
                new StageProgressEvent(stageName, PipelineProgressEventKind.Skipped, message));
            return BuildSkippedOutcome(stageName, reasonCode);
        }

        private async Task StartTtsPrefetchIfOverlappingAsync(StageStep step)
        {
            if (_ttsPrefetch is not null ||
                !ShouldOverlapTtsWithTranslation(
                    run.Options,
                    plan.StagesToRun,
                    Array.IndexOf(plan.StagesToRun, step.StageName),
                    plan.DeclinedOptionalStages))
            {
                return;
            }

            _ttsPrefetch = await TryCreateTtsPrefetchAsync(
                run.Session,
                run.Options,
                run.RuntimeSelections,
                step.CancellationToken).ConfigureAwait(false);
        }

        /// <summary>
        /// Unclaimed clips are useless once TTS has run or translation produced no revision.
        /// </summary>
        private static bool IsTtsPrefetchSpent(StageStep step, StageOutcome outcome) =>
            string.Equals(step.StageName, StageNames.Tts, StringComparison.OrdinalIgnoreCase) ||
            (string.Equals(step.StageName, StageNames.Translation, StringComparison.OrdinalIgnoreCase) &&
             outcome.Status == StageStatus.Failed);
    }

    /// <summary>
    /// Tracks the single in-flight lookahead warmup and decides when to start, join or
    /// discard it.
    /// </summary>
    private sealed class WarmupLookahead(IStageWarmupCoordinator? coordinator, StageSchedule schedule)
    {
        private PendingStageWarmup? _pending;

        public bool HasPendingWarmup => _pending is not null;

        /// <summary>
        /// Cancels and discards a pending warmup for the skipped stage without waiting for it,
        /// while observing its completion so a failure never becomes an unobserved exception.
        /// </summary>
        /// <returns>Whether a pending warmup was consumed.</returns>
        public bool DiscardIfTargeting(StageStep step)
        {
            if (TakePendingFor(step) is not { } pending)
            {
                return false;
            }

            _ = ObserveDiscardedWarmupAsync(pending.Task, pending.Cancellation);
            return true;
        }

        private static async Task ObserveDiscardedWarmupAsync(
            Task<StageWarmupResult> task,
            CancellationTokenSource? cancellation)
        {
            using var ownedCancellation = cancellation;
            try
            {
                ownedCancellation?.Cancel();
            }
            catch (Exception)
            {
                // A faulty warmup callback must not break the skip that discarded it.
            }

            try
            {
                await task.ConfigureAwait(false);
            }
            catch (Exception)
            {
                // Discarded warmup is optimization-only; its failure or cancellation is irrelevant.
            }
        }

        public async Task<StageOutcome?> TakeFailedVerdictAsync(
            StageStep step,
            IProgress<PipelineProgressEvent>? progress)
        {
            if (TakePendingFor(step) is not { } pending)
                return null;

            StageWarmupResult? warmupResult;
            try
            {
                warmupResult =
                    await AwaitWarmupResultAsync(pending.Task, step.CancellationToken).ConfigureAwait(false);
            }
            finally
            {
                pending.Cancellation?.Dispose();
            }

            StageOutcome? warmupSkip = BuildWarmupSkipOutcomeIfFailed(step.StageName, warmupResult);
            if (warmupSkip is not null)
            {
                ReportProgress(
                    progress,
                    new StageProgressEvent(
                        step.StageName,
                        PipelineProgressEventKind.Skipped,
                        warmupResult?.Detail is { } detail
                            ? $"Skipped — stage warmup failed: {detail}"
                            : "Skipped — stage warmup failed"));
            }

            return warmupSkip;
        }

        /// <summary>
        /// Capacity permitting, starts the next stage's proving warmup now so it overlaps this
        /// stage's execution; it is joined at the top of its target iteration.
        /// </summary>
        public void StartConcurrentIfAllowed(WarmupStart next)
        {
            if (ShouldStartConcurrentWarmup(coordinator, _pending))
            {
                _pending = Start(coordinator!, next);
            }
        }

        /// <summary>
        /// At single-entry capacity (or without concurrent warmup), starts the next warmup only
        /// once the current stage has completed and released its model lease.
        /// </summary>
        public void StartIfIdle(WarmupStart next)
        {
            if (coordinator is not null && _pending is null)
            {
                _pending = Start(coordinator, next);
            }
        }

        /// <summary>
        /// Stops joining warmup promptly on cancellation; the coordinator receives the same
        /// token and will stop at its next cancellable checkpoint.
        /// </summary>
        public async Task ObserveRemainingAsync(CancellationToken cancellationToken)
        {
            if (_pending is not { } pending)
            {
                return;
            }

            _pending = null;
            try
            {
                await ObserveWarmupAsync(pending.Task, cancellationToken).ConfigureAwait(false);
            }
            finally
            {
                pending.Cancellation?.Dispose();
            }
        }

        public Task<StageWarmupResult?> ObservePendingResultAsync(CancellationToken cancellationToken) =>
            _pending is null
                ? Task.FromResult<StageWarmupResult?>(null)
                : AwaitWarmupResultAsync(_pending.Task, cancellationToken);

        private PendingStageWarmup? TakePendingFor(StageStep step)
        {
            if (_pending is null ||
                !string.Equals(_pending.StageName, step.StageName, StringComparison.OrdinalIgnoreCase))
            {
                return null;
            }

            PendingStageWarmup pending = _pending;
            _pending = null;
            return pending;
        }

        private PendingStageWarmup? Start(
            IStageWarmupCoordinator warmupCoordinator,
            WarmupStart next)
        {
            var cancellation = CancellationTokenSource.CreateLinkedTokenSource(next.CancellationToken);
            PendingStageWarmup? pending = StartNextStageWarmup(
                warmupCoordinator,
                schedule.StagesToRun,
                next.NextIndex,
                schedule.RuntimeSelections,
                schedule.Options,
                schedule.DeclinedOptionalStages,
                cancellation.Token);
            if (pending is null)
            {
                cancellation.Dispose();
                return null;
            }

            return pending with { Cancellation = cancellation };
        }
    }

    /// <summary>
    /// A gate skip caused by an earlier failed prerequisite: every later stage is also
    /// skipped, so the boundary must not retain a model for it.
    /// </summary>
    private static bool IsPrerequisiteFailedSkip(StageOutcome outcome) =>
        outcome.Status == StageStatus.Skipped
        && string.Equals(outcome.ReasonCode, StageSkipReasonCodes.PrerequisiteFailed, StringComparison.Ordinal);

    /// <summary>
    /// A prerequisite outcome blocks downstream stages (and any deliverable) when it
    /// failed outright or was skipped for a non-benign reason — e.g. a stage skipped
    /// because its proving warmup failed (<see cref="StageSkipReasonCodes.WarmupFailed"/>)
    /// produced nothing just like a failed stage. Benign skips (valid existing
    /// artifacts, declined optional model, …) never block.
    /// </summary>
    internal static bool IsBlockingPrerequisiteOutcome(StageOutcome outcome) =>
        DubbingPipelineStages.PrerequisiteStages.Contains(outcome.StageName)
        && (outcome.Status == StageStatus.Failed
            || (outcome.Status == StageStatus.Skipped
                && !IsBenignSkipReasonCode(outcome.ReasonCode)));

    /// <summary>
    /// TTS overlaps translation when segment streaming is on and TTS runs later in this run:
    /// the stage at <paramref name="index"/> must be translation.
    /// </summary>
    internal static bool ShouldOverlapTtsWithTranslation(
        DubbingSessionOptions options,
        string[] stagesToRun,
        int index,
        IReadOnlySet<string> declinedOptionalStages) =>
        options.EnableTranslationSegmentStreaming &&
        string.Equals(stagesToRun[index], StageNames.Translation, StringComparison.OrdinalIgnoreCase) &&
        !declinedOptionalStages.Contains(StageNames.Tts) &&
        stagesToRun.Skip(index + 1).Contains(StageNames.Tts, StringComparer.OrdinalIgnoreCase);

    private static async Task<TtsStreamingPrefetch?> TryCreateTtsPrefetchAsync(
        IDubbingSession session,
        DubbingSessionOptions options,
        RuntimeModelSelections runtimeSelections,
        CancellationToken cancellationToken)
    {
        try
        {
            TranscriptProjectState state = await session.Workspace.Project.OpenAsync(cancellationToken).ConfigureAwait(false);
            if (state.TranscriptSegments.Count == 0)
            {
                return null;
            }

            // Same voices as the TTS stage will pick, or every prefetched clip would miss.
            IReadOnlyDictionary<Guid, string?>? speakerGenders = await TryEstimateSpeakerGendersAsync(
                session, options, runtimeSelections, state, progress: null, cancellationToken).ConfigureAwait(false);
            return await session.Workspace.CreateTtsStreamingPrefetchAsync(
                BuildPipelineTtsRequest(state, options, runtimeSelections, speakerGenders),
                options.TargetLanguageCode,
                cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            // Overlap is an optimization: without it the TTS stage synthesizes every segment itself.
            TryResolveService<IApplicationLogger>(session)?.LogWarning(
                "TTS will not overlap translation: the streaming prefetch could not be prepared.", ex);
            return null;
        }
    }

    /// <summary>
    /// Concurrent warmup is safe only when the coordinator reports the GenAI pool
    /// capacity can hold the next model alongside the active one, and no warmup is
    /// already in flight.
    /// </summary>
    internal static bool ShouldStartConcurrentWarmup(
        IStageWarmupCoordinator? coordinator,
        PendingStageWarmup? pendingWarmup) =>
        coordinator is { AllowsConcurrentWarmup: true } && pendingWarmup is null;

    /// <summary>An in-flight warmup for a named pipeline stage; optimization-only.</summary>
    internal sealed record PendingStageWarmup(
        string StageName,
        Task<StageWarmupResult> Task,
        CancellationTokenSource? Cancellation = null);

    /// <summary>
    /// Starts warmup for the first stage after <paramref name="startIndex"/> that maps to a
    /// runtime stage and was not declined in pre-flight. Returns without awaiting so the
    /// model loads while the current stage executes.
    /// </summary>
    internal static PendingStageWarmup? StartNextStageWarmup(
        IStageWarmupCoordinator coordinator,
        string[] stagesToRun,
        int startIndex,
        RuntimeModelSelections runtimeSelections,
        DubbingSessionOptions options,
        IReadOnlySet<string> declinedOptionalStages,
        CancellationToken cancellationToken)
    {
        for (int i = startIndex; i < stagesToRun.Length; i++)
        {
            if (declinedOptionalStages.Contains(stagesToRun[i])
                || MapStageNameToRuntimeStage(stagesToRun[i]) is not { } runtimeStage)
            {
                continue;
            }

            Task<StageWarmupResult> task;
            try
            {
                task = coordinator.WarmAsync(
                    new StageWarmupRequest(
                        runtimeStage,
                        runtimeSelections,
                        options.SourceLanguageCode,
                        options.TargetLanguageCode,
                        UnattendedVoiceSelection.RequestsVoiceCloning(options)),
                    cancellationToken);
            }
            catch (Exception ex)
            {
                task = Task.FromResult(new StageWarmupResult(
                    Attempted: true,
                    Succeeded: false,
                    Detail: ex.Message));
            }

            return new PendingStageWarmup(stagesToRun[i], task);
        }

        return null;
    }

    /// <summary>
    /// Builds the skip outcome for a stage whose proving warmup failed, or null when the
    /// warmup passed, was never attempted (no runnable plan — including cloud selections
    /// the local planner cannot resolve; the stage must execute and surface its own
    /// outcome), or produced no result (e.g. a swallowed coordinator exception — those
    /// stay optimization-only and the stage attempts its own execution). The
    /// failure detail is preserved on the outcome; the coordinator has recorded no
    /// verdict for it, so nothing is reported ready on the strength of a failed smoke.
    /// </summary>
    internal static StageOutcome? BuildWarmupSkipOutcomeIfFailed(
        string stageName,
        StageWarmupResult? warmupResult)
    {
        if (warmupResult is not { Attempted: true, Succeeded: false })
        {
            return null;
        }

        StageOutcome outcome = BuildSkippedOutcome(stageName, StageSkipReasonCodes.WarmupFailed);
        return string.IsNullOrWhiteSpace(warmupResult.Detail)
            ? outcome
            : outcome with { DegradationRecords = [warmupResult.Detail] };
    }

    /// <summary>
    /// Joins a warmup task and returns its result: ordinary failures are returned (or
    /// null for a faulted task) rather than thrown, and cancellation is swallowed only
    /// when the run itself is cancelled.
    /// </summary>
    internal static async Task<StageWarmupResult?> AwaitWarmupResultAsync(
        Task<StageWarmupResult> warmupTask,
        CancellationToken cancellationToken)
    {
        try
        {
            return await warmupTask.WaitAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            // Run cancelled — the warmup was optimization-only.
            return null;
        }
        catch (OperationCanceledException)
        {
            // A cancelled warmup on a live run token is real cancellation, not a failure.
            throw;
        }
        catch (Exception)
        {
            // A faulted coordinator task carries no result to consume; the target stage
            // attempts its own execution and surfaces any real failure itself.
            return null;
        }
    }

    /// <summary>
    /// Joins a warmup task without letting its outcome affect the run: ordinary failures are
    /// optimization-only, and cancellation is swallowed only when the run itself is cancelled.
    /// </summary>
    internal static async Task ObserveWarmupAsync(
        Task<StageWarmupResult> warmupTask,
        CancellationToken cancellationToken)
    {
        _ = await AwaitWarmupResultAsync(warmupTask, cancellationToken).ConfigureAwait(false);
    }
}
