using Trackdub.Application.Logging;
using Trackdub.Domain;
using Trackdub.Domain.StageRuns;
using Trackdub.Contracts;
using Trackdub.Application.Pipeline;
using Trackdub.Contracts.Projects;
using Trackdub.Application.Projects;
using Trackdub.Application.Transcripts.Pipeline;
using Trackdub.Application.Transcripts.Stages;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.Media;
using Trackdub.Domain.Projects;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.Transcript;
namespace Trackdub.Application.Transcripts;

public sealed class TranscriptGenerationService(
    ITranscriptRepository transcriptRepository,
    IArtifactStore artifactStore,
    AsrStageHandler asrStageHandler,
    TranscriptArtifactWriter artifactWriter,
    VadGenerationStage vadGenerationStage,
    ITranscriptGenerationStage speechEnhancementGenerationStage,
    SpeakerDiarizationStage speakerDiarizationStage,
    AsrGenerationStage asrGenerationStage,
    TextRefinementGenerationStage textRefinementGenerationStage,
    SpeakerAssignmentAndPersistenceStage speakerAssignmentAndPersistenceStage,
    IPipelinePreFlightChecker preFlightChecker,
    IProjectStageRunStore stageRunStore,
    IMediaAssetRepository mediaAssetRepository,
    ISpeakerRepository speakerRepository,
    PipelineDegradationWriter? degradationWriter = null,
    Trackdub.Contracts.Pipeline.IPipelineRunLifecycle? pipelineRunLifecycle = null,
    IApplicationLogger? logger = null,
    IModelAliasResolver? modelAliasResolver = null,
    IStudioSettingsService? studioSettingsService = null)
{
    private const double ShortAudioFallbackMaximumSeconds = TranscriptPipelineConstants.ShortAudioFallbackMaximumSeconds;

    private readonly IApplicationLogger? logger = logger;
    private readonly IModelAliasResolver? modelAliasResolver = modelAliasResolver;
    private readonly IStudioSettingsService? studioSettingsService = studioSettingsService;
    private readonly PipelineDegradationWriter? degradationWriter = degradationWriter;
    private readonly ITranscriptRepository transcriptRepository = transcriptRepository ?? throw new ArgumentNullException(nameof(transcriptRepository));
    private readonly IArtifactStore artifactStore = artifactStore ?? throw new ArgumentNullException(nameof(artifactStore));
    private readonly AsrStageHandler asrStageHandler = asrStageHandler ?? throw new ArgumentNullException(nameof(asrStageHandler));
    private readonly TranscriptArtifactWriter artifactWriter = artifactWriter ?? throw new ArgumentNullException(nameof(artifactWriter));
    private readonly VadGenerationStage vadGenerationStage = vadGenerationStage ?? throw new ArgumentNullException(nameof(vadGenerationStage));
    private readonly ITranscriptGenerationStage speechEnhancementGenerationStage = speechEnhancementGenerationStage ?? throw new ArgumentNullException(nameof(speechEnhancementGenerationStage));
    private readonly SpeakerDiarizationStage speakerDiarizationStage = speakerDiarizationStage ?? throw new ArgumentNullException(nameof(speakerDiarizationStage));
    private readonly AsrGenerationStage asrGenerationStage = asrGenerationStage ?? throw new ArgumentNullException(nameof(asrGenerationStage));
    private readonly TextRefinementGenerationStage textRefinementGenerationStage = textRefinementGenerationStage ?? throw new ArgumentNullException(nameof(textRefinementGenerationStage));
    private readonly SpeakerAssignmentAndPersistenceStage speakerAssignmentAndPersistenceStage = speakerAssignmentAndPersistenceStage ?? throw new ArgumentNullException(nameof(speakerAssignmentAndPersistenceStage));
    private readonly IPipelinePreFlightChecker preFlightChecker = preFlightChecker ?? throw new ArgumentNullException(nameof(preFlightChecker));
    private readonly IProjectStageRunStore stageRunStore = stageRunStore ?? throw new ArgumentNullException(nameof(stageRunStore));
    private readonly IMediaAssetRepository mediaAssetRepository = mediaAssetRepository ?? throw new ArgumentNullException(nameof(mediaAssetRepository));
    private readonly ISpeakerRepository speakerRepository = speakerRepository ?? throw new ArgumentNullException(nameof(speakerRepository));

    // The pipeline is built once and cached: the stage instances are injected at construction time
    // and hold no per-run mutable state that would require a fresh builder on each call.
    // Optional polish stays on the spine and no-ops when disabled (same pattern as diarization).
    private readonly Trackdub.Application.Transcripts.Pipeline.ITranscriptGenerationPipeline _pipeline =
        new Trackdub.Application.Transcripts.Pipeline.TranscriptPipelineBuilder(
                degradationWriter,
                artifactStore,
                artifactWriter,
                transcriptRepository,
                stageRunStore)
            .AddStage(speechEnhancementGenerationStage ?? throw new ArgumentNullException(nameof(speechEnhancementGenerationStage)))
            .AddStage(vadGenerationStage ?? throw new ArgumentNullException(nameof(vadGenerationStage)))
            .AddStage(speakerDiarizationStage ?? throw new ArgumentNullException(nameof(speakerDiarizationStage)))
            .AddStage(asrGenerationStage ?? throw new ArgumentNullException(nameof(asrGenerationStage)))
            .AddStage(textRefinementGenerationStage ?? throw new ArgumentNullException(nameof(textRefinementGenerationStage)))
            .AddStage(speakerAssignmentAndPersistenceStage ?? throw new ArgumentNullException(nameof(speakerAssignmentAndPersistenceStage)))
            .Build();

    public async Task GenerateTranscriptAsync(
        TrackdubProject project,
        MediaAsset mediaAsset,
        ProjectArtifact normalizedAudioArtifact,
        TranscriptAudioRoutingPlan audioRoutingPlan,
        bool enableSpeakerDiarization,
        InferenceModelPreferences? modelPreferences,
        CancellationToken cancellationToken,
        string? sourceLanguage = null,
        IProgress<PipelineProgressEvent>? progress = null,
        bool forceRerun = false)
    {
        IReadOnlyList<StageRunRecord> existingRuns = await ReconcileStaleStageRunsAsync(
            project.Id,
            cancellationToken)
            .ConfigureAwait(false);

        InferenceModelPreferences preferences = modelPreferences ?? InferenceModelPreferences.Empty;
        (ExecutionProviderKind? speechEnhancementProvider, bool requireSpeechEnhancementProvider) =
            await ResolveSpeechAudioEnhancementProviderAsync(modelPreferences, cancellationToken)
                .ConfigureAwait(false);
        IReadOnlyDictionary<string, string> executionSnapshot =
            BuildExecutionSnapshot(
                modelPreferences,
                sourceLanguage,
                speechEnhancementProvider,
                requireSpeechEnhancementProvider);
        string projectRootPath = ResolveProjectRootPath();
        TranscriptProjectState? resumeState = await LoadResumeStateAsync(
            project,
            mediaAsset,
            existingRuns,
            cancellationToken).ConfigureAwait(false);

        PipelineProgressReporter.Phase(progress, StageNames.Asr, "Checking models", "Checking transcript model readiness.");

        await CheckTranscriptModelsAsync(new TranscriptPreflightRequest
        {
            ResumeState = resumeState,
            ProjectRootPath = projectRootPath,
            ExecutionSnapshot = executionSnapshot,
            AudioRoutingPlan = audioRoutingPlan,
            NormalizedAudioArtifact = normalizedAudioArtifact,
            EnableSpeakerDiarization = enableSpeakerDiarization,
            EnableAsrTextRefinement = preferences.EnableAsrTextRefinement,
            ForceRerun = forceRerun,
            SourceLanguage = sourceLanguage,
            ModelPreferences = preferences,
            CancellationToken = cancellationToken
        }).ConfigureAwait(false);

        var context = new Trackdub.Application.Transcripts.Pipeline.TranscriptGenerationContext(
            project,
            mediaAsset,
            normalizedAudioArtifact,
            audioRoutingPlan,
            enableSpeakerDiarization,
            sourceLanguage,
            modelPreferences)
        {
            ExecutionSnapshot = executionSnapshot,
            ProjectState = resumeState,
            WriteExpectation = resumeState is null
                ? await TranscriptCommitGate.ReadExpectationAsync(transcriptRepository, project.Id, cancellationToken).ConfigureAwait(false)
                : TranscriptCommitGate.Expectation(resumeState),
            ProjectRootPath = projectRootPath,
            ForceRerun = forceRerun
        };

        pipelineRunLifecycle?.BeginRun();
        try
        {
            await _pipeline.ExecuteAsync(context, cancellationToken, progress).ConfigureAwait(false);
        }
        finally
        {
            pipelineRunLifecycle?.EndRun();
        }
    }

    /// <summary>
    /// Runs a single transcript pipeline stage (VAD, diarization, or ASR) against an existing project
    /// with normalized audio and routing already prepared.
    /// </summary>
    public async Task GenerateTranscriptStageAsync(
        TrackdubProject project,
        MediaAsset mediaAsset,
        ProjectArtifact normalizedAudioArtifact,
        TranscriptAudioRoutingPlan audioRoutingPlan,
        string stageName,
        bool enableSpeakerDiarization,
        InferenceModelPreferences? modelPreferences,
        CancellationToken cancellationToken,
        string? sourceLanguage = null,
        IProgress<PipelineProgressEvent>? progress = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(stageName);

        InferenceModelPreferences preferences = modelPreferences ?? InferenceModelPreferences.Empty;
        if (string.Equals(stageName, StageNames.TextRefinementAsr, StringComparison.OrdinalIgnoreCase) &&
            !preferences.EnableAsrTextRefinement)
        {
            return;
        }

        await ReconcileStaleStageRunsAsync(project.Id, cancellationToken)
            .ConfigureAwait(false);

        IReadOnlyList<ITranscriptGenerationStage> stages = ResolveTranscriptStages(stageName);

        PipelineProgressReporter.Phase(progress, stageName, "Checking models", "Checking transcript model readiness.");
        await EnsureStageModelsReadyAsync(stageName, sourceLanguage, preferences, cancellationToken)
            .ConfigureAwait(false);

        var context = new TranscriptGenerationContext(
            project,
            mediaAsset,
            normalizedAudioArtifact,
            audioRoutingPlan,
            enableSpeakerDiarization,
            sourceLanguage,
            modelPreferences)
        {
            WriteExpectation = stages.Contains(speakerAssignmentAndPersistenceStage)
                ? await TranscriptCommitGate.ReadExpectationAsync(transcriptRepository, project.Id, cancellationToken).ConfigureAwait(false)
                : null
        };

        TranscriptGenerationPipeline singleStagePipeline = CreateSingleStagePipeline(stages);

        pipelineRunLifecycle?.BeginRun();
        try
        {
            context = await PrepareStageContextAsync(context, stageName, cancellationToken, progress)
                .ConfigureAwait(false);
            await singleStagePipeline.ExecuteAsync(context, cancellationToken, progress).ConfigureAwait(false);
        }
        finally
        {
            pipelineRunLifecycle?.EndRun();
        }
    }

    private async Task<TranscriptGenerationContext> PrepareStageContextAsync(
        TranscriptGenerationContext context,
        string stageName,
        CancellationToken cancellationToken,
        IProgress<PipelineProgressEvent>? progress)
    {
        if (string.Equals(stageName, StageNames.Vad, StringComparison.OrdinalIgnoreCase))
        {
            return context;
        }

        SpeechRegionsArtifactSnapshot? snapshot = await artifactWriter
            .TryReadSpeechRegionsSnapshotAsync(
                context.Project.Id,
                context.AudioRoutingPlan.VadAudioArtifact,
                cancellationToken)
            .ConfigureAwait(false);
        IReadOnlyList<StageRunRecord> projectRuns = await stageRunStore
            .ListByProjectAsync(context.Project.Id, cancellationToken)
            .ConfigureAwait(false);
        StageRunRecord? latestVadRun = StageArtifactResumeEvaluator.GetLatestSuccessfulRun(
            projectRuns,
            StageNames.Vad);
        if (snapshot is null)
        {
            await EnsureStageModelsReadyAsync(StageNames.Vad, context.SourceLanguage, context.ModelPreferences, cancellationToken)
                .ConfigureAwait(false);
            context = await vadGenerationStage.ExecuteAsync(context, cancellationToken, progress)
                .ConfigureAwait(false);
        }
        else if (latestVadRun is not null && snapshot.StageRunId != latestVadRun.Id)
        {
            SpeechRegionsArtifactSnapshot? latestRunSnapshot = await artifactWriter
                .TryReadSpeechRegionsSnapshotForStageRunAsync(
                    context.Project.Id,
                    latestVadRun.Id,
                    context.AudioRoutingPlan.VadAudioArtifact,
                    cancellationToken)
                .ConfigureAwait(false);
            if (latestRunSnapshot is not null)
            {
                context = context with
                {
                    SpeechRegions = latestRunSnapshot.Regions,
                    VadStageRunId = latestRunSnapshot.StageRunId
                };
            }
            else
            {
                await EnsureStageModelsReadyAsync(StageNames.Vad, context.SourceLanguage, context.ModelPreferences, cancellationToken)
                    .ConfigureAwait(false);
                context = await vadGenerationStage.ExecuteAsync(context, cancellationToken, progress)
                    .ConfigureAwait(false);
            }
        }
        else
        {
            context = context with
            {
                SpeechRegions = snapshot.Regions,
                VadStageRunId = snapshot.StageRunId
            };
        }

        return await HydrateContextForSingleStageAsync(context, stageName, cancellationToken)
            .ConfigureAwait(false);
    }

    private IReadOnlyList<ITranscriptGenerationStage> ResolveTranscriptStages(string stageName) =>
        stageName switch
        {
            StageNames.Vad => [vadGenerationStage],
            StageNames.Diarization => [speakerDiarizationStage],
            // ASR must be followed by persistence so the TranscriptRevision is saved to the database.
            // Polish stays on the spine and no-ops when disabled (same pattern as diarization).
            StageNames.Asr => [asrGenerationStage, textRefinementGenerationStage, speakerAssignmentAndPersistenceStage],
            StageNames.TextRefinementAsr =>
            [
                textRefinementGenerationStage,
                speakerAssignmentAndPersistenceStage
            ],
            _ => throw new ArgumentException(
                $"Unsupported isolated transcript stage '{stageName}'. Supported stages: {StageNames.Vad}, {StageNames.Diarization}, {StageNames.Asr}, {StageNames.TextRefinementAsr}.",
                nameof(stageName)),
        };

    private async Task<TranscriptGenerationContext> HydrateContextForSingleStageAsync(
        TranscriptGenerationContext context,
        string stageName,
        CancellationToken cancellationToken)
    {
        if (string.Equals(stageName, StageNames.Vad, StringComparison.OrdinalIgnoreCase))
        {
            return context;
        }

        if (string.Equals(stageName, StageNames.TextRefinementAsr, StringComparison.OrdinalIgnoreCase))
        {
            return await HydrateContextForTextRefinementAsrAsync(context, cancellationToken).ConfigureAwait(false);
        }

        IReadOnlyList<SpeechRegion> speechRegions = await ResolveHydratedSpeechRegionsAsync(
            context,
            cancellationToken)
            .ConfigureAwait(false);

        bool usedShortAudioFallback = false;
        if (string.Equals(stageName, StageNames.Asr, StringComparison.OrdinalIgnoreCase))
        {
            bool hadSpeechRegions = speechRegions.Count > 0;
            speechRegions = await ApplyShortAudioFallbackAsync(context, speechRegions, cancellationToken)
                .ConfigureAwait(false);
            usedShortAudioFallback = !hadSpeechRegions && speechRegions.Count > 0;
        }

        SpeechRegion[] regions = speechRegions.OrderBy(static region => region.Index).ToArray();
        context = context with { SpeechRegions = regions };

        if (string.Equals(stageName, StageNames.Diarization, StringComparison.OrdinalIgnoreCase))
        {
            return context;
        }

        if (usedShortAudioFallback)
        {
            return context with
            {
                VadStageRunId = null,
                DiarizationResult = null,
                RegionPlan = new TranscriptRegionPlan(regions, new Dictionary<int, Guid>())
            };
        }

        var (_, diarizationResult, regionPlan) = await BuildRegionPlanAsync(
            context,
            context.SpeechRegions!,
            cancellationToken)
            .ConfigureAwait(false);

        // Keep the selected VAD snapshot in SpeechRegions for lineage; diarization-derived
        // speaker regions stay in RegionPlan so region-based ASR engines keep speakers apart.
        return context with
        {
            DiarizationResult = diarizationResult,
            RegionPlan = regionPlan
        };
    }

    private async Task<IReadOnlyList<StageRunRecord>> ReconcileStaleStageRunsAsync(
        Guid projectId,
        CancellationToken cancellationToken)
    {
        IReadOnlyList<StageRunRecord> existingRuns = await stageRunStore
            .ListByProjectAsync(projectId, cancellationToken)
            .ConfigureAwait(false);
        await StageRunHygiene.ReconcileStaleRunningAsync(
            stageRunStore,
            existingRuns,
            logger,
            cancellationToken)
            .ConfigureAwait(false);
        return existingRuns;
    }

    private async Task EnsureStageModelsReadyAsync(
        string stageName,
        string? sourceLanguage,
        InferenceModelPreferences? modelPreferences,
        CancellationToken cancellationToken)
    {
        bool isAsrStage = string.Equals(stageName, StageNames.Asr, StringComparison.OrdinalIgnoreCase);
        bool isDiarizationStage = string.Equals(stageName, StageNames.Diarization, StringComparison.OrdinalIgnoreCase);
        InferenceModelPreferences preferences = modelPreferences ?? InferenceModelPreferences.Empty;
        RuntimeStage? runtimeStage = MapTranscriptStageToRuntimeStage(stageName);

        try
        {
            await preFlightChecker.EnsureModelsAvailableAsync(
                stageName,
                cancellationToken,
                isAsrStage ? sourceLanguage : null,
                preferences.GetPreferredModelAlias(stageName),
                runtimeStage is { } stage ? preferences.GetPreferredModelVariantAlias(stage) : null,
                preferences.RequiresPreferredModelAlias(stageName)).ConfigureAwait(false);
        }
        catch (RequiredModelNotAvailableException ex)
        {
            // Only diarization has handler-level model provisioning (EnsureModelAvailableAsync).
            // VAD/ASR routed engines reject non-runnable DownloadRequired plans, so keep preflight failures visible.
            if (!ex.CanAutoDownload || !isDiarizationStage)
            {
                throw;
            }

            logger?.LogInformation(
                "Deferring {StageName} model download to stage execution: {ModelId}",
                stageName,
                ex.ModelId);
        }
    }

    private static RuntimeStage? MapTranscriptStageToRuntimeStage(string stageName) =>
        stageName switch
        {
            _ when string.Equals(stageName, StageNames.Vad, StringComparison.OrdinalIgnoreCase) => RuntimeStage.Vad,
            _ when string.Equals(stageName, StageNames.Asr, StringComparison.OrdinalIgnoreCase) => RuntimeStage.Asr,
            _ when string.Equals(stageName, StageNames.Diarization, StringComparison.OrdinalIgnoreCase) => RuntimeStage.Diarization,
            _ when string.Equals(stageName, StageNames.TextRefinementAsr, StringComparison.OrdinalIgnoreCase) => RuntimeStage.TextRefinement,
            _ => null
        };

    private TranscriptGenerationPipeline CreateSingleStagePipeline(
        IReadOnlyList<ITranscriptGenerationStage> stages)
    {
        return new TranscriptGenerationPipeline(
            stages,
            artifactStore,
            artifactWriter,
            transcriptRepository,
            degradationWriter,
            stageRunStore);
    }

    private async Task<TranscriptGenerationContext> HydrateContextForTextRefinementAsrAsync(
        TranscriptGenerationContext context,
        CancellationToken cancellationToken)
    {
        RawAsrTranscriptArtifact rawAsr = await RequireRawAsrTranscriptAsync(
            context,
            cancellationToken)
            .ConfigureAwait(false);

        IReadOnlyList<SpeechRegion> speechRegions = await ResolveHydratedSpeechRegionsAsync(
            context,
            cancellationToken)
            .ConfigureAwait(false);

        var (regions, diarizationResult, regionPlan) = await BuildRegionPlanAsync(
            context,
            speechRegions,
            cancellationToken)
            .ConfigureAwait(false);

        StageRunRecord asrStageRun = await LoadOrCreateAsrStageRunAsync(
            rawAsr.StageRunId,
            context.Project.Id,
            cancellationToken)
            .ConfigureAwait(false);

        return context with
        {
            SpeechRegions = regions,
            DiarizationResult = diarizationResult,
            RegionPlan = regionPlan,
            AsrResult = new AsrStageResult(asrStageRun, rawAsr.Segments)
        };
    }

    private async Task<RawAsrTranscriptArtifact> RequireRawAsrTranscriptAsync(
        TranscriptGenerationContext context,
        CancellationToken cancellationToken)
    {
        RawAsrTranscriptArtifactLineage lineage = RawAsrTranscriptArtifactLineage.Create(
            context.AudioRoutingPlan.AsrAudioArtifact,
            context.AudioRoutingPlan.VadAudioArtifact,
            context.SpeechRegions.Count > 0 ? context.VadStageRunId : null);
        RawAsrTranscriptArtifact? rawAsr = await artifactWriter
            .TryReadRawAsrTranscriptAsync(
                new RawAsrTranscriptArtifactReadRequest
                {
                    ProjectId = context.Project.Id,
                    Lineage = lineage
                },
                cancellationToken)
            .ConfigureAwait(false);

        if (rawAsr is null or { Segments.Count: 0 })
        {
            throw new InvalidOperationException(
                "Raw ASR transcript artifact is required before running ASR text refinement. Run the ASR stage first.");
        }

        return rawAsr;
    }

    private async Task<IReadOnlyList<SpeechRegion>> ResolveHydratedSpeechRegionsAsync(
        TranscriptGenerationContext context,
        CancellationToken cancellationToken)
    {
        // PrepareStageContextAsync already selected the VAD snapshot for this run. Keep those
        // regions instead of independently reloading an artifact that could refer to an older run.
        if (context.SpeechRegions.Count > 0 || context.VadStageRunId is not null)
        {
            return context.SpeechRegions;
        }

        return await RequireSpeechRegionsArtifactAsync(
            context.AudioRoutingPlan.VadAudioArtifact,
            cancellationToken)
            .ConfigureAwait(false);
    }

    private async Task<IReadOnlyList<SpeechRegion>> RequireSpeechRegionsArtifactAsync(
        ProjectArtifact expectedInputAudioArtifact,
        CancellationToken cancellationToken)
    {
        SpeechRegionsArtifactSnapshot? snapshot = await artifactWriter
            .TryReadSpeechRegionsSnapshotAsync(
                expectedInputAudioArtifact.ProjectId,
                expectedInputAudioArtifact,
                cancellationToken)
            .ConfigureAwait(false);
        IReadOnlyList<SpeechRegion>? speechRegions = snapshot?.Regions;

        if (speechRegions is null)
        {
            throw new InvalidOperationException(
                "Speech regions artifact is required before running ASR text refinement. Run the VAD stage first.");
        }

        return speechRegions;
    }

    private async Task<IReadOnlyList<SpeechRegion>> ApplyShortAudioFallbackAsync(
        TranscriptGenerationContext context,
        IReadOnlyList<SpeechRegion> speechRegions,
        CancellationToken cancellationToken)
    {
        if (speechRegions.Count > 0)
        {
            return speechRegions;
        }

        double durationSeconds = context.AudioRoutingPlan.AsrAudioArtifact.DurationSeconds
                                 ?? context.NormalizedAudioArtifact.DurationSeconds
                                 ?? context.MediaAsset.DurationSeconds;
        if (!double.IsFinite(durationSeconds)
            || durationSeconds <= 0d
            || durationSeconds >= ShortAudioFallbackMaximumSeconds)
        {
            return speechRegions;
        }

        var fallbackRegion = new SpeechRegion(0, 0d, durationSeconds);
        logger?.LogInformation(
            "VAD detected no regions in {DurationSeconds:F1}s audio; ASR will use the full audio fallback.",
            durationSeconds);

        if (degradationWriter is not null)
        {
            try
            {
                await degradationWriter.WriteAsync(
                    new PipelineDegradationRecord(
                        StageNames.Asr,
                        "VAD_NO_REGIONS_SHORT_AUDIO_FALLBACK",
                        "VAD detected no speech regions in short audio; ASR will process the full audio.",
                        Detail: $"Duration: {durationSeconds:F3}s",
                        SelectedFallback: "full-audio-asr",
                        RecommendedAction: "Review the transcript before export.",
                        DateTimeOffset.UtcNow,
                        StageRunId: null),
                    context.Project.Id,
                    context.MediaAsset.Id,
                    cancellationToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                throw;
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                // Best-effort degradation logging: any persistence failure must not block the ASR fallback.
                logger?.LogWarning(
                    "Failed to persist the short-audio VAD fallback record. {ExceptionType}: {Message}",
                    ex.GetType().Name,
                    ex.Message);
            }
        }

        return [fallbackRegion];
    }

    private async Task<(SpeechRegion[] Regions, DiarizationResult? Diarization, TranscriptRegionPlan RegionPlan)>
        BuildRegionPlanAsync(
            TranscriptGenerationContext context,
            IReadOnlyList<SpeechRegion> speechRegions,
            CancellationToken cancellationToken)
    {
        SpeechRegion[] regions = speechRegions.OrderBy(static region => region.Index).ToArray();

        DiarizationResult? diarizationResult = context.VadStageRunId is Guid vadStageRunId
            ? await artifactWriter
                .TryReadDiarizationResultAsync(
                    context.Project.Id,
                    vadStageRunId,
                    regions,
                    context.AudioRoutingPlan.VadAudioArtifact,
                    cancellationToken)
                .ConfigureAwait(false)
            : null;

        double durationSeconds = context.AudioRoutingPlan.DiarizationAudioArtifact.DurationSeconds
                                 ?? context.NormalizedAudioArtifact.DurationSeconds
                                 ?? context.MediaAsset.DurationSeconds;

        TranscriptRegionPlan regionPlan = TranscriptWorkflowUtilities.BuildTranscriptRegionPlan(
            regions,
            diarizationResult,
            durationSeconds);

        return (regions, diarizationResult, regionPlan);
    }

    private async Task<StageRunRecord> LoadOrCreateAsrStageRunAsync(
        Guid stageRunId,
        Guid projectId,
        CancellationToken cancellationToken)
    {
        IReadOnlyList<StageRunRecord> projectRuns = await stageRunStore
            .ListByProjectAsync(projectId, cancellationToken)
            .ConfigureAwait(false);

        StageRunRecord? existingRun = projectRuns.FirstOrDefault(run => run.Id == stageRunId);
        if (existingRun is not null)
        {
            return existingRun;
        }

        // Fallback: create synthetic record if stage run not found in store.
        // This can occur when hydrating context for text refinement after ASR completed
        // but before the stage run was persisted, or in test scenarios.
        DateTimeOffset now = DateTimeOffset.UtcNow;
        return new StageRunRecord(
            stageRunId,
            projectId,
            StageNames.Asr,
            StageRunStatus.Completed,
            now,
            now,
            FailureReason: null);
    }

    public async Task RetranscribeSegmentsAsync(
        TranscriptProjectState currentState,
        RetranscribeTranscriptSegmentsRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        TranscriptRevision currentRevision = TranscriptWorkflowUtilities.GetRequiredTranscriptRevision(currentState);
        TranscriptWorkflowUtilities.EnsureRevisionMatches(
            currentRevision,
            request.TranscriptRevisionId,
            "Re-transcription was based on an out-of-date transcript revision.");

        Guid[] requestedSegmentIds = request.SegmentIds.Distinct().ToArray();
        TranscriptSegment[] existingSegments = currentState.TranscriptSegments
            .OrderBy(segment => segment.SegmentIndex)
            .ToArray();

        (TranscriptSegment[] selectedSegments, HashSet<Guid> requestedIds) = ValidateAndSelectSegments(
            requestedSegmentIds,
            existingSegments);

        ProjectArtifact asrAudioArtifact = TranscriptWorkflowUtilities.ResolveAsrAudioArtifact(
                currentState.ProjectState.Artifacts,
                currentState.StageRuns)
            ?? throw new InvalidOperationException("The project does not contain audio for transcription.");
        string asrAudioPath = artifactStore.GetPath(asrAudioArtifact.RelativePath);
        SpeechRegion[] regions = selectedSegments
            .Select(segment => new SpeechRegion(segment.SegmentIndex, segment.StartSeconds, segment.EndSeconds))
            .ToArray();

        Guid projectId = currentState.ProjectState.Project.Id;
        AsrStageRequest asrRequest = BuildAsrStageRequest(
            projectId,
            asrAudioPath,
            regions,
            request,
            currentState.TranscriptLanguage);
        AsrStageResult asrResult = await asrStageHandler.HandleAsync(asrRequest, cancellationToken).ConfigureAwait(false);

        Dictionary<int, RecognizedTranscriptSegment> recognizedByIndex = asrResult.Segments
            .GroupBy(segment => segment.Index)
            .ToDictionary(group => group.Key, group => group.Last());
        Queue<RecognizedTranscriptSegment> recognizedByOrder = new(asrResult.Segments.OrderBy(segment => segment.Index));
        using var commit = new TranscriptCommitGate(projectId);
        await commit.EnterAsync(cancellationToken).ConfigureAwait(false);
        await TranscriptCommitGate.EnsureCurrentAsync(transcriptRepository, currentState, cancellationToken).ConfigureAwait(false);
        int revisionNumber = await transcriptRepository.GetNextRevisionNumberAsync(projectId, cancellationToken).ConfigureAwait(false);
        TranscriptRevision revision = TranscriptRevision.Create(projectId, asrResult.StageRun.Id, revisionNumber, DateTimeOffset.UtcNow);

        TranscriptSegment[] revisedSegmentArray = CreateRevisedSegments(
            existingSegments,
            requestedIds,
            recognizedByIndex,
            recognizedByOrder,
            revision.Id);

        MediaAsset mediaAsset = TranscriptWorkflowUtilities.GetRequiredMediaAsset(currentState);
        await transcriptRepository.SaveRevisionIfCurrentAsync(revision, revisedSegmentArray,
            TranscriptCommitGate.Expectation(currentState), cancellationToken).ConfigureAwait(false);
        await artifactWriter.WriteTranscriptArtifactAsync(
            projectId,
            mediaAsset,
            revision,
            revisedSegmentArray,
            asrResult.StageRun.Id,
            "segment-retranscribe",
            cancellationToken).ConfigureAwait(false);
        logger?.LogInformation(
            PipelineRuntimeProvenanceFormatter.FormatStageSegmentLogLine(
                StageNames.Asr,
                selectedSegments[0].SegmentIndex,
                asrResult.StageRun.RuntimeInfo));
        if (selectedSegments.Length > 1)
        {
            logger?.LogInformation(
                $"ASR re-transcribed {selectedSegments.Length} segments in one run (segment indices: {string.Join(", ", selectedSegments.Select(s => s.SegmentIndex))}).");
        }

        HashSet<int> updatedIndices = selectedSegments.Select(s => s.SegmentIndex).ToHashSet();
        await SegmentStageRunProvenanceStore.UpdateUiSettingsAsync(
            artifactStore,
            currentState.ProjectState.Project,
            currentState.TranscriptLanguage,
            latest => SegmentStageRunProvenanceStore.RecordAsrRuns(
                latest,
                existingSegments.Select(s => s.SegmentIndex),
                updatedIndices,
                asrResult.StageRun.Id,
                currentRevision.StageRunId,
                revision.Id,
                sourceTranscriptRevisionId: currentRevision.Id),
            cancellationToken).ConfigureAwait(false);
    }

    private async Task<(ExecutionProviderKind? PreferredProvider, bool RequirePreferredProvider)>
        ResolveSpeechAudioEnhancementProviderAsync(
        InferenceModelPreferences? modelPreferences,
        CancellationToken cancellationToken)
    {
        StudioSettings? settings = null;
        if (studioSettingsService is not null &&
            modelPreferences?.GetPreferredExecutionProvider(RuntimeStage.SpeechEnhancement) is null)
        {
            try
            {
                settings = await studioSettingsService.LoadAsync(cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is not OperationCanceledException and not TaskCanceledException)
            {
                // Settings-derived provider selection is optional.
            }
        }

        return RuntimeModelRequestFactory.ResolveSpeechAudioEnhancementProviderPreference(
            modelPreferences,
            settings);
    }

    private IReadOnlyDictionary<string, string> BuildExecutionSnapshot(
        InferenceModelPreferences? modelPreferences,
        string? sourceLanguage,
        ExecutionProviderKind? speechEnhancementProvider,
        bool requireSpeechEnhancementProvider)
    {
        var snapshot = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        if (!string.IsNullOrWhiteSpace(sourceLanguage))
        {
            snapshot["SourceLanguage"] = sourceLanguage;
        }

        if (speechEnhancementProvider is { } provider)
        {
            string providerLabel = RuntimeModelRequestFactory.FormatExecutionProviderLabel(provider);
            snapshot[$"Provider:{StageNames.SpeechEnhancement}"] = providerLabel;
            if (requireSpeechEnhancementProvider)
            {
                snapshot[$"SelectedProvider:{StageNames.SpeechEnhancement}"] = providerLabel;
            }
        }

        if (modelPreferences is null)
        {
            return snapshot;
        }

        // Capture model aliases for each stage
        if (!string.IsNullOrWhiteSpace(modelPreferences.VadModelAlias))
        {
            snapshot[$"Model:{StageNames.Vad}"] = modelPreferences.VadModelAlias;
            AddModelId(snapshot, StageNames.Vad, modelPreferences.VadModelAlias);
        }

        if (!string.IsNullOrWhiteSpace(modelPreferences.AsrModelAlias))
        {
            snapshot[$"Model:{StageNames.Asr}"] = modelPreferences.AsrModelAlias;
            AddModelId(snapshot, StageNames.Asr, modelPreferences.AsrModelAlias);
        }

        if (!string.IsNullOrWhiteSpace(modelPreferences.DiarizationModelAlias))
        {
            snapshot[$"Model:{StageNames.Diarization}"] = modelPreferences.DiarizationModelAlias;
            AddModelId(snapshot, StageNames.Diarization, modelPreferences.DiarizationModelAlias);
        }

        if (!string.IsNullOrWhiteSpace(modelPreferences.TextRefinementModelAlias))
        {
            snapshot[$"Model:{StageNames.TextRefinementAsr}"] = modelPreferences.TextRefinementModelAlias;
            AddModelId(snapshot, StageNames.TextRefinementAsr, modelPreferences.TextRefinementModelAlias);
        }

        AddPreferredModelVariant(snapshot, modelPreferences, StageNames.Vad, RuntimeStage.Vad);
        AddPreferredModelVariant(snapshot, modelPreferences, StageNames.Asr, RuntimeStage.Asr);
        AddPreferredModelVariant(snapshot, modelPreferences, StageNames.Diarization, RuntimeStage.Diarization);
        AddPreferredModelVariant(snapshot, modelPreferences, StageNames.TextRefinementAsr, RuntimeStage.TextRefinement);

        return snapshot;
    }

    private void AddModelId(Dictionary<string, string> snapshot, string stageName, string modelAlias)
    {
        if (modelAliasResolver is not null &&
            modelAliasResolver.TryResolveModelId(modelAlias, out string? modelId) &&
            !string.IsNullOrWhiteSpace(modelId))
        {
            snapshot[$"ModelId:{stageName}"] = modelId;
        }
    }

    private static void AddPreferredModelVariant(
        Dictionary<string, string> snapshot,
        InferenceModelPreferences modelPreferences,
        string stageName,
        RuntimeStage runtimeStage)
    {
        string? variantAlias = modelPreferences.GetPreferredModelVariantAlias(runtimeStage);
        if (!string.IsNullOrWhiteSpace(variantAlias))
        {
            snapshot[$"ModelVariant:{stageName}"] = variantAlias;
        }
    }

    private string ResolveProjectRootPath()
    {
        string manifestPath = artifactStore.GetPath(ProjectArtifactPaths.ManifestRelativePath);
        string? directory = Path.GetDirectoryName(manifestPath);
        return string.IsNullOrWhiteSpace(directory) ? manifestPath : directory;
    }

    private async Task<TranscriptProjectState?> LoadResumeStateAsync(
        TrackdubProject project,
        MediaAsset mediaAsset,
        IReadOnlyList<StageRunRecord> stageRuns,
        CancellationToken cancellationToken)
    {
        try
        {
            // Parallelize independent repository calls for better performance
            Task<TranscriptRevision?> revisionTask = transcriptRepository
                .GetCurrentRevisionAsync(project.Id, cancellationToken);
            Task<IReadOnlyList<ProjectArtifact>> artifactsTask = mediaAssetRepository
                .GetArtifactsAsync(project.Id, cancellationToken);
            Task<IReadOnlyList<SpeakerTurn>> turnsTask = speakerRepository
                .ListTurnsAsync(project.Id, cancellationToken);
            Task<IReadOnlyList<ProjectSpeaker>> speakersTask = speakerRepository
                .ListSpeakersAsync(project.Id, cancellationToken);

            await Task.WhenAll(revisionTask, artifactsTask, turnsTask, speakersTask)
                .ConfigureAwait(false);

            TranscriptRevision? currentRevision = await revisionTask.ConfigureAwait(false);

            // Load segments only if revision exists
            IReadOnlyList<TranscriptSegment> segments = currentRevision is null
                ? []
                : await transcriptRepository.GetSegmentsAsync(currentRevision.Id, cancellationToken)
                    .ConfigureAwait(false);

            return BuildTranscriptProjectState(
                project,
                mediaAsset,
                currentRevision,
                segments,
                await artifactsTask.ConfigureAwait(false),
                await speakersTask.ConfigureAwait(false),
                await turnsTask.ConfigureAwait(false),
                stageRuns);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            logger?.LogWarning(ex, "Transcript resume state unavailable for project {ProjectId}", project.Id);
            return null;
        }
    }

    private static TranscriptProjectState BuildTranscriptProjectState(
        TrackdubProject project,
        MediaAsset mediaAsset,
        TranscriptRevision? currentRevision,
        IReadOnlyList<TranscriptSegment> segments,
        IReadOnlyList<ProjectArtifact> artifacts,
        IReadOnlyList<ProjectSpeaker> speakers,
        IReadOnlyList<SpeakerTurn> speakerTurns,
        IReadOnlyList<StageRunRecord> stageRuns)
    {
        var projectState = new OpenProjectResult(
            project,
            mediaAsset,
            SourceReference: null,
            SourceMediaStatus.Available,
            SourceStatusMessage: null,
            artifacts,
            TranscriptLanguage: null);

        return new TranscriptProjectState(
            projectState,
            currentRevision,
            segments,
            speakers,
            speakerTurns,
            CurrentTranslationRevision: null,
            TranslatedSegments: [],
            IsTranslationStale: false,
            TranscriptLanguage: null,
            stageRuns,
            SupportedTargetLanguages: [],
            SelectedTranslationTargetLanguage: null,
            StaleTranslatedSegmentIndices: new HashSet<int>(),
            WaveformSummary: null,
            AvailableVoices: [],
            VoiceAssignments: [],
            TtsTakes: [],
            TtsSegmentStates: [],
            VoiceAssignmentWarnings: []);
    }

    private static readonly string[] ResumableStageNames =
    [
        StageNames.SpeechEnhancement,
        StageNames.Vad,
        StageNames.Diarization,
        StageNames.Asr,
        StageNames.TextRefinementAsr,
        StageNames.SpeakerAssignment
    ];

    private async Task CheckTranscriptModelsAsync(TranscriptPreflightRequest request)
    {
        // Run preflight checks — each may trigger RuntimePlanner hardware enumeration.
        var stagesToCheck = new List<string>(4) { StageNames.Vad };
        if (request.EnableSpeakerDiarization)
        {
            stagesToCheck.Add(StageNames.Diarization);
        }

        stagesToCheck.Add(StageNames.Asr);
        if (request.EnableAsrTextRefinement)
        {
            stagesToCheck.Add(StageNames.TextRefinementAsr);
        }

        HashSet<string> skipPreflightStages = await BuildResumableStageSetAsync(request).ConfigureAwait(false);
        foreach (string stageName in stagesToCheck)
        {
            if (!skipPreflightStages.Contains(stageName))
            {
                await EnsureStageModelsReadyAsync(stageName, request.SourceLanguage, request.ModelPreferences, request.CancellationToken)
                    .ConfigureAwait(false);
            }
        }
    }

    private async Task<HashSet<string>> BuildResumableStageSetAsync(TranscriptPreflightRequest request)
    {
        var resumableStages = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (request.ForceRerun || request.ResumeState is null)
        {
            return resumableStages;
        }

        CurrentVadResumeState currentVad = new(null, null);

        foreach (string stageName in ResumableStageNames)
        {
            if (string.Equals(stageName, StageNames.Vad, StringComparison.OrdinalIgnoreCase))
            {
                currentVad = await GetCurrentVadResumeStateAsync(request, resumableStages)
                    .ConfigureAwait(false);
            }

            if (CanResumeStageForPreflight(stageName, request, resumableStages, currentVad))
            {
                resumableStages.Add(stageName);
            }
        }

        return resumableStages;
    }

    private bool CanResumeStageForPreflight(
        string stageName,
        TranscriptPreflightRequest request,
        HashSet<string> resumableStages,
        CurrentVadResumeState currentVad)
    {
        TranscriptAudioRoutingPlan currentRoutingPlan = GetCurrentRoutingPlan(request, resumableStages);
        bool vadCanBeResumed = !TranscriptResumeLineageEvaluator.IsVadDependentStage(stageName) ||
            resumableStages.Contains(StageNames.Vad);
        return IsStageEligibleForResume(
                   stageName,
                   request.EnableSpeakerDiarization,
                   request.EnableAsrTextRefinement,
                   resumableStages) &&
               vadCanBeResumed &&
               CanSkipStagePreflight(stageName, request, currentVad, currentRoutingPlan) &&
               StageArtifactResumeEvaluator.CanResumeStage(
                   request.ResumeState!,
                   artifactStore,
                   stageName,
                   request.ExecutionSnapshot,
                   request.ProjectRootPath);
    }

    private async Task<CurrentVadResumeState> GetCurrentVadResumeStateAsync(
        TranscriptPreflightRequest request,
        HashSet<string> resumableStages)
    {
        if (!resumableStages.Contains(StageNames.SpeechEnhancement))
        {
            // An enhancement run can change the detector input, so the current VAD
            // snapshot cannot safely suppress model preflight until that route is known.
            return new CurrentVadResumeState(null, null);
        }

        TranscriptAudioRoutingPlan currentRoutingPlan = GetCurrentRoutingPlan(request, resumableStages);
        StageRunRecord? latestVadRun = StageArtifactResumeEvaluator.GetLatestSuccessfulRun(
            request.ResumeState!.StageRuns,
            StageNames.Vad);
        SpeechRegionsArtifactSnapshot? snapshot = latestVadRun is null
            ? null
            : await artifactWriter.TryReadSpeechRegionsSnapshotAsync(
                currentRoutingPlan.VadAudioArtifact.ProjectId,
                currentRoutingPlan.VadAudioArtifact,
                request.CancellationToken).ConfigureAwait(false);

        return new CurrentVadResumeState(latestVadRun, snapshot);
    }

    private static TranscriptAudioRoutingPlan GetCurrentRoutingPlan(
        TranscriptPreflightRequest request,
        HashSet<string> resumableStages)
    {
        if (!resumableStages.Contains(StageNames.SpeechEnhancement))
        {
            return request.AudioRoutingPlan;
        }

        return TranscriptPipelineResumeHydrator.GetSpeechEnhancementResumeRoute(
            request.NormalizedAudioArtifact,
            request.AudioRoutingPlan,
            request.ResumeState!.ProjectState.Artifacts,
            request.ResumeState.StageRuns).AudioRoutingPlan;
    }

    private static bool CanSkipStagePreflight(
        string stageName,
        TranscriptPreflightRequest request,
        CurrentVadResumeState currentVad,
        TranscriptAudioRoutingPlan currentRoutingPlan)
    {
        if (string.Equals(stageName, StageNames.Vad, StringComparison.OrdinalIgnoreCase))
        {
            return currentVad.MatchesLatestRun;
        }

        if (!TranscriptResumeLineageEvaluator.IsVadDependentStage(stageName))
        {
            return true;
        }

        if (!currentVad.HasRegions)
        {
            return false;
        }

        if (!TranscriptResumeLineageEvaluator.DependentStageStartedAfterVad(
                request.ResumeState!,
                stageName,
                currentVad.LatestVadRun))
        {
            return false;
        }

        if (!TranscriptResumeLineageEvaluator.RequiresRawAsrLineage(stageName))
        {
            return true;
        }

        if (currentVad.Snapshot is null)
        {
            return false;
        }

        return TranscriptResumeLineageEvaluator.HasCurrentRawAsrArtifact(
            request.ResumeState,
            currentRoutingPlan,
            currentVad.Snapshot.StageRunId);
    }

    private static bool IsStageEligibleForResume(
        string stageName,
        bool enableSpeakerDiarization,
        bool enableAsrTextRefinement,
        HashSet<string> resumableStages)
    {
        return stageName switch
        {
            _ when string.Equals(stageName, StageNames.Diarization, StringComparison.OrdinalIgnoreCase)
                => enableSpeakerDiarization,

            _ when string.Equals(stageName, StageNames.TextRefinementAsr, StringComparison.OrdinalIgnoreCase)
                => enableAsrTextRefinement,

            _ when string.Equals(stageName, StageNames.SpeakerAssignment, StringComparison.OrdinalIgnoreCase)
                => resumableStages.Contains(StageNames.Asr) &&
                   (!enableAsrTextRefinement || resumableStages.Contains(StageNames.TextRefinementAsr)),

            _ => true
        };
    }

    private sealed record TranscriptPreflightRequest
    {
        public required TranscriptProjectState? ResumeState { get; init; }
        public required string ProjectRootPath { get; init; }
        public required IReadOnlyDictionary<string, string> ExecutionSnapshot { get; init; }
        public required TranscriptAudioRoutingPlan AudioRoutingPlan { get; init; }
        public required ProjectArtifact NormalizedAudioArtifact { get; init; }
        public required bool EnableSpeakerDiarization { get; init; }
        public required bool EnableAsrTextRefinement { get; init; }
        public required bool ForceRerun { get; init; }
        public required string? SourceLanguage { get; init; }
        public required InferenceModelPreferences ModelPreferences { get; init; }
        public required CancellationToken CancellationToken { get; init; }
    }

    private sealed record CurrentVadResumeState(
        StageRunRecord? LatestVadRun,
        SpeechRegionsArtifactSnapshot? Snapshot)
    {
        public bool MatchesLatestRun => LatestVadRun is not null && Snapshot?.StageRunId == LatestVadRun.Id;
        public bool HasRegions => MatchesLatestRun && Snapshot!.Regions.Count > 0;
    }

    private static RecognizedTranscriptSegment? ResolveRecognition(
        TranscriptSegment segment,
        Dictionary<int, RecognizedTranscriptSegment> byIndex,
        Queue<RecognizedTranscriptSegment> byOrder)
    {
        if (byIndex.TryGetValue(segment.SegmentIndex, out var recognized))
            return recognized;

        return byOrder.Count > 0 ? byOrder.Dequeue() : null;
    }

    private static TranscriptSegment CreateRevisedSegment(
        Guid revisionId,
        int segmentIndex,
        TranscriptSegment source,
        RecognizedTranscriptSegment? recognized)
    {
        if (recognized is null)
        {
            return TranscriptSegment.Create(
                revisionId,
                segmentIndex,
                source.StartSeconds,
                source.EndSeconds,
                source.Text,
                source.SpeakerId,
                source.DetectedLanguage,
                TranscriptWorkflowUtilities.CloneWords(source.Words),
                source.SpeakerAssignmentOrigin);
        }

        (double startSeconds, double endSeconds) = TranscriptWorkflowUtilities.ResolveRecognizedTiming(source, recognized);

        return TranscriptSegment.Create(
            revisionId,
            segmentIndex,
            startSeconds,
            endSeconds,
            string.IsNullOrWhiteSpace(recognized.Text) ? source.Text : recognized.Text,
            source.SpeakerId,
            recognized.DetectedLanguage ?? source.DetectedLanguage,
            TranscriptWorkflowUtilities.CreateTranscriptWords(recognized.Words),
            source.SpeakerAssignmentOrigin);
    }

    private static (TranscriptSegment[] Selected, HashSet<Guid> RequestedIds) ValidateAndSelectSegments(
        Guid[] requestedSegmentIds,
        TranscriptSegment[] existingSegments)
    {
        if (requestedSegmentIds.Length == 0)
        {
            throw new InvalidOperationException("Select at least one segment before re-transcribing.");
        }

        HashSet<Guid> requestedIds = requestedSegmentIds.ToHashSet();
        TranscriptSegment[] selectedSegments = existingSegments
            .Where(segment => requestedIds.Contains(segment.Id))
            .OrderBy(segment => segment.SegmentIndex)
            .ToArray();

        if (selectedSegments.Length != requestedSegmentIds.Length)
        {
            throw new InvalidOperationException("One or more selected segments were not found in the current transcript revision.");
        }

        return (selectedSegments, requestedIds);
    }

    private static AsrStageRequest BuildAsrStageRequest(
        Guid projectId,
        string asrAudioPath,
        SpeechRegion[] regions,
        RetranscribeTranscriptSegmentsRequest request,
        string? transcriptLanguage)
    {
        return new AsrStageRequest(
            projectId,
            asrAudioPath,
            regions,
            request.PreferredModelAlias,
            request.RequirePreferredModelAlias,
            transcriptLanguage,
            request.PreferredExecutionProvider,
            request.RequirePreferredExecutionProvider,
            request.PreferredModelVariantAlias);
    }

    private static TranscriptSegment[] CreateRevisedSegments(
        TranscriptSegment[] existingSegments,
        HashSet<Guid> requestedIds,
        Dictionary<int, RecognizedTranscriptSegment> recognizedByIndex,
        Queue<RecognizedTranscriptSegment> recognizedByOrder,
        Guid revisionId)
    {
        return existingSegments
            .Select(segment =>
            {
                RecognizedTranscriptSegment? recognized = requestedIds.Contains(segment.Id)
                    ? ResolveRecognition(segment, recognizedByIndex, recognizedByOrder)
                    : null;

                // Preserve each segment's existing identity index. Using the enumeration
                // position here renumbered sparse indices (e.g. 1,4,21,26 -> 0,1,2,3),
                // which reordered the transcript panel and broke segment references.
                return CreateRevisedSegment(revisionId, segment.SegmentIndex, segment, recognized);
            })
            .ToArray();
    }
}
