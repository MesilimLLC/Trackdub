using Trackdub.Contracts;
using Trackdub.Contracts.Licensing;
using Trackdub.Contracts.Projects;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.Media;
using Trackdub.Domain.StageRuns;

namespace Trackdub.Application.Transcripts;

public sealed class SpeechAudioEnhancementStageHandler(
    ISpeechAudioEnhancementService speechAudioEnhancementService,
    IArtifactStore artifactStore,
    IFileFingerprintService fileFingerprintService,
    IMediaAssetRepository mediaAssetRepository,
    IProjectStageRunStore stageRunStore,
    IStudioSettingsService? studioSettingsService = null,
    IApplicationLogger? logger = null,
    PipelineDegradationWriter? degradationWriter = null)
{
    private readonly ISpeechAudioEnhancementService speechAudioEnhancementService = speechAudioEnhancementService ?? throw new ArgumentNullException(nameof(speechAudioEnhancementService));
    private readonly IArtifactStore artifactStore = artifactStore ?? throw new ArgumentNullException(nameof(artifactStore));
    private readonly IFileFingerprintService fileFingerprintService = fileFingerprintService ?? throw new ArgumentNullException(nameof(fileFingerprintService));
    private readonly IMediaAssetRepository mediaAssetRepository = mediaAssetRepository ?? throw new ArgumentNullException(nameof(mediaAssetRepository));
    private readonly IProjectStageRunStore stageRunStore = stageRunStore ?? throw new ArgumentNullException(nameof(stageRunStore));

    public async Task<SpeechAudioEnhancementStageResult> HandleAsync(
        SpeechAudioEnhancementStageRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);

        StageRunRecord stageRun = await StageRunHelper
            .StartAsync(stageRunStore, request.ProjectId, StageNames.SpeechEnhancement, cancellationToken)
            .ConfigureAwait(false);

        string enhancedRelativePath = ProjectArtifactPaths.GetSpeechEnhancedAudioRelativePath(stageRun.Id);
        await using ArtifactWriteHandle enhancedHandle = artifactStore.CreateWriteHandle(enhancedRelativePath);

        try
        {
            SpeechAudioEnhancementOptions options = await ResolveOptionsAsync(request, cancellationToken)
                .ConfigureAwait(false);

            SpeechAudioEnhancementResult result = await speechAudioEnhancementService
                .EnhanceAsync(
                    new SpeechAudioEnhancementRequest(
                        artifactStore.GetPath(request.SourceAudioArtifact.RelativePath),
                        enhancedHandle.TemporaryPath,
                        options),
                    cancellationToken)
                .ConfigureAwait(false);

            await artifactStore.CommitAsync(enhancedHandle, cancellationToken).ConfigureAwait(false);

            FileFingerprint fingerprint = await fileFingerprintService
                .ComputeAsync(artifactStore.GetPath(enhancedRelativePath), cancellationToken)
                .ConfigureAwait(false);

            ProjectArtifact artifact = CreateArtifact(
                request,
                stageRun,
                enhancedRelativePath,
                fingerprint,
                result);

            await mediaAssetRepository.SaveArtifactAsync(artifact, cancellationToken).ConfigureAwait(false);

            string? afxFallbackReason = options.EnableNvidiaAfx
                && result.Backend != SpeechAudioEnhancementBackend.NvidiaAfx
                && !string.IsNullOrWhiteSpace(result.FallbackReason)
                ? result.FallbackReason
                : null;

            await TryWriteAfxFallbackDegradationAsync(request, stageRun, options, result.Backend, afxFallbackReason, cancellationToken)
                .ConfigureAwait(false);

            stageRun = ApplyRuntimeInfo(stageRun, options, result);
            stageRun = afxFallbackReason is null
                ? await StageRunHelper
                    .CompleteAsync(stageRunStore, stageRun, null, cancellationToken, null)
                    .ConfigureAwait(false)
                : await StageRunHelper
                    .PartiallyCompleteAsync(stageRunStore, stageRun, null, afxFallbackReason, cancellationToken, null, logger)
                    .ConfigureAwait(false);

            return new(stageRun, artifact, result.Backend, result.BackendProfile);
        }
        catch (RequiredModelNotAvailableException ex)
        {
            if (degradationWriter is not null)
            {
                try
                {
                    await degradationWriter.WriteAsync(
                        new PipelineDegradationRecord(
                            StageNames.SpeechEnhancement,
                            "SPEECH_ENHANCEMENT_MODEL_UNAVAILABLE",
                            ex.Message,
                            Detail: null,
                            SelectedFallback: "Using source audio without enhancement",
                            RecommendedAction: "Download the speech enhancement model or disable this stage.",
                            DateTimeOffset.UtcNow,
                            stageRun.Id),
                        request.ProjectId,
                        request.MediaAsset.Id,
                        cancellationToken).ConfigureAwait(false);
                }
                catch (Exception degradationEx) when (degradationEx is not OperationCanceledException)
                {
                    logger?.LogWarning("Failed to write degradation record for speech enhancement model unavailable.", degradationEx);
                }
            }
            stageRun = await StageRunHelper
                .SkipAsync(stageRunStore, stageRun, null, ex.Message, cancellationToken, null, logger)
                .ConfigureAwait(false);
            return new SpeechAudioEnhancementStageResult(stageRun, request.SourceAudioArtifact);
        }
        catch (OperationCanceledException)
        {
            await StageRunHelper
                .CancelAsync(stageRunStore, stageRun, null, "Speech enhancement canceled.", CancellationToken.None, null, logger)
                .ConfigureAwait(false);
            throw;
        }
        catch (Exception ex) when (ex is not OperationCanceledException and not TaskCanceledException)
        {
            await StageRunHelper
                .FailAsync(stageRunStore, stageRun, null, ex.Message, cancellationToken, null, logger)
                .ConfigureAwait(false);
            throw;
        }
    }

    private async Task<SpeechAudioEnhancementOptions> ResolveOptionsAsync(
        SpeechAudioEnhancementStageRequest request,
        CancellationToken cancellationToken)
    {
        SpeechAudioEnhancementOptions options;
        StudioSettings? loadedSettings = null;
        if (request.Options is not null)
        {
            options = request.Options;
        }
        else if (studioSettingsService is not null)
        {
            try
            {
                StudioSettings settings = await studioSettingsService.LoadAsync(cancellationToken).ConfigureAwait(false);
                loadedSettings = settings;
                options = SpeechAudioEnhancementOptions.FromStudioSettings(settings);
            }
            catch (Exception ex) when (ex is not OperationCanceledException and not TaskCanceledException)
            {
                // Settings are optional for the live DeepFilterNet path. Never fail the stage
                // because AFX preference loading broke.
                logger?.LogWarning(
                    "Failed to load studio settings for speech enhancement options; using defaults.",
                    ex);
                options = SpeechAudioEnhancementOptions.Default;
            }
        }
        else
        {
            options = SpeechAudioEnhancementOptions.Default;
        }

        if (!string.IsNullOrWhiteSpace(request.FarEndReferenceAudioPath))
        {
            options = options with { FarEndReferenceAudioPath = request.FarEndReferenceAudioPath };
        }

        // Provider selection mirrors the VAD stage: an explicit per-run pin from the
        // generation stage wins; otherwise fall back to the settings-derived hardware
        // override / global preference resolved through the same factory the planner
        // requests use. Explicit request Options keep their own provider preference.
        if (request.PreferredExecutionProvider is not null)
        {
            options = options with
            {
                PreferredExecutionProvider = request.PreferredExecutionProvider,
                RequirePreferredExecutionProvider = request.RequirePreferredExecutionProvider
            };
        }
        else if (loadedSettings is not null)
        {
            try
            {
                RuntimeModelSelections selections =
                    RuntimeModelRequestFactory.CreateSelectionsFromSettings(loadedSettings);
                RuntimeModelRequestOptions requestOptions = RuntimeModelRequestFactory.CreateOptions(selections);
                if (RuntimeModelRequestFactory.ResolvePreferredExecutionProvider(
                        requestOptions, RuntimeStage.SpeechEnhancement) is { } preferred)
                {
                    options = options with
                    {
                        PreferredExecutionProvider = preferred,
                        RequirePreferredExecutionProvider =
                            RuntimeModelRequestFactory.IsPreferredExecutionProviderRequired(
                                requestOptions, RuntimeStage.SpeechEnhancement)
                    };
                }
            }
            catch (Exception ex) when (ex is not OperationCanceledException and not TaskCanceledException)
            {
                // Provider selection is a preference, never a reason to fail the stage.
                logger?.LogWarning(
                    "Failed to resolve speech enhancement execution provider from settings; using defaults.",
                    ex);
            }
        }

        return options;
    }

    private static StageRunRecord ApplyRuntimeInfo(
        StageRunRecord stageRun,
        SpeechAudioEnhancementOptions options,
        SpeechAudioEnhancementResult result)
    {
        ExecutionProviderKind requestedProvider =
            options.PreferredExecutionProvider ?? ExecutionProviderKind.Cpu;
        string requestedProviderLabel =
            RuntimeModelRequestFactory.FormatExecutionProviderLabel(requestedProvider);
        string selectedProviderLabel = !string.IsNullOrWhiteSpace(result.SelectedExecutionProvider)
            ? result.SelectedExecutionProvider.Trim()
            : result.Backend switch
            {
                SpeechAudioEnhancementBackend.NvidiaAfx => "nvidia-afx",
                SpeechAudioEnhancementBackend.DeepFilterNet => "unknown",
                _ => "ffmpeg"
            };
        return stageRun.WithRuntimeInfo(
            requestedProviderLabel,
            selectedProviderLabel,
            fallbackReason: result.FallbackReason);
    }

    private async Task TryWriteAfxFallbackDegradationAsync(
        SpeechAudioEnhancementStageRequest request,
        StageRunRecord stageRun,
        SpeechAudioEnhancementOptions options,
        SpeechAudioEnhancementBackend backend,
        string? fallbackReason,
        CancellationToken cancellationToken)
    {
        if (degradationWriter is null || fallbackReason is null)
        {
            return;
        }

        string fallbackLabel = backend switch
        {
            SpeechAudioEnhancementBackend.DeepFilterNet => "DeepFilterNet speech enhancement",
            _ => result.Backend.ToString(),
        };

        try
        {
            await degradationWriter.WriteAsync(
                new PipelineDegradationRecord(
                    StageNames.SpeechEnhancement,
                    "NVIDIA_AFX_FALLBACK",
                    $"NVIDIA AFX ({options.NvidiaAfxProfile}) fell back to {fallbackLabel}: {fallbackReason}",
                    Detail: fallbackReason,
                    SelectedFallback: fallbackLabel,
                    RecommendedAction: "Verify NVIDIA AFX runtime readiness and license acceptance in Settings.",
                    DateTimeOffset.UtcNow,
                    stageRun.Id),
                request.ProjectId,
                request.MediaAsset.Id,
                cancellationToken).ConfigureAwait(false);
        }
        catch (Exception degradationEx) when (degradationEx is not OperationCanceledException)
        {
            logger?.LogWarning("Failed to write degradation record for NVIDIA AFX fallback.", degradationEx);
        }
    }

    private static ProjectArtifact CreateArtifact(
        SpeechAudioEnhancementStageRequest request,
        StageRunRecord stageRun,
        string relativePath,
        FileFingerprint fingerprint,
        SpeechAudioEnhancementResult result)
    {
        Guid artifactId = request.ExistingArtifacts
            .Where(artifact => artifact.Kind == ArtifactKind.SpeechEnhancedAudio)
            .OrderByDescending(artifact => artifact.CreatedAtUtc)
            .Select(artifact => artifact.Id)
            .FirstOrDefault();

        if (artifactId == Guid.Empty)
        {
            artifactId = Guid.NewGuid();
        }

        return new ProjectArtifact(
            artifactId,
            request.ProjectId,
            request.MediaAsset.Id,
            ArtifactKind.SpeechEnhancedAudio,
            relativePath,
            fingerprint.Sha256,
            fingerprint.SizeBytes,
            result.DurationSeconds,
            result.SampleRate,
            result.ChannelCount,
            DateTimeOffset.UtcNow,
            StageRunId: stageRun.Id,
            Provenance: BuildProvenance(request, result));
    }

    private static string BuildProvenance(
        SpeechAudioEnhancementStageRequest request,
        SpeechAudioEnhancementResult result)
    {
        string backend = result.Backend switch
        {
            SpeechAudioEnhancementBackend.NvidiaAfx => "nvidia-afx",
            SpeechAudioEnhancementBackend.DeepFilterNet => "deepfilternet",
            _ => "ffmpeg"
        };
        string profile = string.IsNullOrWhiteSpace(result.BackendProfile)
            ? string.Empty
            : $":profile={result.BackendProfile}";
        return $"generated-{backend}-speech-enhancement:{request.SourceAudioArtifact.Id:D}{profile}";
    }
}

public sealed record SpeechAudioEnhancementStageRequest(
    Guid ProjectId,
    MediaAsset MediaAsset,
    ProjectArtifact SourceAudioArtifact,
    IReadOnlyList<ProjectArtifact> ExistingArtifacts,
    SpeechAudioEnhancementOptions? Options = null,
    string? FarEndReferenceAudioPath = null,
    ExecutionProviderKind? PreferredExecutionProvider = null,
    bool RequirePreferredExecutionProvider = false);

public sealed record SpeechAudioEnhancementStageResult(
    StageRunRecord StageRun,
    ProjectArtifact EnhancedAudioArtifact,
    SpeechAudioEnhancementBackend? Backend = null,
    string? BackendProfile = null);
