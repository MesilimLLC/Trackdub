using System.Text.Json;
using System.Text.Json.Serialization;
using Trackdub.Contracts;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.Projects;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.Media;
using Trackdub.Domain.StageRuns;

namespace Trackdub.Application.Transcripts;

public sealed record OverlapRescueStageRequest(
    Guid ProjectId,
    MediaAsset MediaAsset,
    ProjectArtifact SourceAudioArtifact,
    IReadOnlyList<OverlapRegion> Regions,
    IReadOnlyList<ProjectArtifact> ExistingArtifacts,
    string? PreferredModelAlias = null,
    ExecutionProviderKind? PreferredExecutionProvider = null,
    bool RequirePreferredExecutionProvider = false,
    string? PreferredModelVariantAlias = null);

public sealed record OverlapRescueCandidateArtifact(
    int CandidateIndex,
    ProjectArtifact? Artifact,
    Guid? TargetSpeakerId = null,
    Guid? TargetVisualTrackId = null,
    string? SkipReason = null)
{
    public string? EnrollmentAudioSha256 { get; init; }
}

public sealed record OverlapRescueRegionResult(
    int RegionIndex,
    double StartSeconds,
    double EndSeconds,
    IReadOnlyList<OverlapRescueCandidateArtifact> Candidates,
    ProjectArtifact MetadataArtifact,
    bool PermutationWarning,
    string? SkipReason = null)
{
    // Preserve the old constructor and accessors for legacy two-source callers.
    public OverlapRescueRegionResult(
        int regionIndex,
        double startSeconds,
        double endSeconds,
        ProjectArtifact sourceCandidate0,
        ProjectArtifact sourceCandidate1,
        ProjectArtifact metadataArtifact,
        bool permutationWarning,
        string? skipReason = null)
        : this(regionIndex, startSeconds, endSeconds,
            [new(0, sourceCandidate0), new(1, sourceCandidate1)],
            metadataArtifact, permutationWarning, skipReason)
    {
    }

    [JsonIgnore]
    public ProjectArtifact SourceCandidate0 => GetRequiredCandidate(0);
    [JsonIgnore]
    public ProjectArtifact SourceCandidate1 => GetRequiredCandidate(1);

    private ProjectArtifact GetRequiredCandidate(int index) =>
        Candidates.SingleOrDefault(candidate => candidate.CandidateIndex == index)?.Artifact
        ?? throw new InvalidOperationException($"Overlap rescue candidate {index} was not produced.");
}

public sealed record OverlapRescueStageResult(
    StageRunRecord StageRun,
    IReadOnlyList<OverlapRescueRegionResult> Regions,
    IReadOnlyList<ProjectArtifact> Artifacts);

public sealed class OverlapRescueStageHandler(
    IOverlapRescueEngine overlapRescueEngine,
    IAudioClipExtractor audioClipExtractor,
    IArtifactStore artifactStore,
    IFileFingerprintService fileFingerprintService,
    IMediaAssetRepository mediaAssetRepository,
    IProjectStageRunStore stageRunStore,
    IRuntimePlanningPreferences? runtimePlanningPreferences = null,
    IApplicationLogger? logger = null,
    PipelineDegradationWriter? degradationWriter = null)
{
    private readonly IOverlapRescueEngine overlapRescueEngine = overlapRescueEngine ?? throw new ArgumentNullException(nameof(overlapRescueEngine));
    private readonly IAudioClipExtractor audioClipExtractor = audioClipExtractor ?? throw new ArgumentNullException(nameof(audioClipExtractor));
    private readonly IArtifactStore artifactStore = artifactStore ?? throw new ArgumentNullException(nameof(artifactStore));
    private readonly IFileFingerprintService fileFingerprintService = fileFingerprintService ?? throw new ArgumentNullException(nameof(fileFingerprintService));
    private readonly IMediaAssetRepository mediaAssetRepository = mediaAssetRepository ?? throw new ArgumentNullException(nameof(mediaAssetRepository));
    private readonly IProjectStageRunStore stageRunStore = stageRunStore ?? throw new ArgumentNullException(nameof(stageRunStore));

    public async Task<OverlapRescueStageResult> HandleAsync(
        OverlapRescueStageRequest request,
        IProgress<OverlapRescueProgress>? progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);

        StageRunRecord stageRun = await StageRunHelper
            .StartAsync(stageRunStore, request.ProjectId, StageNames.OverlapRescue, cancellationToken)
            .ConfigureAwait(false);

        if (request.Regions.Count == 0)
        {
            const string skipReason = "No overlap regions detected; overlap speech rescue skipped.";

            if (degradationWriter is not null)
            {
                try
                {
                    await degradationWriter.WriteAsync(
                        new PipelineDegradationRecord(
                            StageNames.OverlapRescue,
                            "OVERLAP_RESCUE_NO_REGIONS",
                            skipReason,
                            Detail: null,
                            SelectedFallback: null,
                            RecommendedAction: null,
                            DateTimeOffset.UtcNow,
                            stageRun.Id),
                        request.ProjectId,
                        request.MediaAsset.Id,
                        cancellationToken).ConfigureAwait(false);
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    logger?.LogWarning("Failed to write degradation record for overlap rescue no regions.", ex);
                }
            }

            stageRun = await StageRunHelper
                .SkipAsync(stageRunStore, stageRun, overlapRescueEngine as IStageRuntimeExecutionReporter,
                    skipReason, CancellationToken.None, runtimePlanningPreferences, logger)
                .ConfigureAwait(false);
            return new OverlapRescueStageResult(stageRun, [], []);
        }

        string tempDirectory = OverlapRescueTempDirectories.GetRunDirectory(stageRun.Id);
        Directory.CreateDirectory(tempDirectory);
        string sourceAudioPath = artifactStore.GetPath(request.SourceAudioArtifact.RelativePath);
        var regionResults = new List<OverlapRescueRegionResult>();
        var artifacts = new List<ProjectArtifact>();
        int totalRegions = request.Regions.Count;

        try
        {
            for (int regionIndex = 0; regionIndex < totalRegions; regionIndex++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                OverlapRegion region = request.Regions[regionIndex];
                string regionTempPath = Path.Join(tempDirectory, $"region-{regionIndex}.wav");
                if (region.RequestedSourceCount is < 1 or > OverlapRescueRequest.MaximumSourceCount ||
                    (region.RequestedSourceCount == 1 && region.Targets is null) ||
                    (region.Targets is not null && region.Targets.Count != region.RequestedSourceCount))
                {
                    throw new InvalidOperationException("Overlap source count and requested targets are inconsistent.");
                }

                OverlapRescueSourceRequest[] sourceRequests = Enumerable.Range(0, region.RequestedSourceCount)
                    .Select(index => new OverlapRescueSourceRequest(
                        index,
                        Path.Join(tempDirectory, $"region-{regionIndex}-candidate-{index}.wav"),
                        region.Targets?[index]))
                    .ToArray();

                await audioClipExtractor
                    .ExtractAsync(sourceAudioPath, region.StartSeconds, region.EndSeconds, regionTempPath, cancellationToken)
                    .ConfigureAwait(false);

                var engineRequest = new OverlapRescueRequest(
                        regionTempPath,
                        sourceRequests[0].OutputPath,
                        sourceRequests.Length > 1 ? sourceRequests[1].OutputPath : string.Empty,
                        region.StartSeconds,
                        region.EndSeconds,
                        request.PreferredModelAlias,
                        request.PreferredExecutionProvider?.ToString(),
                        request.RequirePreferredExecutionProvider,
                        request.PreferredModelVariantAlias)
                {
                    Sources = region.RequestedSourceCount == 2 && region.Targets is null ? null : sourceRequests
                };
                IReadOnlyList<OverlapRescueSourceRequest> validatedSources = engineRequest.GetSources();
                OverlapRescueResult rescueResult = await overlapRescueEngine.RescueAsync(
                    engineRequest,
                    progress is null
                        ? null
                        : new Progress<OverlapRescueProgress>(update =>
                        {
                            progress.Report(update with
                            {
                                CompletedRegions = regionIndex,
                                TotalRegions = totalRegions,
                                RegionIndex = regionIndex,
                                RegionStartSeconds = region.StartSeconds,
                                RegionEndSeconds = region.EndSeconds
                            });
                        }),
                    cancellationToken).ConfigureAwait(false);

                progress?.Report(new OverlapRescueProgress(
                    CompletedRegions: regionIndex + 1,
                    TotalRegions: totalRegions,
                    RegionIndex: regionIndex,
                    RegionStartSeconds: region.StartSeconds,
                    RegionEndSeconds: region.EndSeconds,
                    IsPersistingArtifacts: true));

                IReadOnlyList<OverlapRescueCandidateOutcome> outcomes = rescueResult.GetCandidateOutcomes(validatedSources);
                foreach (OverlapRescueCandidateOutcome outcome in outcomes)
                {
                    string output = sourceRequests[outcome.CandidateIndex].OutputPath;
                    if (outcome.Status == OverlapRescueCandidateStatus.Completed &&
                        (!File.Exists(output) || new FileInfo(output).Length == 0))
                    {
                        throw new FileNotFoundException("Overlap rescue reported a completed candidate without an output.", output);
                    }

                    if (outcome.Status == OverlapRescueCandidateStatus.Skipped && File.Exists(output))
                    {
                        throw new InvalidOperationException("A skipped overlap rescue candidate unexpectedly wrote an output.");
                    }
                }

                string engineFamily = ResolveEngineFamily(rescueResult);
                string baseProvenance =
                    $"engine_family={engineFamily};region_index={regionIndex};overlap_detection={region.DetectionSource};parent_stage_run_id={stageRun.Id:D}";
                var candidates = new List<OverlapRescueCandidateArtifact>(outcomes.Count);
                var regionArtifacts = new List<ProjectArtifact>(outcomes.Count + 1);

                foreach (OverlapRescueCandidateOutcome outcome in outcomes)
                {
                    OverlapRescueSourceRequest source = sourceRequests[outcome.CandidateIndex];
                    OverlapRescueTarget? target = source.Target;
                    string? enrollmentHash = target?.EnrollmentAudioSha256 is { Length: 64 } hash && hash.All(Uri.IsHexDigit)
                        ? hash.ToLowerInvariant() : null;
                    if (outcome.Status == OverlapRescueCandidateStatus.Skipped)
                    {
                        candidates.Add(new(outcome.CandidateIndex, null, target?.SpeakerId, target?.VisualTrackId, outcome.Reason)
                        {
                            EnrollmentAudioSha256 = enrollmentHash
                        });
                        continue;
                    }

                    string relativePath = ProjectArtifactPaths.GetOverlapSourceCandidateRelativePath(
                        stageRun.Id, regionIndex, outcome.CandidateIndex);
                    await CommitFileAsync(source.OutputPath, relativePath, cancellationToken).ConfigureAwait(false);
                    FileFingerprint fingerprint = await fileFingerprintService
                        .ComputeAsync(artifactStore.GetPath(relativePath), cancellationToken).ConfigureAwait(false);

                    string targetProvenance = target is null ? string.Empty :
                        $";target_speaker_id={target.SpeakerId:D};target_visual_track_id={target.VisualTrackId?.ToString("D") ?? "none"}";
                    if (enrollmentHash is not null)
                    {
                        targetProvenance += $";enrollment_audio_sha256={enrollmentHash}";
                    }

                    ProjectArtifact artifact = CreateArtifact(
                        request, stageRun, ArtifactKind.OverlapSourceCandidate, relativePath, fingerprint, rescueResult,
                        $"{baseProvenance};source_candidate={outcome.CandidateIndex};permutation_warning={rescueResult.PermutationWarning.ToString().ToLowerInvariant()}{targetProvenance}");
                    candidates.Add(new(outcome.CandidateIndex, artifact, target?.SpeakerId, target?.VisualTrackId)
                    {
                        EnrollmentAudioSha256 = enrollmentHash
                    });
                    regionArtifacts.Add(artifact);
                }

                string metadataRelativePath = ProjectArtifactPaths.GetOverlapRescueMetadataRelativePath(stageRun.Id, regionIndex);
                var metadataPayload = new OverlapRescueRegionMetadata(
                    regionIndex,
                    region.StartSeconds,
                    region.EndSeconds,
                    rescueResult.PermutationWarning,
                    region.DetectionSource,
                    engineFamily,
                    stageRun.Id,
                    candidates.Select(candidate => new OverlapRescueCandidateMetadata(
                        candidate.CandidateIndex,
                        candidate.Artifact is not null,
                        candidate.TargetSpeakerId,
                        candidate.TargetVisualTrackId,
                        candidate.SkipReason,
                        candidate.EnrollmentAudioSha256)).ToArray());
                await CommitMetadataAsync(metadataRelativePath, metadataPayload, cancellationToken).ConfigureAwait(false);
                FileFingerprint metadataFingerprint = await fileFingerprintService
                    .ComputeAsync(artifactStore.GetPath(metadataRelativePath), cancellationToken).ConfigureAwait(false);
                ProjectArtifact metadataArtifact = CreateArtifact(
                    request, stageRun, ArtifactKind.OverlapRescueMetadata, metadataRelativePath,
                    metadataFingerprint, rescueResult, baseProvenance);
                regionArtifacts.Add(metadataArtifact);

                // Validate all outcomes and materialize every referenced file before saving artifact records.
                await mediaAssetRepository.SaveArtifactsAtomicallyAsync(regionArtifacts, cancellationToken).ConfigureAwait(false);

                regionResults.Add(new OverlapRescueRegionResult(
                    regionIndex,
                    region.StartSeconds,
                    region.EndSeconds,
                    candidates,
                    metadataArtifact,
                    rescueResult.PermutationWarning,
                    candidates.All(static candidate => candidate.Artifact is null) ? "No requested source could be rescued." : null));
                artifacts.AddRange(regionArtifacts);
            }

            bool anyPermutationWarning = regionResults.Any(static region => region.PermutationWarning);
            if (anyPermutationWarning && degradationWriter is not null)
            {
                try
                {
                    int affectedCount = regionResults.Count(r => r.PermutationWarning);
                    await degradationWriter.WriteAsync(
                        new PipelineDegradationRecord(
                            StageNames.OverlapRescue,
                            "OVERLAP_RESCUE_PERMUTATION_WARNING",
                            "One or more overlap regions completed with source-candidate permutation warnings.",
                            Detail: $"{affectedCount} of {regionResults.Count} regions affected",
                            SelectedFallback: null,
                            RecommendedAction: "Review overlap rescue results; source candidates may be swapped.",
                            DateTimeOffset.UtcNow,
                            stageRun.Id),
                        request.ProjectId,
                        request.MediaAsset.Id,
                        cancellationToken).ConfigureAwait(false);
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    logger?.LogWarning("Failed to write degradation record for overlap rescue permutation warning.", ex);
                }
            }

            bool anySkippedCandidate = regionResults.Any(static region => region.Candidates.Any(static candidate => candidate.Artifact is null));
            bool anyProducedCandidate = regionResults.Any(static region => region.Candidates.Any(static candidate => candidate.Artifact is not null));
            stageRun = !anyProducedCandidate
                ? await StageRunHelper.SkipAsync(stageRunStore, stageRun, overlapRescueEngine as IStageRuntimeExecutionReporter,
                    "No requested overlap source could be rescued.", cancellationToken, runtimePlanningPreferences, logger).ConfigureAwait(false)
                : anyPermutationWarning || anySkippedCandidate
                ? await StageRunHelper
                    .PartiallyCompleteAsync(stageRunStore, stageRun, overlapRescueEngine,
                        anySkippedCandidate ? "Overlap rescue completed with missing source candidates." : "Overlap rescue completed with source-candidate permutation warnings.", cancellationToken, runtimePlanningPreferences)
                    .ConfigureAwait(false)
                : await StageRunHelper
                    .CompleteAsync(stageRunStore, stageRun, overlapRescueEngine, cancellationToken, runtimePlanningPreferences)
                    .ConfigureAwait(false);

            return new OverlapRescueStageResult(stageRun, regionResults, artifacts);
        }
        catch (OperationCanceledException)
        {
            await StageRunHelper
                .CancelAsync(stageRunStore, stageRun, overlapRescueEngine, "Overlap rescue canceled.", CancellationToken.None, runtimePlanningPreferences, logger)
                .ConfigureAwait(false);
            throw;
        }
        catch (Exception ex)
        {
            await StageRunHelper
                .FailAsync(stageRunStore, stageRun, overlapRescueEngine, ex.Message, cancellationToken, runtimePlanningPreferences, logger)
                .ConfigureAwait(false);
            throw;
        }
        finally
        {
            OverlapRescueTempDirectories.DeleteIfExists(tempDirectory);
        }
    }

    private static string ResolveEngineFamily(OverlapRescueResult result)
    {
        if (result.Metadata is not null &&
            result.Metadata.TryGetValue("engine_family", out string? engineFamily) &&
            !string.IsNullOrWhiteSpace(engineFamily))
        {
            return engineFamily.Trim().ToLowerInvariant();
        }

        return "sepformer";
    }

    private async Task CommitFileAsync(string sourcePath, string relativePath, CancellationToken cancellationToken)
    {
        if (!File.Exists(sourcePath) || new FileInfo(sourcePath).Length == 0)
        {
            throw new FileNotFoundException("Overlap rescue output was not created.", sourcePath);
        }

        await using ArtifactWriteHandle handle = artifactStore.CreateWriteHandle(relativePath);
        Directory.CreateDirectory(Path.GetDirectoryName(handle.TemporaryPath)!);
        File.Copy(sourcePath, handle.TemporaryPath, overwrite: true);
        await OverlapArtifactPromotion.CreateAsync(artifactStore, handle, fileFingerprintService, cancellationToken).ConfigureAwait(false);
    }

    private async Task CommitMetadataAsync(
        string relativePath,
        OverlapRescueRegionMetadata metadata,
        CancellationToken cancellationToken)
    {
        await using ArtifactWriteHandle handle = artifactStore.CreateWriteHandle(relativePath);
        Directory.CreateDirectory(Path.GetDirectoryName(handle.TemporaryPath)!);
        await File.WriteAllTextAsync(
            handle.TemporaryPath,
            JsonSerializer.Serialize(metadata, OverlapRescueJson.Options),
            cancellationToken).ConfigureAwait(false);
        await OverlapArtifactPromotion.CreateAsync(artifactStore, handle, fileFingerprintService, cancellationToken).ConfigureAwait(false);
    }

    private static ProjectArtifact CreateArtifact(
        OverlapRescueStageRequest request,
        StageRunRecord stageRun,
        ArtifactKind kind,
        string relativePath,
        FileFingerprint fingerprint,
        OverlapRescueResult result,
        string provenance) =>
        new(
            Guid.NewGuid(),
            request.ProjectId,
            request.MediaAsset.Id,
            kind,
            relativePath,
            fingerprint.Sha256,
            fingerprint.SizeBytes,
            result.DurationSeconds,
            result.SampleRate,
            result.ChannelCount,
            DateTimeOffset.UtcNow,
            stageRun.Id,
            provenance);
}

internal sealed record OverlapRescueRegionMetadata(
    int RegionIndex,
    double StartSeconds,
    double EndSeconds,
    bool PermutationWarning,
    string OverlapDetection,
    string EngineFamily,
    Guid ParentStageRunId,
    IReadOnlyList<OverlapRescueCandidateMetadata> Candidates);

internal sealed record OverlapRescueCandidateMetadata(
    int CandidateIndex,
    bool Produced,
    Guid? TargetSpeakerId,
    Guid? TargetVisualTrackId,
    string? SkipReason,
    string? EnrollmentAudioSha256);

internal static class OverlapRescueJson
{
    public static readonly JsonSerializerOptions Options = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        WriteIndented = true
    };
}

internal static class OverlapRescueTempDirectories
{
    private const string Prefix = "trackdub-overlap-rescue-";

    public static string GetRunDirectory(Guid stageRunId) =>
        Path.Join(Path.GetTempPath(), $"{Prefix}{stageRunId:N}");

    public static void DeleteIfExists(string directory)
    {
        if (!Directory.Exists(directory))
        {
            return;
        }

        try
        {
            Directory.Delete(directory, recursive: true);
        }
        catch
        {
            // Best-effort cleanup.
        }
    }
}
