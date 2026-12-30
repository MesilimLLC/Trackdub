using System.Text.Json;
using System.Text.Json.Serialization;

using Trackdub.Contracts.Pipeline;
using Trackdub.Application.SemanticPrompts;
using Trackdub.Domain.StageRuns;
using Trackdub.Sdk;

namespace Trackdub.Cli.Handlers;

/// <summary>
/// Executes a single pipeline stage against an existing on-disk project.
/// </summary>
internal static class RunStageHandler
{
    private static readonly JsonSerializerOptions s_outputJsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        Converters = { new JsonStringEnumConverter(JsonNamingPolicy.CamelCase) },
    };

    public static async Task<int> ExecuteAsync(
        TrackdubSessionFactory factory,
        string projectPath,
        string stageName,
        string? modelAlias,
        IProgress<PipelineProgressEvent>? progress,
        TextWriter output,
        CancellationToken cancellationToken,
        string? anchorEvidencePath = null)
    {
        if (anchorEvidencePath is not null &&
            (!string.Equals(stageName, StageNames.Separation, StringComparison.OrdinalIgnoreCase) || string.IsNullOrWhiteSpace(modelAlias)))
        {
            CliErrorReporter.ReportValidationError(ErrorCode.InvalidArgument,
                "Anchor evidence requires the separation stage and an explicit SAM-Audio model.", "--anchor-evidence");
            return Program.ExitArgumentError;
        }
        string resolvedProjectPath = Path.GetFullPath(UserPathText.Normalize(projectPath));
        if (!Directory.Exists(resolvedProjectPath))
        {
            CliErrorReporter.ReportValidationError(
                ErrorCode.ProjectNotFound,
                $"Project directory not found: {resolvedProjectPath}",
                "--project");
            return Program.ExitPipelineFailure;
        }

        if (!TrackdubProjectPaths.ContainsDatabase(resolvedProjectPath))
        {
            CliErrorReporter.ReportValidationError(
                ErrorCode.ProjectNotFound,
                $"No valid .trackdub project found in: {resolvedProjectPath}",
                "--project");
            return Program.ExitPipelineFailure;
        }

        using ProjectLock? projectLock = CliProjectLock.TryAcquire(resolvedProjectPath);
        if (projectLock is null)
        {
            return Program.ExitPipelineFailure;
        }

        TrackdubProjectContext? projectContext = await TrackdubProjectContextResolver
            .TryOpenAsync(factory, resolvedProjectPath, cancellationToken)
            .ConfigureAwait(false);

        if (projectContext is null)
        {
            CliErrorReporter.ReportValidationError(
                ErrorCode.ProjectNotFound,
                $"Failed to open project at: {resolvedProjectPath}",
                "--project");
            return Program.ExitPipelineFailure;
        }

        string sourceMediaPath = ResolveSourceMediaPath(
            resolvedProjectPath,
            stageName,
            projectContext.SourceMediaPath);

        if (TrackdubPipelineStages.RequiresSourceMedia(stageName)
            && string.IsNullOrWhiteSpace(projectContext.SourceMediaPath))
        {
            CliErrorReporter.ReportValidationError(
                ErrorCode.MediaNotFound,
                "Project has no stored source media path. Re-ingest or relocate source media before running this stage.",
                "--project");
            return Program.ExitArgumentError;
        }

        if (TrackdubPipelineStages.RequiresTargetLanguage(stageName)
            && string.IsNullOrWhiteSpace(projectContext.TargetLanguageCode))
        {
            CliErrorReporter.ReportValidationError(
                ErrorCode.InvalidArgument,
                "Project has no target language. Set a target language before running this stage.",
                "--target-language");
            return Program.ExitArgumentError;
        }

        Dictionary<string, string>? modelPreferences = null;
        if (modelAlias is not null)
        {
            modelPreferences = CliModelOverrides.TryBuildRunStageModelPreferences(stageName, modelAlias);
            if (modelPreferences is null)
            {
                return Program.ExitArgumentError;
            }
        }

        StemSeparationPrompt? prompt = null;
        if (anchorEvidencePath is not null)
        {
            try
            {
                var info = new FileInfo(Path.GetFullPath(anchorEvidencePath));
                if (info.Length > 1024 * 1024)
                {
                    throw new ArgumentException("Anchor evidence JSON exceeds 1 MiB.");
                }
                await using var stream = info.OpenRead();
                var evidence = await JsonSerializer.DeserializeAsync<SemanticAnchorAudioClockEvidence>(
                    stream, CliJsonOptions.Default, cancellationToken).ConfigureAwait(false)
                    ?? throw new ArgumentException("Anchor evidence is missing.");
                await using var session = factory.CreateSession(resolvedProjectPath);
                var state = await session.Workspace.Project.OpenAsync(cancellationToken).ConfigureAwait(false);
                if (state.ProjectState.MediaAsset is not { } media ||
                    evidence.Source is null || state.VisualMapRevisionId != evidence.RevisionId ||
                    media.Id != evidence.Source.MediaAssetId || media.ProjectId != evidence.Source.ProjectId ||
                    !string.Equals(media.FingerprintSha256, evidence.Source.Sha256, StringComparison.OrdinalIgnoreCase) ||
                    !state.Speakers.Any(s => s.Id == evidence.SpeakerId))
                {
                    throw new ArgumentException("Anchor evidence is stale or belongs to a different project speaker/source.");
                }
                var revision = await session.VisualMaps.ReadAsync(media.ProjectId, media.Id, evidence.RevisionId, cancellationToken)
                    .ConfigureAwait(false) ?? throw new ArgumentException("Visual map revision is missing.");
                var temporal = SemanticTemporalAnchorPlanner.PlanFromAudioClock(revision, evidence);
                if (temporal.Spans.Count == 0)
                {
                    throw new ArgumentException("No corroborated positive spans; leave temporal conditioning off rather than guessing.");
                }
                prompt = new StemSeparationPrompt("speech", Temporal: temporal);
            }
            catch (Exception ex) when (ex is ArgumentException or IOException or UnauthorizedAccessException or JsonException or OverflowException)
            {
                CliErrorReporter.ReportValidationError(ErrorCode.InvalidArgument, ex.Message, "--anchor-evidence");
                return Program.ExitArgumentError;
            }
        }

        var engine = new TrackdubDubbingEngine(factory);
        var dubbingOptions = new DubbingSessionOptions
        {
            SourceMediaPath = sourceMediaPath,
            ProjectOutputDirectory = resolvedProjectPath,
            TargetLanguageCode = projectContext.TargetLanguageCode ?? string.Empty,
            ModelPreferences = modelPreferences,
            StageFilter = [stageName],
            ForceRerun = true,
            StemSeparationPrompt = prompt,
        };

        DubbingRunResult result;
        try
        {
            result = await engine.ExecuteAsync(dubbingOptions, progress, cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            CliErrorReporter.ReportError(ErrorCode.Cancelled, "Stage execution was cancelled.");
            return Program.ExitPipelineFailure;
        }

        StageOutcome? stageOutcome = result.StageOutcomes
            .FirstOrDefault(o => string.Equals(o.StageName, stageName, StringComparison.OrdinalIgnoreCase));
        StageOutcome? postExport = string.Equals(stageName, StageNames.LipSynthesis, StringComparison.OrdinalIgnoreCase)
            ? result.StageOutcomes.LastOrDefault(o =>
                string.Equals(o.StageName, StageNames.Export, StringComparison.OrdinalIgnoreCase))
            : null;

        if (result.OverallStatus == DubbingRunStatus.PreFlightFailed)
        {
            if (result.PreFlightFailures is { Count: > 0 })
            {
                foreach (string failure in result.PreFlightFailures)
                {
                    CliErrorReporter.ReportError(ErrorCode.StagePrerequisiteMissing, failure);
                }
            }

            return Program.ExitPipelineFailure;
        }

        if (stageOutcome is null || stageOutcome.Status == StageStatus.Failed)
        {
            CliErrorReporter.ReportStageFailure(
                ErrorCode.StageFailed,
                stageName,
                stageOutcome?.ReasonCode ?? "Stage execution failed",
                stageOutcome?.ArtifactPaths);
            return Program.ExitPipelineFailure;
        }

        if (stageOutcome.Status == StageStatus.Skipped)
        {
            string reason = stageOutcome.ReasonCode ?? "PREREQUISITE_FAILED";
            CliErrorReporter.ReportStageFailure(
                ErrorCode.StagePrerequisiteMissing,
                stageName,
                $"Stage skipped: {reason}",
                artifactPaths: null);
            return Program.ExitPipelineFailure;
        }

        if (postExport?.Status == StageStatus.Failed)
        {
            CliErrorReporter.ReportStageFailure(
                ErrorCode.StageFailed,
                StageNames.Export,
                postExport.ReasonCode ?? "Post-repair export failed",
                postExport.ArtifactPaths);
            return Program.ExitPipelineFailure;
        }

        var payload = new RunStageOutput
        {
            Stage = stageName,
            Status = stageOutcome.Status.ToString(),
            ArtifactPaths = stageOutcome.ArtifactPaths.Count > 0 ? stageOutcome.ArtifactPaths : null,
            ElapsedSeconds = (stageOutcome.EndTime - stageOutcome.StartTime).TotalSeconds,
            ExportStatus = postExport?.Status.ToString(),
            ExportArtifactPaths = postExport?.ArtifactPaths.Count > 0 ? postExport.ArtifactPaths : null,
        };

        string json = JsonSerializer.Serialize(payload, s_outputJsonOptions);
        await output.WriteLineAsync(json).ConfigureAwait(false);
        return Program.ExitSuccess;
    }

    private static string ResolveSourceMediaPath(
        string projectRootPath,
        string stageName,
        string? storedSourceMediaPath)
    {
        if (!string.IsNullOrWhiteSpace(storedSourceMediaPath))
        {
            return storedSourceMediaPath;
        }

        return Path.Join(projectRootPath, "source-media");
    }

    private sealed class RunStageOutput
    {
        public string? Stage { get; init; }
        public string? Status { get; init; }
        public IReadOnlyList<string>? ArtifactPaths { get; init; }
        public double ElapsedSeconds { get; init; }
        public string? ExportStatus { get; init; }
        public IReadOnlyList<string>? ExportArtifactPaths { get; init; }
    }
}
