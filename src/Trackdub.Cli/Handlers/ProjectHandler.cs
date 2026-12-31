using System.Text.Json;

using Trackdub.Application.Transcripts;
using Trackdub.Contracts.Projects;
using Trackdub.Sdk;

namespace Trackdub.Cli.Handlers;

/// <summary>
/// Creates and inspects Trackdub project spines without auto-starting transcription.
/// </summary>
internal static class ProjectHandler
{
    public static async Task<int> CreateAsync(
        TrackdubSessionFactory factory,
        string mediaPath,
        string? projectName,
        string? outputDirectory,
        TextWriter output,
        CancellationToken cancellationToken)
    {
        (int exitCode, ProjectCreateResult? result) = await TryCreateAsync(
            factory,
            mediaPath,
            projectName,
            outputDirectory,
            cancellationToken).ConfigureAwait(false);

        if (result is null)
        {
            return exitCode;
        }

        var payload = new ProjectCreateOutput
        {
            ProjectPath = result.ProjectPath,
            ProjectId = result.ProjectId,
            SourceMediaPath = result.SourceMediaPath,
        };

        string json = JsonSerializer.Serialize(payload, CliJsonOptions.Default);
        await output.WriteLineAsync(json).ConfigureAwait(false);
        return exitCode;
    }

    public static async Task<int> OpenAsync(
        TrackdubSessionFactory factory,
        string projectPath,
        TextWriter output,
        CancellationToken cancellationToken)
    {
        if (!TryResolveFullPath(projectPath, out string resolvedProjectPath))
        {
            CliErrorReporter.ReportValidationError(
                ErrorCode.ProjectNotFound,
                $"Project directory not found: {UserPathText.Normalize(projectPath)}",
                "--project");
            return Program.ExitArgumentError;
        }

        if (!ValidateProjectRoot(resolvedProjectPath, out int validationExitCode))
        {
            return validationExitCode;
        }

        await using TrackdubSession session = factory.CreateSession(resolvedProjectPath);
        TranscriptProjectState state = await session.Workspace.Project
            .OpenAsync(cancellationToken)
            .ConfigureAwait(false);

        ProjectSummaryOutput payload = BuildSummary(resolvedProjectPath, state);
        string json = JsonSerializer.Serialize(payload, CliJsonOptions.Default);
        await output.WriteLineAsync(json).ConfigureAwait(false);
        return Program.ExitSuccess;
    }

    private static bool TryVisualMapRoot(string path, out string root, out int exitCode)
    {
        if (TryResolveFullPath(path, out root))
        {
            return ValidateProjectRoot(root, out exitCode);
        }

        CliErrorReporter.ReportValidationError(ErrorCode.InvalidArgument, "Invalid project path.", "--project");
        exitCode = Program.ExitArgumentError;
        return false;
    }

    internal static async Task<int> ReviewVisualMapAsync(TrackdubSessionFactory factory, string projectPath,
        Guid revisionId, int binding, string decision, TextWriter output, CancellationToken token)
    {
        if (!TryVisualMapRoot(projectPath, out string root, out int exitCode))
        {
            return exitCode;
        }

        try
        {
            var status = decision switch
            {
                "confirm" => Trackdub.Domain.VisualTracking.BindingStatus.Confirmed,
                "reject" => Trackdub.Domain.VisualTracking.BindingStatus.Rejected,
                _ => throw new ArgumentException("Unknown decision.", nameof(decision))
            };
            await using var session = factory.CreateSession(root);
            var saved = await session.ReviewVisualBindingAsync(revisionId, binding, status, token).ConfigureAwait(false);
            await output.WriteLineAsync(JsonSerializer.Serialize(new { saved.Id, saved.ParentId, binding, status },
                CliJsonOptions.Default)).ConfigureAwait(false);
            return Program.ExitSuccess;
        }
        catch (ProjectLockedException ex)
        {
            CliErrorReporter.ReportError(ErrorCode.ProjectLocked, CliProjectLock.DescribeProjectLocked(ex));
            return Program.ExitPipelineFailure;
        }
        catch (Exception ex) when (ex is InvalidOperationException or ArgumentException)
        {
            CliErrorReporter.ReportError(ErrorCode.InvalidArgument, ex.Message);
            return Program.ExitArgumentError;
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or JsonException or UnauthorizedAccessException)
        {
            CliErrorReporter.ReportError(ErrorCode.StageFailed, "Could not read or publish the visual map.");
            return Program.ExitPipelineFailure;
        }
    }

    internal static async Task<int> RescueVisualOverlapAsync(TrackdubSessionFactory factory, string projectPath,
        ReviewedVisualOverlapRequest request, TextWriter output, CancellationToken token)
    {
        if (!TryVisualMapRoot(projectPath, out string root, out int exitCode)) return exitCode;
        try
        {
            await using var session = factory.CreateSession(root);
            var result = await session.RescueReviewedVisualOverlapAsync(request, cancellationToken: token).ConfigureAwait(false);
            await output.WriteLineAsync(JsonSerializer.Serialize(result, CliJsonOptions.Default)).ConfigureAwait(false);
            return Program.ExitSuccess;
        }
        catch (ProjectLockedException ex)
        {
            CliErrorReporter.ReportError(ErrorCode.ProjectLocked, CliProjectLock.DescribeProjectLocked(ex));
            return Program.ExitPipelineFailure;
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException)
        {
            CliErrorReporter.ReportError(ErrorCode.InvalidArgument, ex.Message);
            return Program.ExitArgumentError;
        }
        catch (Exception ex) when (ex is InvalidOperationException or IOException or InvalidDataException or UnauthorizedAccessException or TimeoutException or JsonException or Trackdub.Infrastructure.Persistence.Sqlite.ProjectDatabaseException)
        {
            CliErrorReporter.ReportError(ErrorCode.StageFailed, ex.Message);
            return Program.ExitPipelineFailure;
        }
    }

    internal static async Task<int> PreviewFaceAsync(TrackdubSessionFactory factory, string projectPath,
        FacePreviewRequest request, TextWriter output, CancellationToken token)
    {
        if (!TryVisualMapRoot(projectPath, out string root, out int exitCode)) return exitCode;
        try
        {
            await using var session = factory.CreateSession(root);
            var result = await session.DetectReviewedFrameFacesAsync(request, token).ConfigureAwait(false);
            await output.WriteLineAsync(JsonSerializer.Serialize(result, CliJsonOptions.Default)).ConfigureAwait(false);
            return Program.ExitSuccess;
        }
        catch (ProjectLockedException ex)
        {
            CliErrorReporter.ReportError(ErrorCode.ProjectLocked, CliProjectLock.DescribeProjectLocked(ex));
            return Program.ExitPipelineFailure;
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException)
        {
            CliErrorReporter.ReportError(ErrorCode.InvalidArgument, ex.Message);
            return Program.ExitArgumentError;
        }
        catch (Exception ex) when (ex is InvalidOperationException or IOException or InvalidDataException or UnauthorizedAccessException or TimeoutException or JsonException or Trackdub.Infrastructure.Persistence.Sqlite.ProjectDatabaseException)
        {
            CliErrorReporter.ReportError(ErrorCode.StageFailed, ex.Message);
            return Program.ExitPipelineFailure;
        }
    }

    internal static Task<int> RescueBlindOverlapAsync(TrackdubSessionFactory factory, string projectPath,
        BlindOverlapRequest request, TextWriter output, CancellationToken token) =>
        RunExplicitOverlapAsync(factory, projectPath, (session, ct) => session.RescueBlindOverlapAsync(request, ct), output, token);

    internal static Task<int> RescueEnrolledOverlapAsync(TrackdubSessionFactory factory, string projectPath,
        EnrolledOverlapRequest request, TextWriter output, CancellationToken token) =>
        RunExplicitOverlapAsync(factory, projectPath, (session, ct) => session.RescueEnrolledOverlapAsync(request, ct), output, token);

    private static async Task<int> RunExplicitOverlapAsync(TrackdubSessionFactory factory, string projectPath,
        Func<TrackdubSession, CancellationToken, Task<OverlapRescueStageResult>> run, TextWriter output, CancellationToken token)
    {
        if (!TryVisualMapRoot(projectPath, out string root, out int exitCode)) return exitCode;
        try
        {
            await using var session = factory.CreateSession(root);
            var result = await run(session, token).ConfigureAwait(false);
            await output.WriteLineAsync(JsonSerializer.Serialize(result, CliJsonOptions.Default)).ConfigureAwait(false);
            return result.StageRun.Status == Trackdub.Domain.StageRunStatus.Completed ? Program.ExitSuccess : Program.ExitPipelineFailure;
        }
        catch (ProjectLockedException ex)
        {
            CliErrorReporter.ReportError(ErrorCode.ProjectLocked, CliProjectLock.DescribeProjectLocked(ex));
            return Program.ExitPipelineFailure;
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException)
        {
            CliErrorReporter.ReportError(ErrorCode.InvalidArgument, ex.Message);
            return Program.ExitArgumentError;
        }
        catch (Exception ex) when (ex is InvalidOperationException or IOException or InvalidDataException or UnauthorizedAccessException or TimeoutException or Trackdub.Infrastructure.Persistence.Sqlite.ProjectDatabaseException)
        {
            CliErrorReporter.ReportError(ErrorCode.StageFailed, ex.Message);
            return Program.ExitPipelineFailure;
        }
    }

    internal static async Task<int> SeparateRegionAsync(TrackdubSessionFactory factory, string projectPath,
        RegionalSeparationRequest request, string? anchorPath, TextWriter output, CancellationToken token)
    {
        if (!TryVisualMapRoot(projectPath, out string root, out int exitCode)) return exitCode;
        try
        {
            if (anchorPath is not null)
            {
                try
                {
                    await using var stream = File.OpenRead(Path.GetFullPath(anchorPath));
                    if (stream.Length > 1024 * 1024)
                        throw new ArgumentException("Anchor evidence JSON exceeds 1 MiB.");
                    var evidence = await JsonSerializer.DeserializeAsync<Trackdub.Application.SemanticPrompts.SemanticAnchorAudioClockEvidence>(
                        stream, CliJsonOptions.Default, token).ConfigureAwait(false)
                        ?? throw new ArgumentException("Anchor evidence is missing.");
                    if (evidence.Turns is null || evidence.SpeechRegions is null ||
                        evidence.Turns.Any(static turn => turn is null) ||
                        evidence.SpeechRegions.Any(static region => region is null))
                        throw new ArgumentException("Anchor evidence contains a null diarization turn or speech region.");
                    request = request with { AnchorEvidence = evidence };
                }
                catch (Exception ex) when (ex is ArgumentException or IOException or UnauthorizedAccessException or JsonException)
                {
                    CliErrorReporter.ReportError(ErrorCode.InvalidArgument, ex.Message);
                    return Program.ExitArgumentError;
                }
            }

            await using var session = factory.CreateSession(root);
            var result = await session.SeparateReviewedRegionAsync(request, cancellationToken: token).ConfigureAwait(false);
            await output.WriteLineAsync(JsonSerializer.Serialize(result, CliJsonOptions.Default)).ConfigureAwait(false);
            return Program.ExitSuccess;
        }
        catch (ProjectLockedException ex)
        {
            CliErrorReporter.ReportError(ErrorCode.ProjectLocked, CliProjectLock.DescribeProjectLocked(ex));
            return Program.ExitPipelineFailure;
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException or JsonException)
        {
            CliErrorReporter.ReportError(ErrorCode.InvalidArgument, ex.Message);
            return Program.ExitArgumentError;
        }
        catch (Exception ex) when (ex is InvalidOperationException or IOException or InvalidDataException or UnauthorizedAccessException or TimeoutException or Trackdub.Infrastructure.Persistence.Sqlite.ProjectDatabaseException)
        {
            CliErrorReporter.ReportError(ErrorCode.StageFailed, ex.Message);
            return Program.ExitPipelineFailure;
        }
    }

    internal static async Task<int> PreviewSemanticPromptAsync(TrackdubSessionFactory factory, string projectPath,
        Guid revision, Guid speaker, Guid track, long start, long end, long framePts, TextWriter output, CancellationToken token)
    {
        if (!TryVisualMapRoot(projectPath, out string root, out int exitCode)) return exitCode;
        try
        {
            await using var session = factory.CreateSession(root);
            var region = new Trackdub.Domain.VisualTracking.VisualInterval(start, end);
            await using var result = await session.StageCurrentNativeSemanticPromptAsync(revision, speaker, track,
                region, framePts, region, token).ConfigureAwait(false);
            // Do not return ephemeral paths or advertise an export-ready whole-file prompt.
            await output.WriteLineAsync(JsonSerializer.Serialize(new
            {
                operation = "semantic-prompt-preview",
                separationRun = false,
                revision,
                speaker,
                track,
                region,
                result.Inputs,
                text = result.Prompt.Text,
                maskFrameCount = result.Prompt.Video?.Frames.Count() ?? 0,
                temporalAnchors = result.Prompt.Temporal is not null,
                result.FallbackReasons,
                target = result.Target?.Description
            }, CliJsonOptions.Default)).ConfigureAwait(false);
            return Program.ExitSuccess;
        }
        catch (ProjectLockedException ex)
        {
            CliErrorReporter.ReportError(ErrorCode.ProjectLocked, CliProjectLock.DescribeProjectLocked(ex));
            return Program.ExitPipelineFailure;
        }
        catch (Exception ex) when (ex is InvalidOperationException or ArgumentException or NotSupportedException)
        {
            CliErrorReporter.ReportError(ErrorCode.InvalidArgument, ex.Message);
            return Program.ExitArgumentError;
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or JsonException or UnauthorizedAccessException or TimeoutException)
        {
            CliErrorReporter.ReportError(ErrorCode.StageFailed, "Exact source decode or semantic preview could not be verified.");
            return Program.ExitPipelineFailure;
        }
    }

    internal static async Task<int> ShowVisualMapAsync(
        TrackdubSessionFactory factory, string projectPath, bool json, TextWriter output, CancellationToken token)
    {
        if (!TryVisualMapRoot(projectPath, out string root, out int exitCode))
        {
            return exitCode;
        }

        await using var session = factory.CreateSession(root);
        var state = await session.Workspace.Project.OpenAsync(token).ConfigureAwait(false);
        var project = state.ProjectState;
        Trackdub.Domain.VisualTracking.VisualMapRevision? revision = null;
        if (project.MediaAsset is { } media && state.VisualMapRevisionId is Guid revisionId)
        {
            try
            {
                revision = await session.VisualMaps.ReadAsync(project.Project.Id, media.Id, revisionId, token)
                    .ConfigureAwait(false) ?? throw new InvalidDataException("Missing revision.");
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or JsonException or ArgumentException)
            {
                CliErrorReporter.ReportValidationError(ErrorCode.StageFailed,
                    "The stored visual map is missing, damaged or incompatible with this project.", "--project");
                return Program.ExitPipelineFailure;
            }
        }

        string summary = revision is null ? "No visual map recorded." :
            $"Revision {revision.Id:D} — {revision.Map.Tracks.Length} tracks, {revision.Map.Bindings.Length} bindings, {revision.Map.Activity.Length} activity spans.";
        string result = json
            ? JsonSerializer.Serialize(new { projectId = project.Project.Id, project.SourceStatus, hasMap = revision is not null, revision },
                CliJsonOptions.Default)
            : $"{summary} Source status: {project.SourceStatus}.";
        await output.WriteLineAsync(result).ConfigureAwait(false);
        return Program.ExitSuccess;
    }

    public static async Task<int> InfoAsync(
        TrackdubSessionFactory factory,
        string projectPath,
        TextWriter output,
        CancellationToken cancellationToken)
    {
        ProjectDetailSnapshot? detail = await TryLoadDetailAsync(factory, projectPath, cancellationToken)
            .ConfigureAwait(false);

        if (detail is null)
        {
            return Program.ExitArgumentError;
        }

        string json = JsonSerializer.Serialize(detail, CliJsonOptions.Default);
        await output.WriteLineAsync(json).ConfigureAwait(false);
        return Program.ExitSuccess;
    }

    internal static async Task<ProjectDetailSnapshot?> TryLoadDetailAsync(
        TrackdubSessionFactory factory,
        string projectPath,
        CancellationToken cancellationToken)
    {
        if (!TryResolveFullPath(projectPath, out string resolvedProjectPath)
            || !ValidateProjectRoot(resolvedProjectPath, out _))
        {
            return null;
        }

        await using TrackdubSession session = factory.CreateSession(resolvedProjectPath);
        TranscriptProjectState state = await session.Workspace.Project
            .OpenAsync(cancellationToken)
            .ConfigureAwait(false);

        return BuildDetail(resolvedProjectPath, state);
    }

    internal static async Task<(int ExitCode, ProjectCreateResult? Result)> TryCreateAsync(
        TrackdubSessionFactory factory,
        string mediaPath,
        string? projectName,
        string? outputDirectory,
        CancellationToken cancellationToken)
    {
        if (!TryResolveFullPath(mediaPath, out string resolvedMediaPath) || !File.Exists(resolvedMediaPath))
        {
            CliErrorReporter.ReportValidationError(
                ErrorCode.MediaNotFound,
                $"Media file not found: {UserPathText.Normalize(mediaPath)}",
                "--media");
            return (Program.ExitArgumentError, null);
        }

        string resolvedOutputDirectory;
        if (UserPathText.NormalizeOptional(outputDirectory) is { } normalizedOutputDirectory)
        {
            if (!TryResolveFullPath(normalizedOutputDirectory, out resolvedOutputDirectory))
            {
                CliErrorReporter.ReportValidationError(
                    ErrorCode.InvalidArgument,
                    $"Output directory is invalid: {normalizedOutputDirectory}",
                    "--output");
                return (Program.ExitArgumentError, null);
            }
        }
        else
        {
            resolvedOutputDirectory = Path.Join(
                Path.GetDirectoryName(resolvedMediaPath) ?? ".",
                Path.GetFileNameWithoutExtension(resolvedMediaPath) + ".trackdub");
        }

        string resolvedProjectName = string.IsNullOrWhiteSpace(projectName)
            ? Path.GetFileNameWithoutExtension(resolvedMediaPath)
            : projectName.Trim();

        Directory.CreateDirectory(resolvedOutputDirectory);

        await using TrackdubSession session = factory.CreateSession(resolvedOutputDirectory);
        TranscriptProjectState state = await session.Workspace
            .CreateMediaSpineAsync(
                new CreateTranscriptProjectRequest(resolvedProjectName, resolvedMediaPath),
                cancellationToken)
            .ConfigureAwait(false);

        var result = new ProjectCreateResult
        {
            ProjectPath = resolvedOutputDirectory,
            ProjectId = state.ProjectState.Project.Id.ToString(),
            ProjectName = resolvedProjectName,
            SourceMediaPath = state.ProjectState.SourceReference?.OriginalPath
                ?? state.ProjectState.MediaAsset?.SourceFilePath
                ?? resolvedMediaPath,
        };

        return (Program.ExitSuccess, result);
    }

    private static bool ValidateProjectRoot(string projectRootPath, out int exitCode)
    {
        exitCode = Program.ExitSuccess;

        if (!Directory.Exists(projectRootPath))
        {
            CliErrorReporter.ReportValidationError(
                ErrorCode.ProjectNotFound,
                $"Project directory not found: {projectRootPath}",
                "--project");
            exitCode = Program.ExitArgumentError;
            return false;
        }

        if (!TrackdubProjectPaths.ContainsDatabase(projectRootPath))
        {
            CliErrorReporter.ReportValidationError(
                ErrorCode.ProjectNotFound,
                $"No valid .trackdub project found in: {projectRootPath}",
                "--project");
            exitCode = Program.ExitArgumentError;
            return false;
        }

        return true;
    }

    private static bool TryResolveFullPath(string? path, out string fullPath)
    {
        string normalized = UserPathText.Normalize(path);
        if (string.IsNullOrWhiteSpace(normalized))
        {
            fullPath = string.Empty;
            return false;
        }

        try
        {
            fullPath = Path.GetFullPath(normalized);
            return true;
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
        {
            fullPath = string.Empty;
            return false;
        }
    }

    private static ProjectSummaryOutput BuildSummary(string projectPath, TranscriptProjectState state) =>
        new()
        {
            ProjectPath = projectPath,
            ProjectId = state.ProjectState.Project.Id.ToString(),
            ProjectName = state.ProjectState.Project.Name,
            SourceMediaPath = state.ProjectState.SourceReference?.OriginalPath
                ?? state.ProjectState.MediaAsset?.SourceFilePath,
            TargetLanguage = state.SelectedTranslationTargetLanguage,
            StageRunCount = state.StageRuns.Count,
        };

    private static ProjectDetailSnapshot BuildDetail(string projectPath, TranscriptProjectState state)
    {
        string? sourceMediaPath = state.ProjectState.SourceReference?.OriginalPath
            ?? state.ProjectState.MediaAsset?.SourceFilePath;

        var artifacts = new List<ProjectArtifactSnapshot>();
        if (!string.IsNullOrWhiteSpace(state.AsrAudioRelativePath))
        {
            artifacts.Add(new ProjectArtifactSnapshot
            {
                Kind = "normalized-audio",
                RelativePath = state.AsrAudioRelativePath,
                Exists = File.Exists(Path.Join(projectPath, state.AsrAudioRelativePath)),
            });
        }

        if (state.CurrentTranscriptRevision is not null)
        {
            artifacts.Add(new ProjectArtifactSnapshot
            {
                Kind = "transcript",
                RelativePath = "transcript",
                Exists = state.TranscriptSegments.Count > 0,
            });
        }

        if (state.CurrentTranslationRevision is not null)
        {
            artifacts.Add(new ProjectArtifactSnapshot
            {
                Kind = "translation",
                RelativePath = "translation",
                Exists = state.TranslatedSegments.Count > 0,
            });
        }

        return new ProjectDetailSnapshot
        {
            VisualMapRevisionId = state.VisualMapRevisionId,
            ProjectPath = projectPath,
            ProjectId = state.ProjectState.Project.Id.ToString(),
            ProjectName = state.ProjectState.Project.Name,
            SourceMediaPath = sourceMediaPath,
            TargetLanguage = state.SelectedTranslationTargetLanguage,
            Artifacts = artifacts,
            StageRuns = state.StageRuns
                .Select(run => new ProjectStageRunSnapshot
                {
                    Stage = run.StageName,
                    Status = run.Status.ToString(),
                    StartedAtUtc = run.StartedAtUtc,
                    CompletedAtUtc = run.CompletedAtUtc,
                    ReasonCode = run.FailureReason,
                })
                .OrderByDescending(run => run.CompletedAtUtc ?? run.StartedAtUtc)
                .ToList(),
        };
    }

    internal sealed record ProjectCreateResult
    {
        public string? ProjectPath { get; init; }
        public string? ProjectId { get; init; }
        public string? ProjectName { get; init; }
        public string? SourceMediaPath { get; init; }
    }

    internal sealed record ProjectDetailSnapshot
    {
        public Guid? VisualMapRevisionId { get; init; }
        public string? ProjectPath { get; init; }
        public string? ProjectId { get; init; }
        public string? ProjectName { get; init; }
        public string? SourceMediaPath { get; init; }
        public string? TargetLanguage { get; init; }
        public IReadOnlyList<ProjectArtifactSnapshot>? Artifacts { get; init; }
        public IReadOnlyList<ProjectStageRunSnapshot>? StageRuns { get; init; }
    }

    internal sealed record ProjectArtifactSnapshot
    {
        public string? Kind { get; init; }
        public string? RelativePath { get; init; }
        public bool Exists { get; init; }
    }

    internal sealed record ProjectStageRunSnapshot
    {
        public string? Stage { get; init; }
        public string? Status { get; init; }
        public DateTimeOffset StartedAtUtc { get; init; }
        public DateTimeOffset? CompletedAtUtc { get; init; }
        public string? ReasonCode { get; init; }
    }

    private sealed class ProjectCreateOutput
    {
        public string? ProjectPath { get; init; }
        public string? ProjectId { get; init; }
        public string? SourceMediaPath { get; init; }
    }

    private sealed class ProjectSummaryOutput
    {
        public string? ProjectPath { get; init; }
        public string? ProjectId { get; init; }
        public string? ProjectName { get; init; }
        public string? SourceMediaPath { get; init; }
        public string? TargetLanguage { get; init; }
        public int StageRunCount { get; init; }
    }
}
