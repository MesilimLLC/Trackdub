using System.Security.Cryptography;
using Microsoft.Extensions.DependencyInjection;
using Trackdub.Application.Projects;
using Trackdub.Application.Transcripts;
using Trackdub.Contracts;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.Media;
using Trackdub.Domain;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Sdk;

public sealed record FacePreviewRequest(Guid RevisionId, long FramePts, string ModelAlias);
public sealed record FacePreviewResult(FacePreviewRequest Request, string MapSha256, string FrameSha256, SourceFaceCandidates Candidates)
{
    public string ExecutionProvider => "cpu";
}

public sealed partial class TrackdubSession
{
    /// <summary>Returns candidate boxes from one exact original frame. Does not modify a visual map or establish identity.</summary>
    public async Task<FacePreviewResult> DetectReviewedFrameFacesAsync(FacePreviewRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentException.ThrowIfNullOrWhiteSpace(request.ModelAlias);
        if (request.RevisionId == Guid.Empty || request.FramePts < 0) throw new ArgumentException("Select a map revision and valid original frame PTS.");
        // Face candidate analysis is a dedicated fixed-CPU implementation, not a pipeline
        // runtime stage. Honor an explicitly required SDK/CLI global CPU pin; refuse other hard pins.
        var settings = await Services.GetRequiredService<IStudioSettingsService>().LoadAsync(cancellationToken).ConfigureAwait(false);
        if (settings.RequirePreferredExecutionProviders &&
            ((settings.PreferredExecutionProvider is { } preferred && preferred != ExecutionProviderKind.Cpu) ||
             settings.HardwareOverrides?.Values.Any(provider => provider != ExecutionProviderKind.Cpu) == true))
            throw new NotSupportedException("Face preview is CPU-only and cannot honor a required non-CPU execution provider.");
        using var projectLock = ProjectLock.Acquire(ProjectRootPath);
        var (_, media, revision) = await ReadReviewedSourceAsync(request.RevisionId, cancellationToken).ConfigureAwait(false);
        var source = revision.Map.Source;
        var frame = await Services.GetRequiredService<IExactSourceFrameDecoder>().DecodeFrameAsync(media.SourceFilePath, source, request.FramePts, cancellationToken).ConfigureAwait(false);
        string frameHash = Convert.ToHexString(SHA256.HashData(frame.Pixels));
        var candidates = await Services.GetRequiredService<ISourceFaceCandidateDetector>().DetectAsync(source, OneFrame(frame), request.ModelAlias, cancellationToken).ConfigureAwait(false);
        if (await VisualMaps.GetCurrentIdAsync(source.ProjectId, source.MediaAssetId, cancellationToken).ConfigureAwait(false) != revision.Id ||
            candidates.Source != source || candidates.Frames.Length != 1 || candidates.Frames[0].Pts != request.FramePts ||
            !SameRegionalHash(frameHash, Convert.ToHexString(SHA256.HashData(frame.Pixels))))
            throw new InvalidDataException("Source-frame evidence changed during face preview.");
        await using var original = File.OpenRead(media.SourceFilePath);
        if (!SameRegionalHash(source.Sha256, Convert.ToHexString(await SHA256.HashDataAsync(original, cancellationToken).ConfigureAwait(false))))
            throw new InvalidDataException("Original source changed during face preview.");
        return new(request, RecordHash(revision), frameHash, candidates);
    }

    private static async IAsyncEnumerable<SourceRgbaFrame> OneFrame(SourceRgbaFrame frame)
    {
        yield return await Task.FromResult(frame).ConfigureAwait(false);
    }

    // Caller holds the project lock. Never trust timestamps or lengths in lieu of the original source hash.
    private async Task<(TranscriptProjectState State, MediaAsset Media, VisualMapRevision Revision)> ReadReviewedSourceAsync(Guid revisionId, CancellationToken token)
    {
        var state = await Workspace.Project.OpenAsync(token).ConfigureAwait(false);
        var project = state.ProjectState;
        if (project.SourceStatus != SourceMediaStatus.Available || project.MediaAsset is not { } media ||
            !media.HasVideo || state.VisualMapRevisionId != revisionId)
            throw new InvalidOperationException("The source or visual map changed. Reload before preview.");
        var fingerprints = Services.GetRequiredService<IFileFingerprintService>();
        fingerprints.Invalidate(media.SourceFilePath);
        var fingerprint = await fingerprints.ComputeAsync(media.SourceFilePath, token).ConfigureAwait(false);
        if (!SameRegionalHash(media.FingerprintSha256, fingerprint.Sha256) || fingerprint.SizeBytes != media.SourceSizeBytes)
            throw new InvalidDataException("Original source bytes changed after ingest.");
        var revision = await VisualMaps.ReadAsync(media.ProjectId, media.Id, revisionId, token).ConfigureAwait(false)
            ?? throw new InvalidOperationException("Missing visual map revision.");
        var source = revision.Map.Source;
        if (source.ProjectId != media.ProjectId || source.MediaAssetId != media.Id || !SameRegionalHash(media.FingerprintSha256, source.Sha256))
            throw new InvalidDataException("Reviewed source does not match project media.");
        return (state, media, revision);
    }
}
