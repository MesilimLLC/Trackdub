using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.Media;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.Transcript;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.Transcripts;

/// <summary>Explicit audio-conditioned rescue. A visual association is supporting evidence only.</summary>
public sealed class EnrolledOverlapRescue(
    IVisualMapRepository maps, IArtifactStore store, IAudioClipExtractor clips,
    IFileFingerprintService fingerprints, OverlapRescueStageHandler stage,
    OverlapRescueCandidateTranscriptionService transcription)
{
    public async Task<OverlapRescueStageResult> RunAsync(TranscriptProjectState state, OverlapRegion region,
        Guid speakerId, string modelAlias, CancellationToken cancellationToken,
        string? requiredModelId = null, string? preferredVariantAlias = null, bool transcribeCandidates = true, ExecutionProviderKind? preferredProvider = null, bool requirePreferredProvider = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelAlias);
        MediaAsset asset = TranscriptWorkflowUtilities.GetRequiredMediaAsset(state);
        if (asset.ProjectId != state.ProjectState.Project.Id || speakerId == Guid.Empty ||
            !state.Speakers.Any(s => s.Id == speakerId && s.ProjectId == asset.ProjectId) ||
            !(0 <= region.StartSeconds && region.StartSeconds < region.EndSeconds && region.EndSeconds <= asset.DurationSeconds) ||
            region.Targets is not null)
        {
            throw new ArgumentException("Expected a project speaker and an untargeted source interval.");
        }

        ProjectArtifact audio = requiredModelId is not null
            ? ExplicitOverlapEvidence.ResolveOriginalMix(state, asset, region.StartSeconds, region.EndSeconds)
            : TranscriptWorkflowUtilities.ResolveAsrAudioArtifact(state.ProjectState.Artifacts, state.StageRuns)
                ?? throw new InvalidOperationException("Source audio is unavailable.");
        if (audio.MediaAssetId != asset.Id || audio.ProjectId != asset.ProjectId)
        {
            throw new InvalidOperationException("Enrollment and rescue must use the same media.");
        }

        var turn = SelectEnrollment(state.SpeakerTurns, state.TranscriptSegments, asset.ProjectId, speakerId,
            region, asset.DurationSeconds) ?? throw new InvalidOperationException("No independent clean enrollment turn.");
        Guid? track = null;
        if (state.VisualMapRevisionId is Guid revisionId)
        {
            var revision = await maps.ReadAsync(asset.ProjectId, asset.Id, revisionId, cancellationToken).ConfigureAwait(false);
            if (revision?.Id != revisionId || revision.Map.Source.ProjectId != asset.ProjectId ||
                revision.Map.Source.MediaAssetId != asset.Id ||
                !string.Equals(revision.Map.Source.Sha256, asset.FingerprintSha256, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException("Visual evidence does not match the source.");
            }

            track = ConfirmedTrack(revision.Map, speakerId, region);
        }

        string directory = Directory.CreateTempSubdirectory("trackdub-enrollment-").FullName;
        try
        {
            string path = Path.Join(directory, "reference.wav");
            double enrollmentEnd = Math.Min(turn.StartSeconds + 6, turn.EndSeconds);
            if (requiredModelId is not null)
            {
                _ = ExplicitOverlapEvidence.ResolveOriginalMix(state, asset, turn.StartSeconds, enrollmentEnd);
                await ExplicitOverlapEvidence.VerifyAsync(asset, audio, store, fingerprints, cancellationToken).ConfigureAwait(false);
            }
            var clip = await clips.ExtractAsync(store.GetPath(audio.RelativePath), turn.StartSeconds,
                enrollmentEnd, path, cancellationToken).ConfigureAwait(false);
            if (requiredModelId is not null)
            {
                ExplicitOverlapEvidence.VerifyClip(audio, clip, turn.StartSeconds, enrollmentEnd);
                await ExplicitOverlapEvidence.VerifyAsync(asset, audio, store, fingerprints, cancellationToken).ConfigureAwait(false);
            }
            if (clip.DurationSeconds < 3)
            {
                throw new InvalidOperationException("Enrollment audio is too short.");
            }

            var digest = await fingerprints.ComputeAsync(path, cancellationToken).ConfigureAwait(false);
            var target = new OverlapRescueTarget(speakerId, path, track) { EnrollmentAudioSha256 = digest.Sha256 };
            var planned = region with { RequestedSourceCount = 1, Targets = [target] };
            var result = await stage.HandleAsync(new OverlapRescueStageRequest(asset.ProjectId, asset, audio,
                [planned], state.ProjectState.Artifacts, modelAlias, preferredProvider, requirePreferredProvider,
                PreferredModelVariantAlias: preferredVariantAlias, RequiredModelId: requiredModelId), null, cancellationToken).ConfigureAwait(false);
            if (transcribeCandidates)
                await transcription.TranscribeCandidatesAsync(state, result, null, cancellationToken).ConfigureAwait(false);
            return result;
        }
        finally
        {
            OverlapRescueTempDirectories.DeleteIfExists(directory);
        }
    }

    internal static SpeakerTurn? SelectEnrollment(IReadOnlyList<SpeakerTurn> turns,
        IReadOnlyList<TranscriptSegment> segments, Guid project, Guid speaker, OverlapRegion region, double duration) =>
        turns.Where(t => t.ProjectId == project && t.SpeakerId == speaker && !t.HasOverlap &&
                t.Confidence is >= 0.8 and <= 1 && t.StartSeconds >= 0 && t.EndSeconds <= duration &&
                t.EndSeconds - t.StartSeconds >= 3 &&
                (t.EndSeconds <= region.StartSeconds || t.StartSeconds >= region.EndSeconds))
            .OrderByDescending(t => t.Confidence).ThenByDescending(t => t.EndSeconds - t.StartSeconds)
            .ThenBy(t => t.StartSeconds).ThenBy(t => t.Id)
            .FirstOrDefault(t => !turns.Any(other => other.ProjectId == project &&
                (other.HasOverlap || other.SpeakerId != speaker) &&
                other.StartSeconds < t.EndSeconds && t.StartSeconds < other.EndSeconds) &&
                !segments.Any(s => s.SpeakerId != speaker && s.StartSeconds < t.EndSeconds &&
                    t.StartSeconds < s.EndSeconds));

    internal static Guid? ConfirmedTrack(VisualMap map, Guid speaker, OverlapRegion region)
    {
        map.Validate();
        var source = map.Source;
        double Seconds(long pts) => (double)(pts - source.OriginPts) * source.TimeBaseNumerator / source.TimeBaseDenominator;
        bool Covers(VisualInterval range) => Seconds(range.Start) <= region.StartSeconds && Seconds(range.End) >= region.EndSeconds;
        bool Intersects(VisualInterval range) => Seconds(range.Start) < region.EndSeconds && Seconds(range.End) > region.StartSeconds;
        var bindings = map.Bindings.Where(b => b.SpeakerId == speaker && b.Status == BindingStatus.Confirmed &&
            Intersects(b.Range)).ToArray();
        if (bindings.Length != 1 || !Covers(bindings[0].Range))
        {
            return null;
        }

        Guid track = bindings[0].TrackId;
        var active = map.Activity.Where(a => (a.SpeakerId == speaker || a.TrackId == track) && Intersects(a.Range)).ToArray();
        return active.Length == 1 && active[0].Status == ActivityStatus.Visible && active[0].SpeakerId == speaker &&
            active[0].TrackId == track && Covers(active[0].Range) ? track : null;
    }
}
