using System.Buffers.Binary;
using System.Security.Cryptography;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.VisualTracking;

/// <summary>Caller-verified, source-aligned mono 16 kHz float PCM for a clean diarized turn.</summary>
public sealed record SpeakerEnrollment(VisualSourceKey Source, Guid RevisionId, SourceSpeakerActivity Turn,
    double Confidence, ReadOnlyMemory<float> Samples, string PcmSha256);

public sealed record SynchronyReview(Guid RevisionId, SpeakerVisualProposal? Proposal, string Outcome,
    SpeechMatch? Match = null, TrackedMouthCropBatch? Conditioning = null);

/// <summary>Additional veto on an independent proposal. No map writes or automatic identity decisions.</summary>
public sealed class SpeakerSynchronyReview(ITrackedMouthCropProvider crops)
{
    private const int SamplesPerFrame = 640;

    public async Task<SynchronyReview> ReviewAsync(VisualMapRevision revision, VisualFrameGridPlan plan,
        SpeakerEnrollment enrollment, IReadOnlyList<SourceSpeakerActivity> activity,
        IReadOnlyList<TrackSpeakingEvidence> speaking, IAsyncEnumerable<SourceRgbaFrame> frames,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(revision);
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(enrollment);
        ArgumentNullException.ThrowIfNull(activity);
        ArgumentNullException.ThrowIfNull(speaking);
        ArgumentNullException.ThrowIfNull(frames);
        cancellationToken.ThrowIfCancellationRequested();
        var map = revision.Map;
        map.Validate();
        var turn = enrollment.Turn;
        if (revision.Id == Guid.Empty || revision.Id != enrollment.RevisionId || map.Source != enrollment.Source ||
            turn.Range != plan.Range || plan.FrameRate != 25 || !activity.Contains(turn))
        {
            throw new ArgumentException("Expected a matching revision, source and complete 25 Hz enrollment turn.");
        }

        var shot = map.Shots.SingleOrDefault(s => s.Id == plan.ShotId)
            ?? throw new ArgumentException($"Shot {plan.ShotId} was not found in the visual map.", nameof(plan));
        plan.Validate(map.Source, shot);
        if (plan.Cells.Length is < 75 or > 2500 || enrollment.Confidence is not (>= .8 and <= 1) ||
            activity.Any(a => a.Range.Intersects(turn.Range) && (a.HasOverlap || a.SpeakerId != turn.SpeakerId)))
        {
            return new(revision.Id, null, "NoCleanEnrollment");
        }

        var proposals = SpeakerVisualAssociationProposer.Propose(map, enrollment.Source, activity, speaking,
            plan.Range.End - plan.Range.Start, .8, .8);
        var candidate = proposals.Proposals.SingleOrDefault(p =>
            p.Binding.SpeakerId == turn.SpeakerId && p.Binding.Range.Contains(plan.Range));
        if (candidate is null)
        {
            return new(revision.Id, null, "NoIndependentProposal");
        }

        var envelope = Measure(enrollment, plan.Cells.Length);
        var trackId = candidate.Binding.TrackId;
        var batch = await crops.ExtractMappedAsync(map, trackId, plan, frames, cancellationToken).ConfigureAwait(false);
        cancellationToken.ThrowIfCancellationRequested();
        if (string.IsNullOrWhiteSpace(batch.ProducerVersion) || batch.Source != map.Source || batch.TrackId != trackId || batch.Mapping != plan ||
            batch.Frames.Length != plan.Cells.Length)
        {
            throw new InvalidDataException("Mouth conditioning does not belong to the requested source grid.");
        }

        double[] aperture = new double[batch.Frames.Length];
        for (int i = 0; i < aperture.Length; i++)
        {
            var crop = batch.Frames[i];
            var cell = plan.Cells[i];
            if (crop.Range != cell.TargetRange || crop.SourceObservationPts != cell.SourcePts)
            {
                throw new InvalidDataException("Mouth evidence is shifted.");
            }
            if (cell.SourcePts is null || crop.Status != TrackedMouthCropStatus.Ready ||
                crop.Pixels is not { Length: 96 * 96 } || crop.Aperture is not double value)
            {
                return new(revision.Id, null, "ConditioningGap");
            }
            aperture[i] = value;
        }

        var match = SpeechSynchrony.CheckIsolatedTurn([new(trackId.ToString(), 0, aperture)], envelope);
        if (match.ProposedTrack is null)
        {
            return new(revision.Id, null, match.Outcome, match);
        }

        // Never extend the reviewed interval to unmeasured portions of a longer proposal.
        var binding = candidate.Binding;
        var evidence = binding.AssociationEvidence!;
        var duration = plan.Range.End - plan.Range.Start;
        var audioHashes = AddDistinct(evidence.AudioEvidenceSha256, enrollment.PcmSha256);
        var visualHashes = AddDistinct(evidence.VisualEvidenceSha256, plan.OriginalPtsSha256);
        var reviewed = candidate with
        {
            SupportPts = duration,
            AudioEvidenceSha256 = audioHashes,
            VisualEvidenceSha256 = visualHashes,
            Binding = binding with
            {
                Range = plan.Range,
                AssociationEvidence = evidence with
                {
                    SupportPts = duration,
                    AudioEvidenceSha256 = audioHashes,
                    VisualEvidenceSha256 = visualHashes,
                    VisualProducerVersions = AddDistinct(evidence.VisualProducerVersions, batch.ProducerVersion),
                    PolicyVersion = evidence.PolicyVersion + ";isolated-synchrony-v1"
                }
            }
        };
        return new(revision.Id, reviewed, match.Outcome, match, batch);
    }

    private static System.Collections.Immutable.ImmutableArray<string> AddDistinct(
        System.Collections.Immutable.ImmutableArray<string> items, string value) =>
        items.Contains(value, StringComparer.Ordinal) ? items : items.Add(value);

    private static SpeechEnvelope Measure(SpeakerEnrollment enrollment, int count)
    {
        if (enrollment.Samples.Length != count * SamplesPerFrame)
        {
            throw new ArgumentException("Enrollment length does not match the source grid.");
        }
        var samples = enrollment.Samples.ToArray();
        if (samples.Any(s => !float.IsFinite(s)))
        {
            throw new ArgumentException("Incomplete or invalid enrollment PCM.");
        }

        byte[] pcm = new byte[samples.Length * sizeof(float)];
        for (int i = 0; i < samples.Length; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(pcm.AsSpan(i * sizeof(float)), samples[i]);
        }
        if (Convert.ToHexStringLower(SHA256.HashData(pcm)) != enrollment.PcmSha256)
        {
            throw new InvalidDataException("Enrollment bytes do not match the supplied PCM fingerprint.");
        }

        double[] rms = new double[count];
        for (int i = 0; i < count; i++)
        {
            double energy = 0;
            foreach (double sample in samples.AsSpan(i * SamplesPerFrame, SamplesPerFrame))
            {
                energy += sample * sample;
            }
            rms[i] = Math.Sqrt(energy / SamplesPerFrame);
        }
        return new(enrollment.Turn.SpeakerId.ToString(), rms);
    }
}
