using System.Buffers.Binary;
using System.Collections.Immutable;
using System.Security.Cryptography;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.SemanticPrompts;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.SemanticPrompts;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.SemanticPrompts;

/// <summary>Evidence for one explicit semantic proposal attempt. Keep the verified mask lease alive
/// until SAM-Audio has finished consuming the prompt. Reasons are bounded diagnostic codes.</summary>
public sealed class NativeSemanticSamPromptLease : IAsyncDisposable
{
    private readonly SemanticSamPromptLease lease;
    internal NativeSemanticSamPromptLease(SemanticSamPromptLease lease, ImmutableArray<string> reasons,
        SemanticScenePromptPlan? plan, SemanticTargetDescription? target)
    {
        this.lease = lease;
        FallbackReasons = reasons;
        ScenePlan = plan;
        Target = target;
    }
    public StemSeparationPrompt Prompt => lease.Prompt;
    public IReadOnlyList<StagedVisualConditioningFrame> Frames => lease.Frames;
    public ImmutableArray<string> FallbackReasons { get; }
    public SemanticScenePromptPlan? ScenePlan { get; }
    public SemanticTargetDescription? Target { get; }
    public ValueTask DisposeAsync() => lease.DisposeAsync();
}

/// <summary>Explicit optional native CED and Florence handoff. Neither model supplies identity,
/// activity, negative anchors or permission to repair lips. No downloads or default pipeline route.</summary>
public sealed class NativeSemanticSamPromptService(
    IAudioEventTagger audioEvents, IVisualSemanticAnalyzer visualSemantics, SemanticSamPromptService handoff)
{
    private const int MaxPixels = 4096 * 4096;

    public async Task<NativeSemanticSamPromptLease> StageAsync(VisualMapRevision revision,
        Guid reviewedTrackId, VisualConditioningStagingRequest request, SourceRgbaFrame frame,
        string frameSha256, VisualInterval derivativeRange, ReadOnlyMemory<float> normalizedMono16Khz,
        string derivativeSha256, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        VisualTrack track = ValidateReview(revision, reviewedTrackId, request, frame, derivativeRange);
        // Snapshot and independently verify both exact inputs before any model invocation.
        byte[] pixels = SnapshotFrame(frame, frameSha256, request.Source);
        var stableFrame = frame with { Pixels = pixels };
        float[] samples = SnapshotAudio(request.Source, derivativeRange, normalizedMono16Khz, derivativeSha256, cancellationToken);
        var reasons = ImmutableArray.CreateBuilder<string>();

        AudioEventTaggingEvidence? audio = await TagAsync(request.Source.Sha256, samples, derivativeSha256,
            reasons, cancellationToken).ConfigureAwait(false);
        VisualSemanticEvidence? visual = await DetectAsync(request.Source, stableFrame, frameSha256,
            reasons, cancellationToken).ConfigureAwait(false);
        if (!SameHash(Convert.ToHexString(SHA256.HashData(pixels)), frameSha256))
            throw new InvalidDataException("The visual model modified the caller-owned frame snapshot.");
        if (visual is null)
            return await GenericAsync(handoff, reviewedTrackId, request, reasons.ToImmutable(), null, cancellationToken).ConfigureAwait(false);
        if (visual.Source != request.Source || visual.SourcePts != frame.Pts ||
            !SameHash(visual.FrameSha256, frameSha256) || visual.FrameWidth != frame.Width || visual.FrameHeight != frame.Height)
            throw new InvalidDataException("Florence object evidence does not match the verified decoded frame.");

        var plan = audio is null ? SemanticPromptPlanner.Plan(request.Source.Sha256, null, visual)
            : handoff.PlanFromAudioEvents(audio, derivativeRange, derivativeSha256, visual);
        SemanticPersonSeed[] matching = UniqueProposal(revision.Map, track, reviewedTrackId, plan, frame.Pts);
        if (matching.Length != 1)
        {
            reasons.Add("no-unique-person-proposal-for-reviewed-observation");
            return await GenericAsync(handoff, reviewedTrackId, request, reasons.ToImmutable(), plan, cancellationToken).ConfigureAwait(false);
        }
        // Without CED evidence captioning cannot contribute a reviewed target; skip the redundant inference.
        if (audio is null)
            return await GenericAsync(handoff, reviewedTrackId, request, reasons.ToImmutable(), plan, cancellationToken).ConfigureAwait(false);

        var selected = matching[0];
        SemanticTargetCaption? crop = await CaptionAsync(selected, stableFrame, reasons, cancellationToken).ConfigureAwait(false);
        // The contract for native captioning is floor/ceil selected box from the same RGBA pixel snapshot.
        if (!SameHash(Convert.ToHexString(SHA256.HashData(pixels)), frameSha256))
            throw new InvalidDataException("The visual captioner modified the caller-owned frame snapshot.");
        if (crop is not null && (crop.Seed != selected || !SameHash(crop.CropSha256, CropHash(selected, stableFrame))))
            throw new InvalidDataException("Florence caption evidence is not bound to the exact selected crop.");
        if (crop is null)
            return await GenericAsync(handoff, reviewedTrackId, request, reasons.ToImmutable(), plan, cancellationToken).ConfigureAwait(false);

        var target = handoff.DescribeFromAudioEvents(audio, derivativeRange, derivativeSha256, selected, crop);
        if (target.Description == "speech" || target.AudioSourceRange is not VisualInterval supported ||
            !supported.Contains(request.Range))
        {
            reasons.Add("no-aligned-positive-speech-support-for-entire-region");
            return await GenericAsync(handoff, reviewedTrackId, request, reasons.ToImmutable(), plan, cancellationToken).ConfigureAwait(false);
        }

        // CED is coarse generic speech support, not a speaker clock. No temporal anchor is
        // supplied; StageReviewedWithAnchorsAsync remains separate for independently verified VAD/diarization.
        var staged = await handoff.StageReviewedAsync(target, reviewedTrackId, request, cancellationToken).ConfigureAwait(false);
        return new(staged, reasons.ToImmutable(), plan, target);
    }

    private static VisualTrack ValidateReview(VisualMapRevision revision, Guid reviewedTrackId,
        VisualConditioningStagingRequest request, SourceRgbaFrame frame, VisualInterval derivativeRange)
    {
        ArgumentNullException.ThrowIfNull(revision);
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(frame);
        revision.Map.Validate();
        if (revision.Id != request.RevisionId || revision.Map.Source != request.Source ||
            request.RegionAudioOriginPts != request.Range.Start || request.Kind != VisualConditioningKind.SegmentationMasks ||
            request.SpeakerId == Guid.Empty || reviewedTrackId == Guid.Empty ||
            !request.Range.Contains(new VisualInterval(frame.Pts, checked(frame.Pts + 1))) ||
            !derivativeRange.Contains(request.Range))
            throw new ArgumentException("Semantic request does not match the exact reviewed source, target and derivative.");
        var map = revision.Map;
        var track = map.Tracks.SingleOrDefault(t => t.Id == reviewedTrackId)
            ?? throw new ArgumentException("Reviewed visual target is unavailable.");
        if (!VisualConditioningResolver.Covers(map.Bindings
            .Where(b => b.SpeakerId == request.SpeakerId && b.TrackId == reviewedTrackId && b.Status == BindingStatus.Confirmed)
            .Select(b => b.Range), request.Range) ||
            map.Bindings.Any(b => b.Status == BindingStatus.Confirmed && b.Range.Intersects(request.Range) &&
                ((b.TrackId == reviewedTrackId && b.SpeakerId != request.SpeakerId) ||
                 (b.SpeakerId == request.SpeakerId && b.TrackId != reviewedTrackId))))
            throw new ArgumentException("The requested speaker and track are not uniquely confirmed for this range.");
        return track;
    }

    private static byte[] SnapshotFrame(SourceRgbaFrame frame, string frameSha256, VisualSourceKey source)
    {
        if (frame.Width != source.Width || frame.Height != source.Height ||
            source.Rotation != 0 || source.SarNumerator != source.SarDenominator ||
            frame.Width <= 0 || frame.Height <= 0 || (long)frame.Width * frame.Height > MaxPixels ||
            frame.Pixels is null || frame.Pixels.LongLength != (long)frame.Width * frame.Height * 4)
            throw new ArgumentException("Invalid original-source decoded RGBA frame.");
        byte[] pixels = frame.Pixels.ToArray();
        if (!SameHash(Convert.ToHexString(SHA256.HashData(pixels)), frameSha256))
            throw new ArgumentException("The frame hash does not match its decoded RGBA pixels.");
        return pixels;
    }

    private async Task<AudioEventTaggingEvidence?> TagAsync(string sourceSha256, float[] samples,
        string derivativeSha256, ImmutableArray<string>.Builder reasons, CancellationToken cancellationToken)
    {
        AudioEventTaggingEvidence? audio = null;
        try
        {
            audio = await audioEvents.TagAsync(sourceSha256, samples, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (OptionalModelFailure(ex, cancellationToken))
        {
            reasons.Add("ced-unavailable-or-failed");
        }
        if (audio is not null && (!SameHash(audio.SourceSha256, sourceSha256) ||
            !SameHash(audio.AudioInputSha256, derivativeSha256) || audio.TotalSamples != samples.Length))
            throw new InvalidDataException("CED returned evidence for different input bytes or source.");
        return audio;
    }

    private async Task<VisualSemanticEvidence?> DetectAsync(VisualSourceKey source, SourceRgbaFrame frame,
        string frameSha256, ImmutableArray<string>.Builder reasons, CancellationToken cancellationToken)
    {
        try
        {
            return await visualSemantics.DetectObjectsAsync(source, frame, frameSha256, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (OptionalModelFailure(ex, cancellationToken))
        {
            reasons.Add("florence-objects-unavailable-or-failed");
            return null;
        }
    }

    private async Task<SemanticTargetCaption?> CaptionAsync(SemanticPersonSeed selected, SourceRgbaFrame frame,
        ImmutableArray<string>.Builder reasons, CancellationToken cancellationToken)
    {
        try
        {
            return await visualSemantics.CaptionTargetAsync(selected, frame, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (OptionalModelFailure(ex, cancellationToken))
        {
            reasons.Add("florence-crop-unavailable-or-failed");
            return null;
        }
    }

    private static SemanticPersonSeed[] UniqueProposal(VisualMap map, VisualTrack track, Guid reviewedTrackId,
        SemanticScenePromptPlan plan, long pts)
    {
        // A semantic box is only a proposal. It may enrich an existing uniquely reviewed track
        // when a measured observation at this exact PTS is substantially contained by ONE box.
        // Face observations can be smaller than an OD person box; IoU alone would reject them.
        var observation = track.Observations.SingleOrDefault(x => x.Pts == pts);
        return observation is null ? [] :
            plan.PersonSeeds.Where(seed => ContainsReviewedObservation(seed, observation) &&
                !map.Tracks.Where(t => t.Id != reviewedTrackId).SelectMany(t => t.Observations)
                    .Any(other => other.Pts == pts && ContainsReviewedObservation(seed, other))).ToArray();
    }

    private static async Task<NativeSemanticSamPromptLease> GenericAsync(SemanticSamPromptService handoff,
        Guid reviewedTrackId, VisualConditioningStagingRequest request, ImmutableArray<string> fallback,
        SemanticScenePromptPlan? scene, CancellationToken ct)
    {
        var generic = await handoff.StageGenericReviewedAsync(reviewedTrackId, request, ct).ConfigureAwait(false);
        return new(generic, fallback, scene, null);
    }

    private static bool OptionalModelFailure(Exception error, CancellationToken ct)
    {
        // Missing/failed optional models must not manufacture semantic evidence. Preserve cancellation
        // and fatal resource failure. Invalid caller or returned provenance checks run outside this catch.
        return !ct.IsCancellationRequested && error is not (OperationCanceledException or OutOfMemoryException);
    }

    private static bool SameHash(string value, string expected) =>
        value is { Length: 64 } && expected is { Length: 64 } &&
        value.All(char.IsAsciiHexDigit) && expected.All(char.IsAsciiHexDigit) &&
        string.Equals(value, expected, StringComparison.OrdinalIgnoreCase);

    private static float[] SnapshotAudio(VisualSourceKey source, VisualInterval range,
        ReadOnlyMemory<float> pcm, string expectedHash, CancellationToken ct)
    {
        VisualSourceUnitRange covering = source.SampleRangeCovering(range, AudioEventCandidatePlanner.SampleRate);
        Int128 scale = (Int128)source.TimeBaseNumerator * AudioEventCandidatePlanner.SampleRate;
        Int128 start = ((Int128)range.Start - source.OriginPts) * scale;
        Int128 end = ((Int128)range.End - source.OriginPts) * scale;
        if (pcm.Length <= 0 || pcm.Length > AudioEventCandidatePlanner.MaximumSamples ||
            start % source.TimeBaseDenominator != 0 || end % source.TimeBaseDenominator != 0 ||
            covering.Count != pcm.Length)
            throw new ArgumentException("CED derivative must map exactly to the source sample clock.");
        float[] stable = pcm.ToArray();
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<byte> buffer = stackalloc byte[4096];
        for (int i = 0; i < stable.Length; i += buffer.Length / sizeof(float))
        {
            ct.ThrowIfCancellationRequested();
            int limit = Math.Min(buffer.Length / sizeof(float), stable.Length - i);
            for (int j = 0; j < limit; j++)
            {
                float x = stable[i + j];
                if (!float.IsFinite(x) || x is < -1.1f or > 1.1f)
                    throw new ArgumentException("Invalid normalized CED audio derivative.");
                BinaryPrimitives.WriteSingleLittleEndian(buffer[(j * sizeof(float))..], x);
            }
            hash.AppendData(buffer[..(limit * sizeof(float))]);
        }
        if (!SameHash(Convert.ToHexString(hash.GetHashAndReset()), expectedHash))
            throw new ArgumentException("CED derivative SHA-256 mismatch.");
        return stable;
    }

    private static bool ContainsReviewedObservation(SemanticPersonSeed seed, VisualObservation observation)
    {
        if (observation.Confidence < .5 || observation.Width <= 0 || observation.Height <= 0) return false;
        double w = Math.Max(0, Math.Min(seed.Right, observation.X + observation.Width) - Math.Max(seed.Left, observation.X));
        double h = Math.Max(0, Math.Min(seed.Bottom, observation.Y + observation.Height) - Math.Max(seed.Top, observation.Y));
        return w * h >= .75 * observation.Width * observation.Height;
    }

    private static string CropHash(SemanticPersonSeed seed, SourceRgbaFrame frame)
    {
        int left = (int)Math.Floor(seed.Left * frame.Width), top = (int)Math.Floor(seed.Top * frame.Height);
        int right = (int)Math.Ceiling(seed.Right * frame.Width), bottom = (int)Math.Ceiling(seed.Bottom * frame.Height);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        for (int y = top; y < bottom; y++)
            hash.AppendData(frame.Pixels.AsSpan(((y * frame.Width) + left) * 4, (right - left) * 4));
        return Convert.ToHexString(hash.GetHashAndReset());
    }
}
