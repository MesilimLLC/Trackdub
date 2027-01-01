using System.Collections.Immutable;
using System.Security.Cryptography;
using System.Text;

namespace Trackdub.Domain.VisualTracking;

/// <summary>Versioned detector/sampling identity and evidence hashes for one proposed track.
/// A proposal is geometry-only evidence; it never confirms a speaker.</summary>
public sealed record VisualTrackProposalMetadata(
    string FamilyKey, string FamilyEvidenceSha256, string TrackEvidenceSha256,
    string DetectorModelId, string DetectorRevision, string DetectorGraphSha256,
    string DetectorRecipeVersion, string SamplingPolicySha256);

public sealed record FaceTrackSamplingPolicy(
    int SampleFps, long MaximumFrameGapPts, double MinimumConfidence,
    double MinimumIntersectionOverUnion, int MaximumFramesPerShot,
    int? TargetFramesPerShot = null)
{
    public void Validate()
    {
        if (SampleFps is <= 0 or > 1000)
        {
            throw new ArgumentOutOfRangeException(nameof(SampleFps));
        }
        if (MaximumFrameGapPts <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(MaximumFrameGapPts));
        }
        if (!(MinimumConfidence >= 0 && MinimumConfidence <= 1))
        {
            throw new ArgumentOutOfRangeException(nameof(MinimumConfidence));
        }
        if (!(MinimumIntersectionOverUnion > 0 && MinimumIntersectionOverUnion <= 1))
        {
            throw new ArgumentOutOfRangeException(nameof(MinimumIntersectionOverUnion));
        }
        if (MaximumFramesPerShot is <= 0 or > 10000)
        {
            throw new ArgumentOutOfRangeException(nameof(MaximumFramesPerShot));
        }
        if (TargetFramesPerShot is int target && (target <= 0 || target > MaximumFramesPerShot))
        {
            throw new ArgumentOutOfRangeException(nameof(TargetFramesPerShot),
                "Target frame count must be positive and within the per-shot bound.");
        }
    }
}

public sealed record VisualTrackProposalTrack(Guid TrackId, string TrackEvidenceSha256);

public sealed record VisualTrackProposalFamily(
    Guid ShotId, string FamilyKey, string FamilyEvidenceSha256, string SamplingPolicySha256,
    ImmutableArray<VisualTrackProposalTrack> Tracks);

public sealed record VisualTrackProposalConflict(
    Guid ShotId, Guid? ExistingTrackId, Guid? ProposedTrackId, string Reason);

public sealed record VisualTrackProposalResult(
    Guid BaseRevisionId, VisualMap ProposedMap, VisualMapRevision? PublishedRevision, bool Changed,
    ImmutableArray<VisualTrackProposalFamily> Families, ImmutableArray<FaceTrackIssue> Issues,
    ImmutableArray<VisualTrackProposalConflict> Conflicts);

/// <summary>Canonical little-endian hashing for deterministic proposal identity.
/// No culture-sensitive formatting or object hash codes are used.</summary>
public static class VisualTrackProposalHashing
{
    public static string SamplingPolicySha256(FaceTrackSamplingPolicy policy)
    {
        ArgumentNullException.ThrowIfNull(policy);
        policy.Validate();
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        // SampleFps is unused in target-count mode; hash a sentinel so placeholder fps changes
        // do not split proposal families. Preserve the exact legacy payload for fixed-rate mode.
        AppendInt32(hash, policy.TargetFramesPerShot.HasValue ? 0 : policy.SampleFps);
        AppendInt64(hash, policy.MaximumFrameGapPts);
        AppendDouble(hash, policy.MinimumConfidence);
        AppendDouble(hash, policy.MinimumIntersectionOverUnion);
        AppendInt32(hash, policy.MaximumFramesPerShot);
        if (policy.TargetFramesPerShot is int target)
        {
            AppendInt32(hash, 1);
            AppendInt32(hash, target);
        }
        return Hex(hash);
    }

    public static string FamilyKey(VisualSourceKey source, VisualShot shot,
        string detectorModelId, string detectorRevision, string detectorGraphSha256,
        string detectorRecipeVersion, string samplingPolicySha256)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(shot);
        ArgumentException.ThrowIfNullOrWhiteSpace(detectorModelId);
        ArgumentException.ThrowIfNullOrWhiteSpace(detectorRevision);
        ArgumentException.ThrowIfNullOrWhiteSpace(detectorGraphSha256);
        ArgumentException.ThrowIfNullOrWhiteSpace(detectorRecipeVersion);
        ArgumentException.ThrowIfNullOrWhiteSpace(samplingPolicySha256);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendString(hash, source.ProjectId.ToString("D"));
        AppendString(hash, source.MediaAssetId.ToString("D"));
        AppendString(hash, source.Sha256.ToLowerInvariant());
        AppendInt32(hash, source.StreamIndex);
        AppendInt32(hash, source.TimeBaseNumerator);
        AppendInt32(hash, source.TimeBaseDenominator);
        AppendString(hash, shot.Id.ToString("D"));
        AppendString(hash, detectorModelId);
        AppendString(hash, detectorRevision);
        AppendString(hash, detectorGraphSha256.ToLowerInvariant());
        AppendString(hash, detectorRecipeVersion);
        AppendString(hash, samplingPolicySha256.ToLowerInvariant());
        return Hex(hash);
    }

    public static string FamilyEvidenceSha256(string sourceTimelineSha256,
        IReadOnlyList<VisualFaceFrame> frames)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sourceTimelineSha256);
        ArgumentNullException.ThrowIfNull(frames);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendString(hash, sourceTimelineSha256.ToLowerInvariant());
        AppendInt32(hash, frames.Count);
        foreach (var frame in frames)
        {
            AppendBool(hash, frame.IsSourceGap);
            AppendInt64(hash, frame.Pts);
        }

        var detections = frames.Where(frame => !frame.IsSourceGap)
            .SelectMany(frame => frame.Detections)
            .OrderBy(point => point.Pts)
            .ThenBy(point => point.X)
            .ThenBy(point => point.Y)
            .ThenBy(point => point.Width)
            .ThenBy(point => point.Height)
            .ThenBy(point => BitConverter.DoubleToInt64Bits(point.Confidence))
            .ToArray();
        AppendInt32(hash, detections.Length);
        foreach (var point in detections)
        {
            AppendInt64(hash, point.Pts);
            AppendDouble(hash, point.X);
            AppendDouble(hash, point.Y);
            AppendDouble(hash, point.Width);
            AppendDouble(hash, point.Height);
            AppendDouble(hash, point.Confidence);
        }
        return Hex(hash);
    }

    public static string TrackEvidenceSha256(IReadOnlyList<VisualObservation> observations)
    {
        ArgumentNullException.ThrowIfNull(observations);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendInt32(hash, observations.Count);
        foreach (var point in observations)
        {
            AppendInt64(hash, point.Pts);
            AppendDouble(hash, point.X);
            AppendDouble(hash, point.Y);
            AppendDouble(hash, point.Width);
            AppendDouble(hash, point.Height);
            AppendDouble(hash, point.Confidence);
        }
        return Hex(hash);
    }

    public static Guid TrackId(string familyKey, string trackEvidenceSha256)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(familyKey);
        ArgumentException.ThrowIfNullOrWhiteSpace(trackEvidenceSha256);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendString(hash, familyKey);
        AppendString(hash, trackEvidenceSha256);
        byte[] bytes = hash.GetHashAndReset();
        Span<byte> guid = stackalloc byte[16];
        bytes.AsSpan(0, 16).CopyTo(guid);
        guid[7] = (byte)((guid[7] & 0x0F) | 0x50);
        guid[8] = (byte)((guid[8] & 0x3F) | 0x80);
        return new Guid(guid);
    }

    private static void AppendString(IncrementalHash hash, string value)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(value);
        Span<byte> length = stackalloc byte[sizeof(int)];
        System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(length, bytes.Length);
        hash.AppendData(length);
        hash.AppendData(bytes);
    }

    private static void AppendInt32(IncrementalHash hash, int value)
    {
        Span<byte> bytes = stackalloc byte[sizeof(int)];
        System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(bytes, value);
        hash.AppendData(bytes);
    }

    private static void AppendInt64(IncrementalHash hash, long value)
    {
        Span<byte> bytes = stackalloc byte[sizeof(long)];
        System.Buffers.Binary.BinaryPrimitives.WriteInt64LittleEndian(bytes, value);
        hash.AppendData(bytes);
    }

    private static void AppendDouble(IncrementalHash hash, double value) =>
        AppendInt64(hash, BitConverter.DoubleToInt64Bits(value));

    private static void AppendBool(IncrementalHash hash, bool value) => AppendInt32(hash, value ? 1 : 0);

    private static string Hex(IncrementalHash hash) =>
        Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
}
