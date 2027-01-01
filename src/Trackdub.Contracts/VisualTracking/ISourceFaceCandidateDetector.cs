using System.Collections.Immutable;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Contracts.VisualTracking;

/// <summary>Decoded display pixels with caller-verified original source PTS, not a generated CFR index.</summary>
public sealed record SourceRgbaFrame(long Pts, int Width, int Height, byte[] Pixels);

public sealed record SourceFaceCandidates(VisualSourceKey Source, string ProviderVersion,
    ImmutableArray<VisualFaceFrame> Frames,
    string? DetectorModelId = null, string? DetectorRevision = null,
    string? DetectorGraphSha256 = null, string? DetectorRecipeVersion = null);

/// <summary>Explicit source-frame analysis. The caller verifies the source media and decoder clock.
/// No identities are inferred; missing models and failed inference must not be reported as no face.</summary>
public interface ISourceFaceCandidateDetector
{
    Task<SourceFaceCandidates> DetectAsync(VisualSourceKey source, IAsyncEnumerable<SourceRgbaFrame> frames,
        CancellationToken cancellationToken);

    /// <summary>Explicit catalog model selection; the default route is unchanged.</summary>
    Task<SourceFaceCandidates> DetectAsync(VisualSourceKey source, IAsyncEnumerable<SourceRgbaFrame> frames,
        string modelAlias, CancellationToken cancellationToken) => throw new NotSupportedException("This detector does not support explicit model selection.");
}
