using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Contracts.SemanticPrompts;

/// <summary>Source-clock exact decoded inputs for an explicit semantic prompt preview.</summary>
public sealed record SemanticSourceInputs(SourceRgbaFrame Frame, string FrameSha256,
    VisualInterval AudioRange, float[] Mono16Khz, string AudioSha256, double AudioGain);

public interface ISemanticSourceDecoder
{
    /// <summary>Decode the actual original stream. Reject unsupported or uncertain source clocks.</summary>
    Task<SemanticSourceInputs> DecodeAsync(string sourcePath, VisualSourceKey source, long framePts,
        VisualInterval audioRange, CancellationToken cancellationToken);
}
