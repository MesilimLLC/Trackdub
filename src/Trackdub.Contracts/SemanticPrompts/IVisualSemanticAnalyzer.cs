using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.SemanticPrompts;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Contracts.SemanticPrompts;

/// <summary>Explicit optional visual model. No automatic identity/activity inference or model download.
/// Frame fingerprints are SHA-256 of the exact decoded row-major RGBA byte array.</summary>
public interface IVisualSemanticAnalyzer
{
    Task<VisualSemanticEvidence> DetectObjectsAsync(VisualSourceKey source, SourceRgbaFrame frame,
        string frameSha256, CancellationToken cancellationToken);

    /// <summary>Derives the selected target crop from the exact original frame, not a substitute image.</summary>
    Task<SemanticTargetCaption> CaptionTargetAsync(SemanticPersonSeed seed, SourceRgbaFrame frame,
        CancellationToken cancellationToken);
}
