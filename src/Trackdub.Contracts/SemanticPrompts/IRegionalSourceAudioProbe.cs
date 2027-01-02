using Trackdub.Domain.VisualTracking;

namespace Trackdub.Contracts.SemanticPrompts;

/// <summary>Read-only probe for the original audio stream clock, start offset and format.
/// Never decodes audio or invokes a model.</summary>
public interface IRegionalSourceAudioProbe
{
    Task<RegionalSourceAudioFormat> ProbeAsync(
        string sourcePath, VisualSourceKey source, CancellationToken cancellationToken);
}
