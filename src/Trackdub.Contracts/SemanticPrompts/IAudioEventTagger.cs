using Trackdub.Domain.SemanticPrompts;

namespace Trackdub.Contracts.SemanticPrompts;

/// <summary>Explicit, optional audio event tagger. The input is normalized 16 kHz mono PCM from the original source.
/// The result is candidate evidence on the derivative sample clock, never identity or automatic repair authorization.</summary>
public interface IAudioEventTagger
{
    Task<AudioEventTaggingEvidence> TagAsync(string sourceSha256, ReadOnlyMemory<float> pcm,
        CancellationToken cancellationToken);
}
