using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Onnx.SamAudio;

/// <summary>Creates the explicit text-only retry used only when visual conditioning produces a collapsed residual.
/// It never turns the primary prompt into visual-only mode.</summary>
internal static class SamAudioVisualFallback
{
    public static StemSeparationPrompt? CreateTextOnly(StemSeparationPrompt? prompt)
    {
        if (prompt?.Video is not { Frames.Count: > 0 })
        {
            return null;
        }

        string resolved = SamAudioTvConditioning.ResolveText(prompt);
        return prompt with
        {
            Video = null,
            Text = string.IsNullOrWhiteSpace(resolved) ? SamAudioTvConditioning.TextOnlyDescription : resolved,
        };
    }
}
