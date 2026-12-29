using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.SepFormer;

/// <summary>Approximate half-open 16 kHz sample range. Two is the graph ceiling, not proof of exactly two voices.</summary>
public sealed record ConcurrentSpeechFrame(int StartSample, int EndSample, int? EstimatedSpeakerCount,
    float SilenceProbability, float SingleProbability, float OverlapProbability)
{
    internal static ConcurrentSpeechFrame Estimate(int start, int end, ReadOnlySpan<float> scores, float overlap)
    {
        float silence = MathF.Exp(scores[0]);
        float single = MathF.Exp(scores[1]) + MathF.Exp(scores[2]) + MathF.Exp(scores[3]);
        float remaining = silence + single;
        silence = remaining > 0 ? silence / remaining * (1 - overlap) : 0;
        single = Math.Max(0, 1 - overlap - silence);
        int? count = overlap > 0.5f ? 2 : single > 0.5f ? 1 : silence > 0.5f ? 0 : null;
        return new(start, end, count, silence, single, overlap);
    }
}

public sealed record ConcurrentSpeechResult(IReadOnlyList<ConcurrentSpeechFrame> Frames,
    IReadOnlyList<(int Start, int End)> RawOverlapSamples, string SelectedProvider, string? BootstrapDetail);

/// <summary>Runs just the pinned segmentation graph. No separator, crossfade or processing padding.</summary>
public static class ConcurrentSpeechDetector
{
    public static async Task<ConcurrentSpeechResult> DetectAsync(StageRuntimePlan plan, float[] mono16Khz,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(mono16Khz);
        cancellationToken.ThrowIfCancellationRequested();
        if (mono16Khz.Length == 0 || Array.Exists(mono16Khz, sample => !float.IsFinite(sample)))
        {
            throw new ArgumentException("Expected finite mono audio.", nameof(mono16Khz));
        }

        SepFormerOverlapRescueEngine.EnsurePlanReady(plan);
        string path = Path.Join(SepFormerOverlapRescueEngine.ResolveModelRootPath(plan), "osd.onnx");
        var frames = new List<ConcurrentSpeechFrame>();
        var result = await SepFormerOnnxSeparator.DetectOverlapRegionsAsync(mono16Khz, path,
            PooledProviderRequest.ForPlan(plan), cancellationToken, frames).ConfigureAwait(false);
        return new(frames, result.Regions, result.SelectedProvider, result.BootstrapDetail);
    }
}
