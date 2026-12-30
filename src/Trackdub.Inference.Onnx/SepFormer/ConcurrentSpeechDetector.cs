using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.SepFormer;

/// <summary>Half-open 16 kHz frontend center cell, not a calibrated speech boundary.
/// Two is the graph ceiling, not proof of exactly two voices.</summary>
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
    IReadOnlyList<(int Start, int End)> RawOverlapSamples, string SelectedProvider, string? BootstrapDetail)
{
    /// <summary>Source ranges with no timestamp cell. Absence of a score is not silence.</summary>
    public IReadOnlyList<(int Start, int End)> UnscoredSampleRanges { get; init; } = [];
}

/// <summary>Runs just the pinned segmentation graph. No separator, crossfade or rescue-region padding.</summary>
public static class ConcurrentSpeechDetector
{
    public static async Task<ConcurrentSpeechResult> DetectAsync(StageRuntimePlan plan, float[] mono16Khz,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(mono16Khz);
        cancellationToken.ThrowIfCancellationRequested();
        if (mono16Khz.Length == 0)
        {
            throw new ArgumentException("Audio must not be empty.", nameof(mono16Khz));
        }

        SepFormerOverlapRescueEngine.EnsurePlanReady(plan);
        string path = Path.Join(SepFormerOverlapRescueEngine.ResolveModelRootPath(plan), "osd.onnx");
        var frames = new List<ConcurrentSpeechFrame>();
        var result = await SepFormerOnnxSeparator.DetectOverlapRegionsAsync(mono16Khz, path,
            PooledProviderRequest.ForPlan(plan), cancellationToken, frames).ConfigureAwait(false);
        return new(frames, result.Regions, result.SelectedProvider, result.BootstrapDetail)
        {
            UnscoredSampleRanges = FindUnscoredRanges(frames, mono16Khz.Length)
        };
    }

    internal static List<(int Start, int End)> FindUnscoredRanges(
        IReadOnlyList<ConcurrentSpeechFrame> frames, int sourceSamples)
    {
        var ranges = new List<(int Start, int End)>();
        int next = 0;
        foreach (ConcurrentSpeechFrame frame in frames)
        {
            if (frame.StartSample > next)
            {
                ranges.Add((next, frame.StartSample));
            }

            next = frame.EndSample;
        }

        if (next < sourceSamples)
        {
            ranges.Add((next, sourceSamples));
        }

        return ranges;
    }
}
