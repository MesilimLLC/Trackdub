using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Onnx.SamAudio;

/// <summary>The author processor uses null and pad tokens first, then one token per nonempty
/// local span. Alignment entries index the token list, not the vocabulary.</summary>
internal sealed record SamAudioAnchorTensors(long[] Ids, long[] Alignment);

internal static class SamAudioTemporalAnchors
{
    internal static void Validate(StemSeparationTemporalPrompt prompt, int sampleCount)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        if (prompt.SourceAudioSha256 is not { Length: 64 } hash || !hash.All(char.IsAsciiHexDigit) ||
            sampleCount <= 0 || prompt.SampleCount48Khz != sampleCount || prompt.Spans is null ||
            prompt.Spans.Count > 10000)
        {
            throw new ArgumentException("Temporal prompt does not match its exact audio input.");
        }

        long end = 0;
        foreach (var span in prompt.Spans.OrderBy(s => s.StartSample48Khz))
        {
            if (!Enum.IsDefined(span.Kind) || span.StartSample48Khz < end ||
                span.EndSample48Khz <= span.StartSample48Khz || span.EndSample48Khz > sampleCount)
            {
                throw new ArgumentException("Temporal spans must be nonempty, disjoint, and within the input audio.");
            }
            end = span.EndSample48Khz;
        }
    }

    internal static SamAudioAnchorTensors Align(StemSeparationTemporalPrompt? prompt, int startSample, int windowLength, int frames)
    {
        if (startSample < 0 || windowLength <= 0 || frames < CeilingFrame(windowLength) ||
            (prompt is not null && (long)startSample + windowLength > prompt.SampleCount48Khz))
        {
            throw new ArgumentOutOfRangeException(nameof(windowLength), "Invalid SAM-Audio window.");
        }

        int validFrames = CeilingFrame(windowLength);
        long[] alignment = new long[frames];
        Array.Fill(alignment, 1L, validFrames, frames - validFrames);
        List<long> ids = [0, 3];
        foreach (var span in prompt?.Spans.OrderBy(s => s.StartSample48Khz) ?? Enumerable.Empty<StemSeparationAnchor>())
        {
            long begin = Math.Max(span.StartSample48Khz, startSample);
            long end = Math.Min(span.EndSample48Khz, (long)startSample + windowLength);
            if (begin >= end)
            {
                continue;
            }
            int first = CeilingFrame(begin - startSample);
            int last = CeilingFrame(end - startSample);
            if (first >= last)
            {
                continue;
            }
            Array.Fill(alignment, (long)ids.Count, first, last - first);
            ids.Add(span.Kind == StemSeparationAnchorKind.Include ? 1L : 2L);
        }

        return new([.. ids], alignment);
    }

    private static int CeilingFrame(long samples) =>
        checked((int)((samples + SamAudioModelConstants.HopLength - 1) / SamAudioModelConstants.HopLength));
}
