namespace Trackdub.Inference.Onnx.SepFormer;

/// <summary>Decodes the pinned pyannote/segmentation-3.0 seven-class log-probability graph.
/// Returns unmerged, half-open sample spans; padding never contributes output.</summary>
internal static class PyannoteOverlapDecoder
{
    internal const int ClassCount = 7;
    private const float NormalizationTolerance = 0.01f;

    internal static float OverlapPosterior(ReadOnlySpan<float> logProbabilities)
    {
        if (logProbabilities.Length != ClassCount)
        {
            throw new InvalidOperationException("Expected seven pyannote powerset classes.");
        }

        float total = 0f;
        float overlap = 0f;
        for (int index = 0; index < ClassCount; index++)
        {
            float value = logProbabilities[index];
            if (float.IsNaN(value) || value > 0f)
            {
                throw new InvalidOperationException("Expected normalized pyannote log probabilities.");
            }

            float probability = MathF.Exp(value);
            total += probability;
            // 0: silence, 1..3: single speaker, 4..6: each pair of speakers.
            if (index >= 4)
            {
                overlap += probability;
            }
        }

        if (!float.IsFinite(total) || MathF.Abs(total - 1f) > NormalizationTolerance)
        {
            throw new InvalidOperationException("Pyannote powerset log probabilities are not normalized.");
        }

        return overlap / total;
    }

    internal static List<(int Start, int End)> DecodeWindow(ReadOnlySpan<float> values, int frameCount,
        int windowStart, int windowSamples, int validSamples, float threshold, List<ConcurrentSpeechFrame>? evidence = null)
    {
        if (frameCount <= 0 || values.Length != checked(frameCount * ClassCount) ||
            windowStart < 0 || windowSamples <= 0 || validSamples <= 0 || validSamples > windowSamples ||
            !float.IsFinite(threshold) || threshold is <= 0f or > 1f)
        {
            throw new ArgumentException("Invalid pyannote overlap window geometry.");
        }

        int validEnd = checked(windowStart + validSamples);
        var spans = new List<(int Start, int End)>();
        int? activeStart = null;
        for (int frame = 0; frame < frameCount; frame++)
        {
            // Approximate frame-to-source mapping retained for the legacy separator gate.
            // Independent boundary calibration is required before using these as exact PTS.
            int start = windowStart + (int)((long)frame * windowSamples / frameCount);
            if (start >= validEnd)
            {
                break;
            }

            var scores = values.Slice(frame * ClassCount, ClassCount);
            float posterior = OverlapPosterior(scores);
            if (evidence is not null)
            {
                int end = windowStart + (int)Math.Min(validSamples, (long)(frame + 1) * windowSamples / frameCount);
                if (end > start)
                {
                    evidence.Add(ConcurrentSpeechFrame.Estimate(start, end, scores, posterior));
                }
            }

            if (posterior >= threshold)
            {
                activeStart ??= start;
            }
            else if (activeStart is int onset)
            {
                if (start > onset)
                {
                    spans.Add((onset, start));
                }

                activeStart = null;
            }
        }

        if (activeStart is int finalOnset && finalOnset < validEnd)
        {
            spans.Add((finalOnset, validEnd));
        }

        return spans;
    }
}
