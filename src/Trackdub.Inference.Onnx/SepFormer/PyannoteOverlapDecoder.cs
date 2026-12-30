namespace Trackdub.Inference.Onnx.SepFormer;

/// <summary>Decodes the pinned pyannote/segmentation-3.0 seven-class log-probability graph.
/// Returns unmerged, half-open center-cell sample spans; never describes samples outside the source.
/// Cell timestamps follow the frontend geometry, not a calibrated speech-activity boundary.</summary>
internal static class PyannoteOverlapDecoder
{
    internal const int ClassCount = 7;
    internal const int WindowSamples = 160000;
    internal const int FrameCount = 589;

    // Verified against the manifest-pinned graph (pyannote.audio 3.0.0 SincNet):
    // convolution/pool strides 10, 3, 1, 3, 1, 3 give a 270-sample hop.
    // Frontend convolution/pool support is 991 samples; the first center is sample 495.
    // Normalization and the recurrent network have wider dependencies. These are timestamp
    // cells, not the network's full receptive field or a measured speech boundary.
    internal const int HopSamples = 270;
    internal const int FirstCellStart = 495 - (HopSamples / 2);
    internal const int WindowAdvanceSamples = FrameCount * HopSamples;
    private const string PinnedGraphSha256 = "52e073b4b6ae20b55c7cfd59c73be3388e62115c49c27d3e2257c1c0601f7143";

    internal static void EnsurePinnedGraph(string? sha256)
    {
        if (!string.Equals(sha256, PinnedGraphSha256, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException("Unverified pyannote graph; the frame clock requires the pinned segmentation-3.0 export.");
        }
    }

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
        if (frameCount != FrameCount || values.Length != FrameCount * ClassCount ||
            windowStart < 0 || windowSamples != WindowSamples || validSamples <= 0 || validSamples > windowSamples ||
            !float.IsFinite(threshold) || threshold is <= 0f or > 1f)
        {
            throw new ArgumentException("Invalid pyannote overlap window geometry.");
        }

        _ = checked(windowStart + validSamples);
        var spans = new List<(int Start, int End)>();
        int? activeStart = null;
        int lastObservedEnd = windowStart;
        for (int frame = 0; frame < frameCount; frame++)
        {
            int relativeStart = FirstCellStart + (frame * HopSamples);
            if (relativeStart >= validSamples)
            {
                break;
            }

            int start = windowStart + relativeStart;
            int end = windowStart + Math.Min(validSamples, relativeStart + HopSamples);
            lastObservedEnd = end;
            var scores = values.Slice(frame * ClassCount, ClassCount);
            float posterior = OverlapPosterior(scores);
            evidence?.Add(ConcurrentSpeechFrame.Estimate(start, end, scores, posterior));

            if (posterior >= threshold)
            {
                activeStart ??= start;
            }
            else if (activeStart is int onset)
            {
                spans.Add((onset, start));
                activeStart = null;
            }
        }

        if (activeStart is int finalOnset)
        {
            spans.Add((finalOnset, lastObservedEnd));
        }

        return spans;
    }
}
