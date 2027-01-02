using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;

namespace Trackdub.Inference.Onnx.Diarization;

internal sealed record DiarizationDecodeOptions(
    int MaxSupportedSpeakers,
    float SpeakerActiveThreshold = 0.5f,
    float OverlapThreshold = 0.5f,
    double? FixedSecondsPerFrame = null,
    bool MergeFragmentSpeakers = true,
    double FragmentSpeakerMaxSeconds = 3.0,
    string ModelLabel = "Diarization",
    // SortFormer tolerated a non-finite probability before it moved onto this shared
    // decoder (the comparisons simply read as silent); keep that per model instead of
    // letting one bad cell abort diarization. Finite out-of-range values still throw.
    bool TreatNonFiniteAsSilence = false);

/// <summary>
/// Pure probability-to-turn and frame-activity decoding shared across streaming diarization adapters.
/// </summary>
internal static class DiarizationTurnDecoder
{
    public static DiarizationFrameActivity? DecodeFrameActivity(
        Tensor<float> probabilities,
        double durationSeconds,
        DiarizationDecodeOptions options)
    {
        ArgumentNullException.ThrowIfNull(probabilities);
        ArgumentNullException.ThrowIfNull(options);

        (int frames, int slots, Func<int, int, float> accessor) = CreateTensorAccessor(probabilities, options.ModelLabel);
        if (frames == 0 || !double.IsFinite(durationSeconds) || durationSeconds <= 0)
        {
            return null;
        }

        if (slots <= 0 || slots > options.MaxSupportedSpeakers)
        {
            throw new InvalidOperationException($"Unexpected {options.ModelLabel} speaker slot count.");
        }

        double step = options.FixedSecondsPerFrame ?? (durationSeconds / frames);
        if (!double.IsFinite(step) || step <= 0)
        {
            return null;
        }

        var spans = new List<DiarizationSlotSpan>();
        int currentMask = -1;
        int start = 0;

        void AddSpan(int end)
        {
            if (currentMask < 0 || end <= start)
            {
                return;
            }

            double spanStart = Math.Clamp(start * step, 0d, durationSeconds);
            double spanEnd = end == frames ? durationSeconds : Math.Clamp(end * step, spanStart, durationSeconds);
            if (spanEnd <= spanStart)
            {
                return;
            }

            int[] active = Enumerable.Range(0, slots)
                .Where(slot => (currentMask & (1 << slot)) != 0)
                .ToArray();
            spans.Add(new(spanStart, spanEnd, active));
        }

        for (int frame = 0; frame < frames; frame++)
        {
            int mask = 0;
            for (int slot = 0; slot < slots; slot++)
            {
                float probability = accessor(frame, slot);
                if (!float.IsFinite(probability))
                {
                    if (!options.TreatNonFiniteAsSilence)
                    {
                        throw new InvalidOperationException($"Expected finite {options.ModelLabel} probabilities.");
                    }

                    continue;
                }

                if (probability is < 0 or > 1)
                {
                    throw new InvalidOperationException($"Expected finite {options.ModelLabel} probabilities.");
                }

                if (probability >= options.OverlapThreshold)
                {
                    mask |= 1 << slot;
                }
            }

            if (mask != currentMask)
            {
                AddSpan(frame);
                start = frame;
                currentMask = mask;
            }
        }

        AddSpan(frames);
        return new(frames, slots, step, options.OverlapThreshold, spans);
    }

    public static IReadOnlyList<DiarizedSpeakerTurn> DecodeTurns(
        Tensor<float> probabilities,
        double durationSeconds,
        string? modelAlias,
        DiarizationDecodeOptions options)
    {
        ArgumentNullException.ThrowIfNull(probabilities);
        ArgumentNullException.ThrowIfNull(options);
        if (durationSeconds <= 0d)
        {
            return [];
        }

        (int frameCount, int speakerCount, Func<int, int, float> accessor) = CreateTensorAccessor(probabilities, options.ModelLabel);
        if (frameCount <= 0 || speakerCount <= 0)
        {
            return [];
        }

        if (speakerCount > options.MaxSupportedSpeakers)
        {
            throw new InvalidOperationException(
                $"{options.ModelLabel} model '{modelAlias ?? "unknown"}' produced {speakerCount} speakers, " +
                $"exceeding the maximum supported count of {options.MaxSupportedSpeakers} (frameCount={frameCount}).");
        }

        double secondsPerFrame = options.FixedSecondsPerFrame ?? (durationSeconds / frameCount);
        if (!double.IsFinite(secondsPerFrame) || secondsPerFrame <= 0d)
        {
            return [];
        }

        var turns = new List<DiarizedSpeakerTurn>();
        ActiveTurn? activeTurn = null;

        for (int frameIndex = 0; frameIndex < frameCount; frameIndex++)
        {
            int primarySpeakerIndex = -1;
            float primarySpeakerProbability = float.NegativeInfinity;
            int activeSpeakerCount = 0;

            for (int speakerIndex = 0; speakerIndex < speakerCount; speakerIndex++)
            {
                float probability = accessor(frameIndex, speakerIndex);
                if (!float.IsFinite(probability))
                {
                    if (!options.TreatNonFiniteAsSilence)
                    {
                        throw new InvalidOperationException($"Expected finite {options.ModelLabel} probabilities.");
                    }

                    continue;
                }

                if (probability < 0f || probability > 1f)
                {
                    throw new InvalidOperationException($"Expected {options.ModelLabel} probabilities in [0, 1].");
                }

                if (probability >= options.OverlapThreshold)
                {
                    activeSpeakerCount++;
                }

                if (probability > primarySpeakerProbability)
                {
                    primarySpeakerProbability = probability;
                    primarySpeakerIndex = speakerIndex;
                }
            }

            double frameStart = frameIndex * secondsPerFrame;
            double frameEnd = Math.Min(durationSeconds, (frameIndex + 1) * secondsPerFrame);
            bool isSilentFrame = primarySpeakerProbability < options.SpeakerActiveThreshold || primarySpeakerIndex < 0;
            if (isSilentFrame)
            {
                FlushActiveTurn(turns, ref activeTurn, durationSeconds);
                continue;
            }

            bool hasOverlap = activeSpeakerCount > 1;
            if (activeTurn is not null &&
                activeTurn.SpeakerIndex == primarySpeakerIndex &&
                Math.Abs(activeTurn.EndSeconds - frameStart) <= secondsPerFrame * 1.5d)
            {
                activeTurn = activeTurn with
                {
                    EndSeconds = frameEnd,
                    ConfidenceSum = activeTurn.ConfidenceSum + primarySpeakerProbability,
                    FrameCount = activeTurn.FrameCount + 1,
                    HasOverlap = activeTurn.HasOverlap || hasOverlap,
                };
                continue;
            }

            FlushActiveTurn(turns, ref activeTurn, durationSeconds);
            activeTurn = new ActiveTurn(
                primarySpeakerIndex,
                frameStart,
                frameEnd,
                primarySpeakerProbability,
                FrameCount: 1,
                hasOverlap);
        }

        FlushActiveTurn(turns, ref activeTurn, durationSeconds);
        return options.MergeFragmentSpeakers
            ? MergeFragmentSpeakers(turns, options.FragmentSpeakerMaxSeconds)
            : turns;
    }

    // A speaker slot with only a few seconds in the whole file is almost always a transient label at a
    // speaker change: streaming diarizers briefly open a new slot before the incoming speaker settles.
    // Relabel those turns to the next real speaker (the one taking over), else the previous one.
    public static List<DiarizedSpeakerTurn> MergeFragmentSpeakers(
        List<DiarizedSpeakerTurn> turns,
        double fragmentSpeakerMaxSeconds = 3.0)
    {
        ArgumentNullException.ThrowIfNull(turns);
        Dictionary<string, double> totals = turns
            .GroupBy(static t => t.NormalizedSpeakerKey)
            .ToDictionary(static g => g.Key, static g => g.Sum(static t => t.EndSeconds - t.StartSeconds));
        if (totals.Count < 2 || totals.All(kv => kv.Value < fragmentSpeakerMaxSeconds))
        {
            return turns;
        }

        bool IsFragment(DiarizedSpeakerTurn turn) => totals[turn.NormalizedSpeakerKey] < fragmentSpeakerMaxSeconds;

        var merged = new List<DiarizedSpeakerTurn>(turns.Count);
        for (int i = 0; i < turns.Count; i++)
        {
            DiarizedSpeakerTurn turn = turns[i];
            if (!IsFragment(turn))
            {
                merged.Add(turn);
                continue;
            }

            DiarizedSpeakerTurn? target = turns.Skip(i + 1).FirstOrDefault(t => !IsFragment(t))
                ?? turns.Take(i).LastOrDefault(t => !IsFragment(t));
            merged.Add(target is null ? turn : turn with { SpeakerKey = target.SpeakerKey });
        }

        return merged;
    }

    private static (int FrameCount, int SpeakerCount, Func<int, int, float> Accessor) CreateTensorAccessor(
        Tensor<float> tensor,
        string modelLabel)
    {
        int[] dimensions = tensor.Dimensions.ToArray();
        return dimensions.Length switch
        {
            2 => (dimensions[0], dimensions[1], (frameIndex, speakerIndex) => tensor[frameIndex, speakerIndex]),
            3 when dimensions[0] == 1 => (dimensions[1], dimensions[2], (frameIndex, speakerIndex) => tensor[0, frameIndex, speakerIndex]),
            3 when dimensions[2] == 1 => (dimensions[0], dimensions[1], (frameIndex, speakerIndex) => tensor[frameIndex, speakerIndex, 0]),
            _ => throw new InvalidOperationException($"{modelLabel} ONNX export probability tensor must be rank 2 or batch-first rank 3."),
        };
    }

    private static void FlushActiveTurn(
        ICollection<DiarizedSpeakerTurn> turns,
        ref ActiveTurn? activeTurn,
        double durationSeconds)
    {
        if (activeTurn is null)
        {
            return;
        }

        double clippedStart = Math.Clamp(activeTurn.StartSeconds, 0d, durationSeconds);
        double clippedEnd = Math.Clamp(activeTurn.EndSeconds, clippedStart, durationSeconds);
        if (clippedEnd > clippedStart)
        {
            turns.Add(new DiarizedSpeakerTurn(
                $"spk_{activeTurn.SpeakerIndex}",
                clippedStart,
                clippedEnd,
                activeTurn.ConfidenceSum / activeTurn.FrameCount,
                activeTurn.HasOverlap));
        }

        activeTurn = null;
    }

    private sealed record ActiveTurn(
        int SpeakerIndex,
        double StartSeconds,
        double EndSeconds,
        double ConfidenceSum,
        int FrameCount,
        bool HasOverlap);
}
