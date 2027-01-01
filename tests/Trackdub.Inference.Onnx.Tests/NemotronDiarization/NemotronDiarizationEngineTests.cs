using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Diarization;
using Trackdub.Inference.Onnx.NemotronDiarization;
using Xunit;

namespace Trackdub.Inference.Onnx.Tests.NemotronDiarization;

public sealed class NemotronDiarizationEngineTests
{
    [Fact]
    public void ComputeChunkWindow_FirstChunkMiddleChunkAndTail_MatchesDinDeployContract()
    {
        const int totalFrames = 8_000;
        const long totalSamples = totalFrames * (long)NemotronDiarizationEngine.HopSamples;

        NemotronDiarizationEngine.ChunkWindowSpec first =
            NemotronDiarizationEngine.ComputeChunkWindow(0, totalFrames, totalSamples);
        Assert.Equal(0L, first.AudioReadStart);
        Assert.Equal(NemotronDiarizationEngine.ChunkSampleWindow - 257L, first.AudioReadLength);
        Assert.Equal(257, first.BufferWriteOffset);
        Assert.Equal(257L, first.BoundStart);
        Assert.Equal(NemotronDiarizationEngine.ChunkSampleWindow, first.BoundEnd);
        Assert.Equal(3040L, first.FeatureLength);
        Assert.Equal(0L, first.HistoryLength);
        Assert.Equal(2720, first.OutputFrameCount);

        NemotronDiarizationEngine.ChunkWindowSpec middle =
            NemotronDiarizationEngine.ComputeChunkWindow(2720, totalFrames, totalSamples);
        long middleBegin = (2720L * 160L) - 257L;
        Assert.Equal(middleBegin, middle.AudioReadStart);
        Assert.Equal(NemotronDiarizationEngine.ChunkSampleWindow, middle.AudioReadLength);
        Assert.Equal(0, middle.BufferWriteOffset);
        Assert.Equal(0L, middle.BoundStart);
        Assert.Equal(NemotronDiarizationEngine.ChunkSampleWindow, middle.BoundEnd);
        Assert.Equal(3040L, middle.FeatureLength);
        Assert.Equal(304L, middle.HistoryLength);
        Assert.Equal(2720, middle.OutputFrameCount);

        NemotronDiarizationEngine.ChunkWindowSpec tail =
            NemotronDiarizationEngine.ComputeChunkWindow(5440, totalFrames, totalSamples);
        long tailBegin = (5440L * 160L) - 257L;
        Assert.Equal(tailBegin, tail.AudioReadStart);
        Assert.Equal(0, tail.BufferWriteOffset);
        Assert.Equal(0L, tail.BoundStart);
        Assert.Equal(totalSamples - tailBegin, tail.BoundEnd);
        Assert.Equal(totalSamples - tailBegin, tail.AudioReadLength);
        Assert.Equal(2560L, tail.FeatureLength);
        Assert.Equal(304L, tail.HistoryLength);
        Assert.Equal(2560, tail.OutputFrameCount);
    }

    [Fact]
    public void DecodeTurns_EightSpeakersAndOverlap_PreservesAllEightSlotsAndOverlapFlag()
    {
        const int frames = 16;
        const int speakers = 8;
        float[] data = new float[frames * speakers];
        for (int s = 0; s < speakers; s++)
        {
            data[((s * 2) * speakers) + s] = 0.9f;
            data[(((s * 2) + 1) * speakers) + s] = 0.8f;
        }

        data[7] = 0.6f;

        var tensor = new DenseTensor<float>(data, [frames, speakers]);
        IReadOnlyList<DiarizedSpeakerTurn> turns = DiarizationTurnDecoder.DecodeTurns(
            tensor,
            durationSeconds: frames * NemotronDiarizationEngine.SecondsPerFrame,
            modelAlias: "nemotron-diar-test",
            NemotronDiarizationEngine.DecodeOptions);

        Assert.Equal(8, turns.Count);
        Assert.Equal(Enumerable.Range(0, 8).Select(i => $"spk_{i}"), turns.Select(t => t.SpeakerKey));
        Assert.True(turns[0].HasOverlap);
        Assert.All(turns.Skip(1), t => Assert.False(t.HasOverlap));
    }

    [Fact]
    public void DecodeTurns_WithNemotronOptions_DoesNotMergeShortSpeakerIntoAdjacentSpeaker()
    {
        const int frames = 500;
        const int speakers = 8;
        float[] data = new float[frames * speakers];
        for (int f = 0; f < 400; f++)
        {
            data[(f * speakers) + 0] = 0.9f;
        }

        for (int f = 400; f < 500; f++)
        {
            data[(f * speakers) + 1] = 0.9f;
        }

        var tensor = new DenseTensor<float>(data, [frames, speakers]);
        IReadOnlyList<DiarizedSpeakerTurn> turns = DiarizationTurnDecoder.DecodeTurns(
            tensor,
            durationSeconds: frames * NemotronDiarizationEngine.SecondsPerFrame,
            modelAlias: "nemotron-diar-test",
            NemotronDiarizationEngine.DecodeOptions);

        Assert.Equal(2, turns.Count);
        Assert.Equal(["spk_0", "spk_1"], turns.Select(t => t.SpeakerKey));
    }

    [Fact]
    public void DecodeFrameActivity_EightSpeakers_UsesFixedTenMillisecondStep()
    {
        const int frames = 4;
        const int speakers = 8;
        float[] data = new float[frames * speakers];
        data[(0 * speakers) + 2] = 0.9f;
        data[(1 * speakers) + 2] = 0.9f;
        data[(1 * speakers) + 6] = 0.7f;
        data[(3 * speakers) + 0] = 0.8f;

        var tensor = new DenseTensor<float>(data, [frames, speakers]);
        DiarizationFrameActivity? activity = DiarizationTurnDecoder.DecodeFrameActivity(
            tensor,
            durationSeconds: 0.04,
            NemotronDiarizationEngine.DecodeOptions);

        Assert.NotNull(activity);
        Assert.Equal(frames, activity.FrameCount);
        Assert.Equal(speakers, activity.SlotCount);
        Assert.Equal(0.5f, activity.Threshold);
        Assert.Equal(4, activity.Spans.Count);
        Assert.Equal((0.00d, 0.01d), (activity.Spans[0].StartSeconds, activity.Spans[0].EndSeconds));
        Assert.Equal([2], activity.Spans[0].ActiveSlots);
        Assert.Equal((0.01d, 0.02d), (activity.Spans[1].StartSeconds, activity.Spans[1].EndSeconds));
        Assert.Equal([2, 6], activity.Spans[1].ActiveSlots);
        Assert.Equal((0.02d, 0.03d), (activity.Spans[2].StartSeconds, activity.Spans[2].EndSeconds));
        Assert.Empty(activity.Spans[2].ActiveSlots);
        Assert.Equal((0.03d, 0.04d), (activity.Spans[3].StartSeconds, activity.Spans[3].EndSeconds));
        Assert.Equal([0], activity.Spans[3].ActiveSlots);
    }

    [Fact]
    public void DecodeTurns_NonFiniteProbability_ThrowsInvalidOperationException()
    {
        var tensor = new DenseTensor<float>(new[] { float.NaN, 0f, 0f, 0f, 0f, 0f, 0f, 0f }, [1, 8]);
        Assert.Throws<InvalidOperationException>(() =>
            DiarizationTurnDecoder.DecodeTurns(
                tensor,
                durationSeconds: 0.01,
                modelAlias: "nemotron-diar-test",
                NemotronDiarizationEngine.DecodeOptions));
    }

    [Fact]
    public void IsNemotronDiarizationInputSet_RecognizesNemotronAndRejectsSortFormer()
    {
        string[] nemotron = ["samples", "sample_bounds", "feature_length", "history", "history_preds", "history_length"];
        string[] sortformer = ["chunk", "chunk_lengths", "spkcache", "spkcache_lengths", "fifo", "fifo_lengths"];

        Assert.True(NemotronDiarizationEngine.IsNemotronDiarizationInputSet(nemotron));
        Assert.False(NemotronDiarizationEngine.IsNemotronDiarizationInputSet(sortformer));
    }

    [Fact]
    public void CreateSmokeProbeInputs_ProducesExpectedFixedShapesTypesAndValues()
    {
        IReadOnlyList<NamedOnnxValue> inputs = NemotronDiarizationEngine.CreateSmokeProbeInputs();
        using var disposableInputs = new DisposableInputs(inputs.OfType<IDisposable>());

        Assert.Equal(6, inputs.Count);
        Dictionary<string, NamedOnnxValue> byName = inputs.ToDictionary(v => v.Name, StringComparer.Ordinal);

        Tensor<float> samples = byName["samples"].AsTensor<float>();
        Assert.Equal([1, 486_753], samples.Dimensions.ToArray());

        Tensor<long> sampleBounds = byName["sample_bounds"].AsTensor<long>();
        Assert.Equal([2], sampleBounds.Dimensions.ToArray());
        Assert.Equal([257L, 486_753L], sampleBounds.ToArray());

        Tensor<long> featureLength = byName["feature_length"].AsTensor<long>();
        Assert.Equal([1], featureLength.Dimensions.ToArray());
        Assert.Equal([3040L], featureLength.ToArray());

        Tensor<float> history = byName["history"].AsTensor<float>();
        Assert.Equal([1, 304, 512], history.Dimensions.ToArray());

        Tensor<float> historyPreds = byName["history_preds"].AsTensor<float>();
        Assert.Equal([1, 264, 8], historyPreds.Dimensions.ToArray());

        Tensor<long> historyLength = byName["history_length"].AsTensor<long>();
        Assert.Equal([1], historyLength.Dimensions.ToArray());
        Assert.Equal([0L], historyLength.ToArray());
    }

    private sealed class DisposableInputs : IDisposable
    {
        private readonly IEnumerable<IDisposable> _disposables;

        public DisposableInputs(IEnumerable<IDisposable> disposables)
        {
            _disposables = disposables;
        }

        public void Dispose()
        {
            foreach (IDisposable value in _disposables)
            {
                value.Dispose();
            }
        }
    }
}
