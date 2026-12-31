using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Diarization;
using Trackdub.Inference.Onnx.NemotronDiarization;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Xunit;

namespace Trackdub.Inference.Onnx.Tests.NemotronDiarization;

public sealed class NemotronDiarizationEngineTests
{
    [Fact]
    public void ComputeChunkWindow_FirstChunkMiddleChunkAndTail_MatchesDinDeployContract()
    {
        const long totalSamples = 5_000 * NemotronDiarizationEngine.HopSamples; // 50s -> 5000 frames
        const int totalFrames = 5_000;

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

        NemotronDiarizationEngine.ChunkWindowSpec second =
            NemotronDiarizationEngine.ComputeChunkWindow(2720, totalFrames, totalSamples);
        long expectedBegin = (2720L * 160L) - 257L;
        Assert.Equal(expectedBegin, second.AudioReadStart);
        Assert.Equal(0, second.BufferWriteOffset);
        Assert.Equal(0L, second.BoundStart);
        Assert.Equal(totalSamples - expectedBegin, second.BoundEnd);
        Assert.Equal(totalSamples - expectedBegin, second.AudioReadLength);
        Assert.Equal(2280L, second.FeatureLength);
        Assert.Equal(304L, second.HistoryLength);
        Assert.Equal(2280, second.OutputFrameCount);
    }

    [Fact]
    public void DecodeTurns_EightSpeakersAndOverlap_PreservesAllEightSlotsAndOverlapFlag()
    {
        const int frames = 16;
        const int speakers = 8;
        float[] data = new float[frames * speakers];
        for (int s = 0; s < speakers; s++)
        {
            // Activate each speaker slot in its own 2-frame window.
            data[(s * 2) * speakers + s] = 0.9f;
            data[((s * 2) + 1) * speakers + s] = 0.8f;
        }

        // Overlap speaker 7 onto speaker 0's first frame.
        data[7] = 0.6f;

        var tensor = new DenseTensor<float>(data, [frames, speakers]);
        IReadOnlyList<DiarizedSpeakerTurn> turns = DiarizationTurnDecoder.DecodeTurns(
            tensor,
            durationSeconds: frames * NemotronDiarizationEngine.SecondsPerFrame,
            maxSupportedSpeakers: NemotronDiarizationEngine.MaxSupportedSpeakers,
            modelAlias: "nemotron-diar-test",
            fixedSecondsPerFrame: NemotronDiarizationEngine.SecondsPerFrame,
            mergeFragmentSpeakers: false,
            modelLabel: "Nemotron-3-Diarization");

        Assert.Equal(8, turns.Count);
        Assert.Equal(Enumerable.Range(0, 8).Select(i => $"spk_{i}"), turns.Select(t => t.SpeakerKey));
        Assert.True(turns[0].HasOverlap);
        Assert.All(turns.Skip(1), t => Assert.False(t.HasOverlap));
    }

    [Fact]
    public void DecodeFrameActivity_EightSpeakers_UsesFixedTenMillisecondStep()
    {
        const int frames = 4;
        const int speakers = 8;
        float[] data = new float[frames * speakers];
        data[0 * speakers + 2] = 0.9f;
        data[1 * speakers + 2] = 0.9f;
        data[1 * speakers + 6] = 0.7f;
        data[3 * speakers + 0] = 0.8f;

        var tensor = new DenseTensor<float>(data, [frames, speakers]);
        DiarizationFrameActivity? activity = DiarizationTurnDecoder.DecodeFrameActivity(
            tensor,
            durationSeconds: 0.04,
            maxSupportedSpeakers: NemotronDiarizationEngine.MaxSupportedSpeakers,
            fixedSecondsPerFrame: NemotronDiarizationEngine.SecondsPerFrame,
            modelLabel: "Nemotron-3-Diarization");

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
                maxSupportedSpeakers: NemotronDiarizationEngine.MaxSupportedSpeakers,
                modelAlias: "nemotron-diar-test",
                fixedSecondsPerFrame: NemotronDiarizationEngine.SecondsPerFrame,
                modelLabel: "Nemotron-3-Diarization"));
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
    public void CreateNemotronDiarizationInputs_ProducesExpectedFixedShapesAndTypes()
    {
        IReadOnlyDictionary<string, int[]> shapes = OnnxExecutionProviderSmokeTester.GetNemotronDiarizationProbeShapesForTesting();

        Assert.Equal([1, 486_753], shapes["samples"]);
        Assert.Equal([2], shapes["sample_bounds"]);
        Assert.Equal([1], shapes["feature_length"]);
        Assert.Equal([1, 304, 512], shapes["history"]);
        Assert.Equal([1, 264, 8], shapes["history_preds"]);
        Assert.Equal([1], shapes["history_length"]);
    }
}
