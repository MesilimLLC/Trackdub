using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.SortFormer;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class SortFormerFrameActivityTests
{
    [Fact]
    public void RetainsSimultaneousSlotSetsBetweenDominantTurns()
    {
        float[] probabilities =
        [
            .8f, .1f, .1f, .1f,
            .8f, .6f, .1f, .1f,
            .8f, .6f, .1f, .1f,
            .8f, .6f, .7f, .5f,
            .1f, .1f, .1f, .1f,
            .8f, .1f, .1f, .1f
        ];
        var activity = SortFormerDiarizationEngine.DecodeFrameActivity(
            new DenseTensor<float>(probabilities, [1, 6, 4]), 6)!;
        Assert.Equal(4, activity.SlotCount);
        Assert.Equal(6, activity.FrameCount);
        Assert.Equal(.5f, activity.Threshold);
        Assert.Collection(activity.Spans,
            s => { Assert.Equal((0d, 1d), (s.StartSeconds, s.EndSeconds)); Assert.Equal([0], s.ActiveSlots); },
            s => { Assert.Equal((1d, 3d), (s.StartSeconds, s.EndSeconds)); Assert.Equal([0, 1], s.ActiveSlots); },
            s => { Assert.Equal((3d, 4d), (s.StartSeconds, s.EndSeconds)); Assert.Equal([0, 1, 2, 3], s.ActiveSlots); },
            s => { Assert.Equal((4d, 5d), (s.StartSeconds, s.EndSeconds)); Assert.Empty(s.ActiveSlots); },
            s => { Assert.Equal((5d, 6d), (s.StartSeconds, s.EndSeconds)); Assert.Equal([0], s.ActiveSlots); });
    }

    [Fact]
    public void EmptyOrInvalidEvidenceDoesNotLookLikeAnAllSilentRecording()
    {
        Assert.Null(SortFormerDiarizationEngine.DecodeFrameActivity(new DenseTensor<float>(Array.Empty<float>(), [0, 4]), 10));
        // SortFormer tolerates a non-finite cell as silence (per-cell, not per-frame):
        // slot 0 stays active while the NaN slot reads silent.
        var nanActivity = SortFormerDiarizationEngine.DecodeFrameActivity(
            new DenseTensor<float>(new float[] { .9f, float.NaN }, [1, 2]), 1);
        Assert.NotNull(nanActivity);
        Assert.Collection(nanActivity.Spans,
            s => { Assert.Equal((0d, 1d), (s.StartSeconds, s.EndSeconds)); Assert.Equal([0], s.ActiveSlots); });
        Assert.Throws<InvalidOperationException>(() => SortFormerDiarizationEngine.DecodeFrameActivity(
            new DenseTensor<float>(new float[] { 1.01f, .2f }, [1, 2]), 1));
    }
}
