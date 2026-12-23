using Trackdub.Inference.Onnx.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed class SepFormerSmokeInputTests
{
    [Fact]
    public void A_dynamic_waveform_input_gets_a_full_chunk() =>
        Assert.Equal([1, 64_000], OnnxExecutionProviderSmokeTester.ResolveSmokeInputDimensions("mix", [-1, -1]));

    [Fact]
    public void Other_dynamic_axes_stay_at_one() =>
        Assert.Equal([1, 1, 80], OnnxExecutionProviderSmokeTester.ResolveSmokeInputDimensions("input_ids", [-1, -1, 80]));
}
