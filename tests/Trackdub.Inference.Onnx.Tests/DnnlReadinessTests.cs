using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.Dnnl;
#if WINDOWS
using Trackdub.Inference.Onnx.WindowsMl;
#endif

namespace Trackdub.Inference.Onnx.Tests;

public sealed class DnnlReadinessTests
{
    [Fact]
    public void SmokeFixtureLoadsAndProducesExpectedOutput()
    {
#if WINDOWS
        WindowsMlOnnxRuntimeNativeResolver.EnsureInitialized();
#endif
        using var session = new InferenceSession(DnnlReadinessProbe.BuildMatMulOnnxModel());
        using var outputs = session.Run(
            [NamedOnnxValue.CreateFromTensor("x", new DenseTensor<float>(new float[] { 2, 3 }, [1, 2]))]);
        Assert.Equal(new float[] { 2, 3 }, Assert.Single(outputs).AsTensor<float>().ToArray());
    }
}
