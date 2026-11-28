using System.Diagnostics;
using Trackdub.Inference.Onnx.NativeCudaTensorRt;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class CudaEpProbeRunnerTests
{
    // A probe that outlives the worker can hold a CUDA context while a replacement worker starts.
    [Fact]
    public void Probe_process_is_tied_to_the_lifetime_of_its_parent()
    {
        ProcessStartInfo startInfo = CudaEpProbeRunner.CreateStartInfo("worker");

        Assert.True(startInfo.KillOnParentExit);
    }
}
