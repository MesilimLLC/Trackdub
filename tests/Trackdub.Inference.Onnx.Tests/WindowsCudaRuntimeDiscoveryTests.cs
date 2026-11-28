using Trackdub.Inference.Onnx.Runtime;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class WindowsCudaRuntimeDiscoveryTests
{
    [Fact]
    public void Extracts_cuda_major_from_a_versioned_cudnn_path()
    {
        string path = Path.Join("CUDNN", "v9.10", "bin", "13.4", "x64", "cudnn64_9.dll");

        Assert.Equal("13", WindowsCudaRuntimeDiscovery.ExtractCudaMajorFromCudnnPath(path));
    }

    [Fact]
    public void Unversioned_cudnn_path_carries_no_major()
    {
        string path = Path.Join("CUDNN", "v9.10", "bin", "x64", "cudnn64_9.dll");

        Assert.Null(WindowsCudaRuntimeDiscovery.ExtractCudaMajorFromCudnnPath(path));
    }

    [Fact]
    public void Chooses_the_cudnn_directory_matching_the_preferred_major()
    {
        string cuda13 = Path.Join("CUDNN", "v9.10", "bin", "13.4", "x64");
        string cuda12 = Path.Join("CUDNN", "v9.10", "bin", "12.9", "x64");

        Assert.Equal(cuda13, WindowsCudaRuntimeDiscovery.ChooseCuDnnDirectory([cuda12, cuda13], "13"));
    }
}
