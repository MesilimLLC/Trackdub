using Trackdub.Inference.Onnx.Runtime;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class WindowsCudaRuntimeDiscoveryTests
{
    private static readonly string Cuda13 = Path.Join("CUDNN", "v9.10", "bin", "13.0", "x64");
    private static readonly string Cuda12 = Path.Join("CUDNN", "v9.10", "bin", "12.9", "x64");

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
    public void Chooses_the_cudnn_directory_matching_the_newest_toolkit_major()
    {
        Assert.Equal(Cuda13, WindowsCudaRuntimeDiscovery.ChooseCuDnnDirectory([Cuda12, Cuda13], [13, 12], driverCudaMajor: 13));
    }

    [Fact]
    public void Side_by_side_toolkits_pair_on_cuda_12_under_a_cuda_12_driver()
    {
        Assert.Equal(Cuda12, WindowsCudaRuntimeDiscovery.ChooseCuDnnDirectory([Cuda12, Cuda13], [12], driverCudaMajor: 12));
    }

    [Fact]
    public void Never_chooses_a_cudnn_built_for_a_cuda_major_above_the_driver()
    {
        Assert.Null(WindowsCudaRuntimeDiscovery.ChooseCuDnnDirectory([Cuda13], [], driverCudaMajor: 12));
    }

    [Fact]
    public void Falls_back_to_the_next_toolkit_major_that_has_a_matching_cudnn()
    {
        Assert.Equal(Cuda12, WindowsCudaRuntimeDiscovery.ChooseCuDnnDirectory([Cuda12], [13, 12], driverCudaMajor: 13));
    }

    [Fact]
    public void Prefers_an_unversioned_cudnn_over_one_targeting_a_missing_runtime()
    {
        string unversioned = Path.Join("CUDNN", "v9.10", "bin", "x64");

        Assert.Equal(unversioned, WindowsCudaRuntimeDiscovery.ChooseCuDnnDirectory([Cuda12, unversioned], [13], driverCudaMajor: 13));
    }

    [Fact]
    public void Refuses_a_cudnn_whose_runtime_is_not_installed()
    {
        Assert.Null(WindowsCudaRuntimeDiscovery.ChooseCuDnnDirectory([Cuda12], [13], driverCudaMajor: 13));
    }

    [Fact]
    public void Chooses_nothing_when_no_cuda_runtime_is_reachable()
    {
        string unversioned = Path.Join("CUDNN", "v9.10", "bin", "x64");

        Assert.Null(WindowsCudaRuntimeDiscovery.ChooseCuDnnDirectory([Cuda12, unversioned], [], driverCudaMajor: 12));
        Assert.Null(WindowsCudaRuntimeDiscovery.ChooseCuDnnDirectory([Cuda12], [], driverCudaMajor: null));
    }

    [Fact]
    public void Orders_cudnn_versions_numerically()
    {
        string older = Path.Join("CUDNN", "v9.8", "bin", "13.0", "x64");
        string newer = Path.Join("CUDNN", "v9.10", "bin", "13.0", "x64");

        Assert.Equal(newer, WindowsCudaRuntimeDiscovery.ChooseCuDnnDirectory([older, newer], [13], driverCudaMajor: 13));
    }

    [Theory]
    [InlineData("cudart64_13", 13)]
    [InlineData("cudart64_12", 12)]
    [InlineData("cudart64_110", 11)]
    [InlineData("cudart64_102", 10)]
    [InlineData("cudart64_92", 9)]
    [InlineData("cudart64_90", 9)]
    [InlineData("cudart64_80", 8)]
    [InlineData("cudart64_", null)]
    [InlineData("cudart32_12", null)]
    public void Parses_the_cuda_major_from_cudart_names(string name, int? expected)
    {
        Assert.Equal(expected, WindowsCudaRuntimeDiscovery.ParseCudartMajor(name));
    }

    [Fact]
    public void Drops_toolkit_bins_newer_than_the_driver_or_older_than_cudnn_9_supports()
    {
        string root = Directory.CreateTempSubdirectory("trackdub-cuda-").FullName;
        try
        {
            string bin13 = CreateBin(root, "v13.0", "cudart64_13.dll");
            string bin12 = CreateBin(root, "v12.9", "cudart64_12.dll");
            string legacy = CreateBin(root, "v9.2", "cudart64_92.dll");

            Assert.Equal([bin12], WindowsCudaRuntimeDiscovery.FilterToolkitBinsForDriver([bin13, bin12, legacy], driverCudaMajor: 12));
            Assert.Equal([bin13, bin12], WindowsCudaRuntimeDiscovery.FilterToolkitBinsForDriver([bin13, bin12, legacy], driverCudaMajor: 13));
            Assert.Equal([bin13, bin12], WindowsCudaRuntimeDiscovery.FilterToolkitBinsForDriver([bin13, bin12, legacy], driverCudaMajor: null));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Above_driver_cudnn_is_refused_even_when_every_toolkit_was_filtered_out()
    {
        Assert.Null(WindowsCudaRuntimeDiscovery.ChooseCuDnnDirectory([Cuda13, Path.Join("CUDNN", "v9.12", "bin", "13.2", "x64")], [], driverCudaMajor: 12));
    }

    [Fact]
    public void Runtimes_on_the_search_path_count_toward_pairing_and_respect_the_driver_cap()
    {
        string root = Directory.CreateTempSubdirectory("trackdub-cuda-").FullName;
        try
        {
            string toolkit12 = CreateBin(root, "v12.9", "cudart64_12.dll");
            string pathRuntime13 = CreateBin(root, "custom13", "cudart64_13.dll");
            string missing = Path.Join(root, "does-not-exist");

            Assert.Equal([13, 12], WindowsCudaRuntimeDiscovery.RunnableRuntimeMajors([toolkit12], [pathRuntime13, missing], driverCudaMajor: 13));
            Assert.Equal([12], WindowsCudaRuntimeDiscovery.RunnableRuntimeMajors([toolkit12], [pathRuntime13], driverCudaMajor: 12));
            Assert.Equal(
                Cuda13,
                WindowsCudaRuntimeDiscovery.ChooseCuDnnDirectory(
                    [Cuda13],
                    WindowsCudaRuntimeDiscovery.RunnableRuntimeMajors([toolkit12], [pathRuntime13], driverCudaMajor: 13),
                    driverCudaMajor: 13));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Keeps_a_bin_holding_both_cuda_12_and_13_runtimes_under_a_cuda_12_driver()
    {
        string root = Directory.CreateTempSubdirectory("trackdub-cuda-").FullName;
        try
        {
            string mixed = CreateBin(root, "acquired", "cudart64_12.dll");
            File.WriteAllBytes(Path.Join(mixed, "cudart64_13.dll"), []);

            Assert.Equal([mixed], WindowsCudaRuntimeDiscovery.FilterToolkitBinsForDriver([mixed], driverCudaMajor: 12));
            Assert.Equal([12], WindowsCudaRuntimeDiscovery.RunnableRuntimeMajors([mixed], [], driverCudaMajor: 12));
            Assert.Equal(Cuda12, WindowsCudaRuntimeDiscovery.ChooseCuDnnDirectory([Cuda12, Cuda13], [12], driverCudaMajor: 12));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Legacy_cuda_runtimes_never_pair_with_cudnn_9()
    {
        string root = Directory.CreateTempSubdirectory("trackdub-cuda-").FullName;
        try
        {
            string legacy = CreateBin(root, "v9.2", "cudart64_92.dll");
            string unversioned = Path.Join("CUDNN", "v9.10", "bin", "x64");

            List<int> majors = WindowsCudaRuntimeDiscovery.RunnableRuntimeMajors([legacy], [], driverCudaMajor: 12);

            Assert.Empty(majors);
            Assert.Null(WindowsCudaRuntimeDiscovery.ChooseCuDnnDirectory([unversioned], majors, driverCudaMajor: 12));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private static string CreateBin(string root, string version, string cudart)
    {
        string bin = Path.Join(root, version, "bin", "x64");
        Directory.CreateDirectory(bin);
        File.WriteAllBytes(Path.Join(bin, cudart), []);
        return bin;
    }
}
