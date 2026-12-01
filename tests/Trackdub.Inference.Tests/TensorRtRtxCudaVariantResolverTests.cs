using Trackdub.Contracts.ApplicationContracts;

namespace Trackdub.Inference.Tests;

public sealed class TensorRtRtxCudaVariantResolverTests
{
    private const string Override = TensorRtRtxCudaVariantResolver.OverrideEnvironmentVariable;

    [Theory]
    [InlineData(13000, "cu13")]
    [InlineData(13020, "cu13")]
    [InlineData(12090, "cu12")]
    [InlineData(12080, "cu12")]
    public void Follows_the_driver_cuda_major(int driverVersion, string expected)
    {
        TensorRtRtxCudaVariantResolution resolution = TensorRtRtxCudaVariantResolver.Resolve(null, driverVersion);

        Assert.Equal(expected, resolution.Variant);
        Assert.Equal(driverVersion / 1000, resolution.DriverCudaMajor);
    }

    [Fact]
    public void Assumes_cu13_when_the_driver_does_not_answer()
    {
        TensorRtRtxCudaVariantResolution resolution = TensorRtRtxCudaVariantResolver.Resolve(null, null);

        Assert.Equal("cu13", resolution.Variant);
        Assert.Null(resolution.DriverCudaMajor);
        Assert.Contains("could not be queried", resolution.Detail, StringComparison.Ordinal);
    }

    [Fact]
    public void Forced_cu13_falls_back_to_cu12_on_a_cuda_12_driver()
    {
        TensorRtRtxCudaVariantResolution resolution = TensorRtRtxCudaVariantResolver.Resolve("cu13", 12090);

        Assert.Equal("cu12", resolution.Variant);
        Assert.Equal(12, resolution.DriverCudaMajor);
        Assert.Contains($"{Override}=cu13 ignored", resolution.Detail, StringComparison.Ordinal);
        Assert.Contains("CUDA 12.9", resolution.Detail, StringComparison.Ordinal);
    }

    [Fact]
    public void Forced_cu12_is_honoured_on_a_cuda_13_driver_and_reports_the_driver()
    {
        TensorRtRtxCudaVariantResolution resolution = TensorRtRtxCudaVariantResolver.Resolve(" CU12 ", 13000);

        Assert.Equal("cu12", resolution.Variant);
        Assert.Equal(13, resolution.DriverCudaMajor);
        Assert.Contains("forced to cu12", resolution.Detail, StringComparison.Ordinal);
    }

    [Fact]
    public void Forced_variant_is_honoured_when_the_driver_does_not_answer()
    {
        TensorRtRtxCudaVariantResolution resolution = TensorRtRtxCudaVariantResolver.Resolve("cu13", null);

        Assert.Equal("cu13", resolution.Variant);
        Assert.Null(resolution.DriverCudaMajor);
    }

    [Fact]
    public void Reports_an_unrecognized_override_and_follows_the_driver()
    {
        TensorRtRtxCudaVariantResolution resolution = TensorRtRtxCudaVariantResolver.Resolve("cuda13", 12090);

        Assert.Equal("cu12", resolution.Variant);
        Assert.Contains("Ignored unrecognized", resolution.Detail, StringComparison.Ordinal);
    }
}
