using Trackdub.Inference.Runtime.Migraphx;
using Trackdub.Inference.Runtime.WinMlCatalog;

namespace Trackdub.Inference.Tests;

public sealed class AmdGpuDriverRequirementTests
{
    [Fact]
    public void MinimumDriverVersion_parses_to_expected_value()
    {
        Assert.True(Version.TryParse(AmdGpuProviderConstants.WindowsMinimumDriverVersion, out Version? parsed));
        Assert.Equal(AmdGpuProviderConstants.WindowsMinimumDriverVersionParsed, parsed);
    }

    [Fact]
    public void MinimumDriverVersion_matches_adrenalin_24_12_1_package_version()
    {
        // Adrenalin 24.12.1: AMD package version 24.20.33.01 (Windows Driver Store 32.0.12033.1030).
        Assert.Equal(new Version(24, 20, 33, 1), AmdGpuProviderConstants.WindowsMinimumDriverVersionParsed);
    }

    [Theory]
    [InlineData("24.20.33.01", true)]
    [InlineData("24.20.33.5", true)]
    [InlineData("24.30.31.03", true)]
    [InlineData("24.20.33.00", false)]
    [InlineData("24.10.99.99", false)]
    public void DriverVersion_or_later_comparison_package_namespace(string candidate, bool expected)
    {
        Assert.True(AmdDriverVersion.TryParse(candidate, out Version? actual));
        Assert.Equal(
            expected,
            AmdDriverVersion.MeetsMinimum(
                actual!,
                AmdGpuProviderConstants.WindowsMinimumDriverVersionParsed,
                AmdGpuProviderConstants.WindowsMinimumDriverStoreVersionParsed));
    }

    [Theory]
    [InlineData("32.0.12033.1030", true)]
    [InlineData("32.0.21013.9005", true)]
    [InlineData("32.0.12019.1028", false)]
    [InlineData("31.0.22013.1006", false)]
    public void DriverVersion_or_later_comparison_driver_store_namespace(string candidate, bool expected)
    {
        Assert.True(AmdDriverVersion.TryParse(candidate, out Version? actual));
        Assert.Equal(
            expected,
            AmdDriverVersion.MeetsMinimum(
                actual!,
                AmdGpuProviderConstants.WindowsMinimumDriverVersionParsed,
                AmdGpuProviderConstants.WindowsMinimumDriverStoreVersionParsed));
    }

    [Fact]
    public void DriverStore_minimum_matches_adrenalin_24_12_1()
    {
        Assert.Equal(new Version(32, 0, 12033, 1030), AmdGpuProviderConstants.WindowsMinimumDriverStoreVersionParsed);
        Assert.Equal(new Version(32, 0, 21013, 9005), MigraphxProviderConstants.WindowsRequiredAmdDriverStoreVersionParsed);
    }
}
