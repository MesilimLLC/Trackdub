using Trackdub.Infrastructure.Components.NvidiaAfx;

namespace Trackdub.Infrastructure.Tests.Components.NvidiaAfx;

public sealed class NvidiaAfxRuntimePackageGatesTests
{
    [Fact]
    public void IsDownloadable_RejectsPlaceholderManifestPackages()
    {
        var package = new NvidiaAfxRuntimePackage(
            Architecture: "ada",
            DownloadUrl: "https://example.invalid/trackdub/nvidia-afx/ada/runtime.zip",
            Sha256: "0000000000000000000000000000000000000000000000000000000000000000",
            SizeBytes: 0,
            RuntimeVersion: "0.0.0",
            LicenseUrl: NvidiaAfxIntegrationLicenseUrl(),
            ModelRelativePaths: ["models/denoiser_48k.nvam"],
            Distribution: "enabled");

        Assert.False(NvidiaAfxRuntimePackageGates.IsDownloadable(package));
        Assert.Contains("placeholder", NvidiaAfxRuntimePackageGates.DescribeBlocker(package), StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void IsDownloadable_AcceptsVerifiedHttpsPackageMetadata()
    {
        var package = new NvidiaAfxRuntimePackage(
            Architecture: "ada",
            DownloadUrl: "https://cdn.example.com/trackdub/nvidia-afx/ada/runtime.zip",
            Sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            SizeBytes: 1_048_576,
            RuntimeVersion: "1.2.3",
            LicenseUrl: NvidiaAfxIntegrationLicenseUrl(),
            ModelRelativePaths: ["models/denoiser_48k.nvam"],
            Distribution: "enabled");

        Assert.True(NvidiaAfxRuntimePackageGates.IsDownloadable(package));
    }

    [Theory]
    [InlineData("zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz")]
    [InlineData("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcd!!")]
    [InlineData("not-a-hash")]
    public void IsPlaceholderSha256_RejectsNonHexOrWrongLength(string sha256)
    {
        Assert.True(NvidiaAfxRuntimePackageGates.IsPlaceholderSha256(sha256));

        var package = new NvidiaAfxRuntimePackage(
            Architecture: "ada",
            DownloadUrl: "https://cdn.example.com/trackdub/nvidia-afx/ada/runtime.zip",
            Sha256: sha256,
            SizeBytes: 1_048_576,
            RuntimeVersion: "1.2.3",
            LicenseUrl: NvidiaAfxIntegrationLicenseUrl(),
            ModelRelativePaths: ["models/denoiser_48k.nvam"],
            Distribution: "enabled");

        Assert.False(NvidiaAfxRuntimePackageGates.IsDownloadable(package));
    }

    [Fact]
    public void IsDownloadable_RejectsPackagesWhoseDistributionIsNotEnabled()
    {
        var package = new NvidiaAfxRuntimePackage(
            Architecture: "ada",
            DownloadUrl: "https://cdn.example.com/trackdub/nvidia-afx/ada/runtime.zip",
            Sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            SizeBytes: 1_048_576,
            RuntimeVersion: "1.2.3",
            LicenseUrl: NvidiaAfxIntegrationLicenseUrl(),
            ModelRelativePaths: ["models/denoiser_48k.nvam"]);

        Assert.False(package.IsDistributionEnabled);
        Assert.False(NvidiaAfxRuntimePackageGates.IsDownloadable(package));
        Assert.Contains("redistribution rights not confirmed", NvidiaAfxRuntimePackageGates.DescribeBlocker(package), StringComparison.Ordinal);
        Assert.False(NvidiaAfxRuntimePackageGates.IsDownloadable(package with { Distribution = "disabled" }));
    }

    private static string NvidiaAfxIntegrationLicenseUrl() =>
        "https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/";
}
