using Trackdub.Domain;
using Trackdub.Infrastructure.Components;
namespace Trackdub.Infrastructure.Tests.Components;

public sealed class ComponentPackageGatesTests
{
    private static ComponentPackageFile Pkg(string sha, long size, string url = "https://packages.test/x.zip") =>
        new("x", "libs", "linux", "x64", null, url, sha, size, 1, "1.0", "https://l", Distribution: ComponentPackageFile.DistributionEnabled);
    [Fact]
    public void Placeholder_IsNotDownloadable_AndSaysNotPublished()
    {
        ComponentPackageFile p = Pkg(new string('0', 64), 0);
        Assert.False(ComponentPackageGates.IsDownloadable(p));
        Assert.Equal("package not yet published (SHA-256/size are placeholders)", ComponentPackageGates.DescribeBlocker(p));
    }
    [Fact]
    public void ZeroSizeWithRealHash_IsNotDownloadable()
    {
        ComponentPackageFile p = Pkg(new string('a', 64), 0);
        Assert.False(ComponentPackageGates.IsDownloadable(p));
        Assert.Contains("not yet published", ComponentPackageGates.DescribeBlocker(p), StringComparison.Ordinal);
    }
    [Fact]
    public void PlaceholderUrl_IsNotDownloadable()
    {
        ComponentPackageFile p = Pkg(new string('a', 64), 10, "https://example.invalid/x.zip");
        Assert.False(ComponentPackageGates.IsDownloadable(p));
        Assert.Contains("download URL", ComponentPackageGates.DescribeBlocker(p), StringComparison.Ordinal);
    }
    [Fact]
    public void DisabledDistribution_IsNotDownloadable_EvenWhenPublished()
    {
        ComponentPackageFile p = Pkg(new string('a', 64), 10) with { Distribution = ComponentPackageFile.DistributionDisabled };
        Assert.False(ComponentPackageGates.IsDownloadable(p));
        Assert.Equal("package 'x' distribution disabled: redistribution rights not confirmed", ComponentPackageGates.DescribeBlocker(p));
    }

    [Fact]
    public void PackageWithoutDistribution_DefaultsToDisabled()
    {
        var p = new ComponentPackageFile("x", "libs", "linux", "x64", null, "https://cdn.test/x.zip", new string('a', 64), 10, 1, "1.0", "https://l");
        Assert.False(p.IsDistributionEnabled);
        Assert.False(ComponentPackageGates.IsDownloadable(p));
    }

    [Fact]
    public void PublishedPackage_IsDownloadable() =>
        Assert.True(ComponentPackageGates.IsDownloadable(Pkg(new string('a', 64), 10)));
}
