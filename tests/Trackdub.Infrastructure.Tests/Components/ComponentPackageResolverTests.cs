using Trackdub.Domain;
using Trackdub.Infrastructure.Components;
namespace Trackdub.Infrastructure.Tests.Components;

public sealed class ComponentPackageResolverTests
{
    private static readonly (string Os, string Arch, int[] Sms)[] Rows =
    [
        ("windows", "x64", [75, 86, 89, 100]),
        ("windows", "arm64", [121]),
        ("linux", "x64", [75, 80, 86, 89, 90, 100, 120]),
    ];
    private static List<ComponentPackageFile> Catalog()
    {
        List<ComponentPackageFile> list = [];
        foreach ((string os, string arch, int[] sms) in Rows)
        {
            list.Add(Pkg($"lib_{os}_{arch}", ComponentPackageFile.LibsRole, os, arch, null));
            foreach (int sm in sms)
            {
                list.Add(Pkg($"models_{os}_{arch}_sm{sm}", ComponentPackageFile.ModelsRole, os, arch, sm));
            }
        }
        return list;
    }
    private static ComponentPackageFile Pkg(string id, string role, string os, string arch, int? sm) =>
        new(id, role, os, arch, sm, $"https://downloads.trackdub.com/{id}.zip", new string('0', 64), 0, 1, "1.2.1.0", "https://l");
    public static TheoryData<string, string, int> PublishedRows()
    {
        var data = new TheoryData<string, string, int>();
        foreach ((string os, string arch, int[] sms) in Rows)
        {
            foreach (int sm in sms)
            {
                data.Add(os, arch, sm);
            }
        }
        return data;
    }
    [Theory]
    [MemberData(nameof(PublishedRows))]
    public void Resolve_MatchesEveryPublishedRow(string os, string arch, int sm)
    {
        ComponentPackageResolution result = ComponentPackageResolver.Resolve(Catalog(), new HostPlatform(os, arch), [sm]);
        Assert.True(result.IsSuccess);
        Assert.Equal($"lib_{os}_{arch}", result.Libs!.PackageId);
        Assert.Equal($"models_{os}_{arch}_sm{sm}", result.Models!.PackageId);
    }
    [Fact]
    public void Resolve_WindowsSm120_HasNoPackage()
    {
        ComponentPackageResolution result = ComponentPackageResolver.Resolve(Catalog(), new HostPlatform("windows", "x64"), [120]);
        Assert.Equal(ComponentPackageResolutionFailure.NoPackageForGpu, result.Failure);
        Assert.Equal([120], result.DetectedSms);
        Assert.Equal([75, 86, 89, 100], result.AvailableSms);
    }
    [Fact]
    public void Resolve_WindowsSm120_UsesTheSm100PackageThatListsItAsCompatible()
    {
        List<ComponentPackageFile> catalog = [.. Catalog().Select(p =>
            p.PackageId == "models_windows_x64_sm100" ? p with { CompatibleSms = [120] } : p)];

        ComponentPackageResolution result = ComponentPackageResolver.Resolve(catalog, new HostPlatform("windows", "x64"), [120]);

        Assert.True(result.IsSuccess);
        Assert.Equal("models_windows_x64_sm100", result.Models!.PackageId);
        Assert.Equal([75, 86, 89, 100, 120], result.AvailableSms);
    }

    [Fact]
    public void Resolve_PrefersThePackageBuiltForTheSmOverOneListingItAsCompatible()
    {
        List<ComponentPackageFile> catalog = [.. Catalog().Select(p =>
            p.PackageId == "models_linux_x64_sm100" ? p with { CompatibleSms = [120] } : p)];

        ComponentPackageResolution result = ComponentPackageResolver.Resolve(catalog, new HostPlatform("linux", "x64"), [120]);

        Assert.Equal("models_linux_x64_sm120", result.Models!.PackageId);
    }

    [Fact]
    public void Resolve_DoesNotFallBackToAnotherSm()
    {
        List<ComponentPackageFile> catalog = [.. Catalog().Where(p => p.Sm is null or 75 or 89 || p.Os != "windows" || p.Arch != "x64")];
        ComponentPackageResolution result = ComponentPackageResolver.Resolve(catalog, new HostPlatform("windows", "x64"), [86]);
        Assert.Equal(ComponentPackageResolutionFailure.NoPackageForGpu, result.Failure);
        Assert.Equal([75, 89], result.AvailableSms);
    }
    [Fact]
    public void Resolve_TriesDetectedSmsInOrder()
    {
        ComponentPackageResolution result = ComponentPackageResolver.Resolve(Catalog(), new HostPlatform("windows", "x64"), [120, 89]);
        Assert.Equal(89, result.Models!.Sm);
    }
    [Theory]
    [InlineData("macos", "arm64")]
    [InlineData("windows", "x86")]
    public void Resolve_UnsupportedPlatform(string os, string arch)
    {
        ComponentPackageResolution result = ComponentPackageResolver.Resolve(Catalog(), new HostPlatform(os, arch), [86]);
        Assert.Equal(ComponentPackageResolutionFailure.UnsupportedPlatform, result.Failure);
    }
    [Fact]
    public void Resolve_NoSm_ReportsNoNvidiaGpu()
    {
        ComponentPackageResolution result = ComponentPackageResolver.Resolve(Catalog(), new HostPlatform("linux", "x64"), []);
        Assert.Equal(ComponentPackageResolutionFailure.NoNvidiaGpu, result.Failure);
        Assert.False(result.IsSuccess);
        Assert.Empty(result.Packages);
    }
}
