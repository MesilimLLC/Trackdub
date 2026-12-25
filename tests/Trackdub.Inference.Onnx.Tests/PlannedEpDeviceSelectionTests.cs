using System.Runtime.Versioning;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Runtime;

namespace Trackdub.Inference.Onnx.Tests;

/// <summary>Two identical cards share vendor and device ids, so only the adapter address tells them apart.</summary>
public sealed class PlannedEpDeviceSelectionTests
{
    private static readonly GpuAdapterAddress?[] TwoLuids = [new(10, null), new(20, null)];
    private static readonly GpuAdapterAddress?[] TwoBuses = [new(null, "0000:01:00.0"), new(null, "0000:0a:00.0")];

    [Theory]
    [InlineData(10L, 0)]
    [InlineData(20L, 1)]
    public void IdenticalCards_BindThePlannedLuid(long plannedLuid, int expected)
    {
        int chosen = OnnxExecutionSessionFactory.ChooseEpDevice(TwoLuids, new(plannedLuid, null), out string? failure);

        Assert.Equal(expected, chosen);
        Assert.Null(failure);
    }

    [Fact]
    public void IdenticalCards_BindThePlannedPciAddressIgnoringCase()
    {
        int chosen = OnnxExecutionSessionFactory.ChooseEpDevice(TwoBuses, new(null, "0000:0A:00.0"), out _);

        Assert.Equal(1, chosen);
    }

    [Fact]
    public void IdenticalCards_WithoutPlannedIdentityAreRefused()
    {
        int chosen = OnnxExecutionSessionFactory.ChooseEpDevice(TwoLuids, planned: null, out string? failure);

        Assert.Equal(-1, chosen);
        Assert.Contains("indistinguishable", failure, StringComparison.Ordinal);
    }

    [Theory]
    [MemberData(nameof(UnidentifiableMatches))]
    public void IdenticalCards_AreRefusedUnlessExactlyOneHasThePlannedAddress(string firstLuid, string secondLuid)
    {
        GpuAdapterAddress?[] matches = [Luid(firstLuid), Luid(secondLuid)];

        int chosen = OnnxExecutionSessionFactory.ChooseEpDevice(matches, new(20, null), out string? failure);

        Assert.Equal(-1, chosen);
        Assert.Contains("planned adapter", failure, StringComparison.Ordinal);
    }

    public static TheoryData<string, string> UnidentifiableMatches => new()
    {
        { "", "" },
        { "10", "30" },
        { "10", "" },
        { "20", "20" },
    };

    [Fact]
    public void OrtLuidWithTheHighBitSetMatchesTheSignedPlannedLuid()
    {
        GpuAdapterAddress?[] matches = [Luid("1"), Luid(ulong.MaxValue.ToString(System.Globalization.CultureInfo.InvariantCulture))];

        int chosen = OnnxExecutionSessionFactory.ChooseEpDevice(matches, new(-1L, null), out _);

        Assert.Equal(1, chosen);
    }

    [Fact]
    public void SingleMatchNeedsNoIdentity()
    {
        int chosen = OnnxExecutionSessionFactory.ChooseEpDevice([null], planned: null, out string? failure);

        Assert.Equal(0, chosen);
        Assert.Null(failure);
    }

    [Fact]
    public void NoMatchIsRefused()
    {
        int chosen = OnnxExecutionSessionFactory.ChooseEpDevice([], new(10, null), out string? failure);

        Assert.Equal(-1, chosen);
        Assert.Contains("did not expose", failure, StringComparison.Ordinal);
    }

    [Fact]
    public void RequestLuidNamesThePlannedAdapter()
    {
        var request = Request() with { AdapterLuid = 20, DeviceIndex = 1 };

        Assert.Equal(new GpuAdapterAddress(20, null), OnnxExecutionSessionFactory.PlannedAdapterOf(request));
    }

    [Fact]
    public void RequestWithoutLuidOrIndexNamesNoAdapter() =>
        Assert.Null(OnnxExecutionSessionFactory.PlannedAdapterOf(Request()));

    // Runs on every OS against the fake reader; the platform attribute only satisfies CA1416.
    [Theory]
    [SupportedOSPlatform("linux")]
    [InlineData(0, 0x10deu, 0x2684u, "0000:01:00.0")]
    [InlineData(1, 0x10deu, 0x2684u, "0000:0a:00.0")]
    [InlineData(2, 0x10deu, 0x2684u, null)]
    [InlineData(-1, 0x10deu, 0x2684u, null)]
    [InlineData(null, 0x10deu, 0x2684u, null)]
    [InlineData(1, 0x1002u, 0x2684u, null)]
    [InlineData(1, 0x10deu, 0x744cu, null)]
    public void LinuxDeviceIndexNamesThePciAddressOfTheSameScan(
        int? deviceIndex, uint vendorId, uint deviceId, string? expected)
    {
        var sysfs = new TwoIdenticalNvidiaCards("0000:01:00.0", "0000:0a:00.0");

        Assert.Equal(expected, LinuxPciDeviceScanner.GpuAddressAt(sysfs, deviceIndex, vendorId, deviceId));
    }

    [Fact]
    [SupportedOSPlatform("linux")]
    public void LinuxGpuNumberingFollowsPciAddressNotDirectoryOrder()
    {
        var sysfs = new TwoIdenticalNvidiaCards("0000:0a:00.0", "0000:01:00.0");

        Assert.Equal(
            ["0000:01:00.0", "0000:0a:00.0"],
            LinuxPciDeviceScanner.EnumerateGpus(sysfs).Select(static gpu => gpu.Address));
        Assert.Equal("0000:01:00.0", LinuxPciDeviceScanner.GpuAddressAt(sysfs, 0, 0x10de, 0x2684));
        Assert.Equal("0000:0a:00.0", LinuxPciDeviceScanner.GpuAddressAt(sysfs, 1, 0x10de, 0x2684));
    }

    [Theory]
    [SupportedOSPlatform("linux")]
    [InlineData("0x8086", "0x1002", false, "AMD")]
    [InlineData("0x10de", "0x1002", false, "AMD")]
    [InlineData("0x10de", "0x1002", true, "AMD")]
    [InlineData("0x8086", "0x10de", false, "Intel")]
    [InlineData("0x10de", "0x8086", false, "Intel")]
    [InlineData("0x8086", "0x10de", true, "NVIDIA")]
    [InlineData("0x1a03", "0x10de", false, "NVIDIA")]
    [InlineData("0x1a03", "0x8086", false, "Intel")]
    [InlineData("0x8086", "0x1a03", false, "Intel")]
    [InlineData("0x1a03", "0x1a03", false, "Unknown")]
    public void LinuxFallbackVendorNameFavorsAUsableGpuOverPciAddress(
        string lowAddressVendor, string highAddressVendor, bool nvidiaDriverLoaded, string expected)
    {
        var sysfs = new DisplayControllers(
            ("0000:03:00.0", highAddressVendor),
            ("0000:00:02.0", lowAddressVendor))
        {
            NvidiaDriverLoaded = nvidiaDriverLoaded,
        };

        Assert.Equal(expected, LinuxPciDeviceScanner.DetectPrimaryVendorName(sysfs));
    }

    private static GpuAdapterAddress? Luid(string value) =>
        GpuAdapterAddress.FromOrtDeviceMetadata(
            value.Length == 0 ? [] : new Dictionary<string, string> { ["LUID"] = value });

    private static OnnxExecutionSessionFactory.SessionOptionsRequest Request() =>
        new(ExecutionProviderKind.TensorRTRtx, WindowsMlExecutionDevicePolicy.Explicit);

    [SupportedOSPlatform("linux")]
    private sealed class TwoIdenticalNvidiaCards(params string[] addresses) : ISysfsReader
    {
        private const string PciBase = "/sys/bus/pci/devices";

        public IEnumerable<string> EnumerateDirectories(string path) =>
            path == PciBase ? addresses.Select(static address => $"{PciBase}/{address}") : [];

        public bool DirectoryExists(string path) => path == PciBase;

        public bool FileExists(string path) => ReadAllText(path) is not null;

        public string? ReadAllText(string path) => Path.GetFileName(path) switch
        {
            "class" => "0x030000",
            "vendor" => "0x10de",
            "device" => "0x2684",
            _ => null,
        };
    }

    [SupportedOSPlatform("linux")]
    private sealed class DisplayControllers(params (string Address, string VendorId)[] cards) : ISysfsReader
    {
        private const string PciBase = "/sys/bus/pci/devices";

        public IEnumerable<string> EnumerateDirectories(string path) =>
            path == PciBase ? cards.Select(static card => $"{PciBase}/{card.Address}") : [];

        public bool NvidiaDriverLoaded { get; init; }

        public bool DirectoryExists(string path) =>
            path == PciBase || (NvidiaDriverLoaded && path == "/proc/driver/nvidia/gpus");

        public bool FileExists(string path) => ReadAllText(path) is not null;

        public string? ReadAllText(string path) => Path.GetFileName(path) switch
        {
            "class" => "0x030000",
            "vendor" => cards.Where(card => path == Path.Join($"{PciBase}/{card.Address}", "vendor"))
                .Select(static card => card.VendorId)
                .FirstOrDefault(),
            _ => null,
        };
    }
}
