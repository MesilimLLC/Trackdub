using Trackdub.Composition.Hardware;

namespace Trackdub.Composition.Tests.Hardware;

public sealed class HardwareTelemetrySamplerTests
{
    [Fact]
    public void ParseLinuxAvailableRamMb_UsesMemAvailableAndConvertsKiBToMiB()
    {
        string[] lines =
        [
            "MemTotal:       16384000 kB",
            "MemFree:         1024000 kB",
            "MemAvailable:    5242880 kB",
            "Buffers:          256000 kB"
        ];

        Assert.Equal(5120, HardwareTelemetrySampler.ParseLinuxAvailableRamMb(lines));
    }

    [Fact]
    public void ParseLinuxAvailableRamMb_ReturnsUnknownWhenMemAvailableIsMissingOrInvalid()
    {
        Assert.Null(HardwareTelemetrySampler.ParseLinuxAvailableRamMb(["MemTotal: 1024 kB"]));
        Assert.Null(HardwareTelemetrySampler.ParseLinuxAvailableRamMb(["MemAvailable: unknown kB"]));
    }
}
