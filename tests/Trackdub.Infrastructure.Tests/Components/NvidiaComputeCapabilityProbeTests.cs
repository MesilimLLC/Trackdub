using Trackdub.Infrastructure.Components;
namespace Trackdub.Infrastructure.Tests.Components;
public sealed class NvidiaComputeCapabilityProbeTests
{
    private static NvidiaComputeCapabilityProbe Probe(Func<string?> runner, string? env = null) =>
        new(runner, _ => env);
    [Fact]
    public void ParsesDistinctDescending() =>
        Assert.Equal([121, 86, 75], Probe(() => "8.6\r\n7.5\n12.1\n8.6\n").DetectSmVersions());
    [Fact]
    public void EnvOverrideWins() =>
        Assert.Equal([89], Probe(() => throw new InvalidOperationException("must not run"), "89").DetectSmVersions());
    [Fact]
    public void EnvOverrideAcceptsDottedForm() =>
        Assert.Equal([86], Probe(() => null, "8.6").DetectSmVersions());
    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("N/A")]
    public void UnavailableOutputIsEmpty(string? output) =>
        Assert.Empty(Probe(() => output).DetectSmVersions());
    [Fact]
    public void RunnerFailureIsEmpty() =>
        Assert.Empty(Probe(() => throw new System.ComponentModel.Win32Exception("not found")).DetectSmVersions());
}
