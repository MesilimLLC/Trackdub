using System.Diagnostics;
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

    [Fact]
    public void ReadWithDeadlineGivesUpWhenStdoutNeverCloses()
    {
        using Process process = StartShortLivedProcess();
        var neverCompletes = new TaskCompletionSource<string>();
        var elapsed = Stopwatch.StartNew();

        string? output = NvidiaComputeCapabilityProbe.ReadWithDeadline(
            process, neverCompletes.Task, TimeSpan.FromSeconds(3));

        Assert.Null(output);
        Assert.True(elapsed.Elapsed < TimeSpan.FromSeconds(20), $"took {elapsed.Elapsed}");
    }

    [Fact]
    public void ReadWithDeadlineReturnsOutputOfAProcessThatExitsCleanly()
    {
        using Process process = StartShortLivedProcess();

        string? output = NvidiaComputeCapabilityProbe.ReadWithDeadline(
            process, Task.FromResult("8.6\n"), TimeSpan.FromSeconds(30));

        Assert.Equal("8.6\n", output);
    }

    // 'dotnet --version' exists wherever these tests run and exits with code 0.
    private static Process StartShortLivedProcess() =>
        Process.Start(new ProcessStartInfo("dotnet", "--version")
        {
            RedirectStandardOutput = true,
            UseShellExecute = false,
            CreateNoWindow = true,
        }) ?? throw new InvalidOperationException("could not start dotnet");
}
