using Trackdub.Cli;

namespace Trackdub.Sdk.Tests;

public sealed class EnrolledOverlapCommandTests
{
    [Fact]
    public void RescueOverlap_RequiresExplicitEnrollmentModelAndRegion()
    {
        var args = new[] { "rescue-overlap", "--project", "fixture.trackdub", "--model", "voxlock", "--speaker", Guid.NewGuid().ToString(), "--start-seconds", "1", "--end-seconds", "3" };
        Assert.Empty(Program.BuildRootCommand().Parse(args).Errors);
        Assert.NotEmpty(Program.BuildRootCommand().Parse(args[..^2]).Errors);
        Assert.NotEmpty(Program.BuildRootCommand().Parse(args.Select(s => s == "3" ? "1" : s).ToArray()).Errors);
    }

    [Theory]
    [InlineData("2", true)]
    [InlineData("3", true)]
    [InlineData("4", false)]
    public void BlindRescue_RequiresSupportedExplicitCount(string count, bool valid)
    {
        var args = new[] { "rescue-blind-overlap", "--project", "fixture.trackdub", "--model", "sepformer-libri3mix", "--source-count", count, "--start-seconds", "1", "--end-seconds", "3" };
        Assert.Equal(valid, Program.BuildRootCommand().Parse(args).Errors.Count == 0);
    }

    [Fact]
    public void Explicit_rescue_commands_support_audio_only_review_without_asr()
    {
        string speaker = Guid.NewGuid().ToString();
        Assert.Empty(Program.BuildRootCommand().Parse(["rescue-overlap", "--project", "fixture.trackdub", "--model", "voxlock", "--speaker", speaker, "--start-seconds", "1", "--end-seconds", "3", "--audio-only"]).Errors);
        Assert.Empty(Program.BuildRootCommand().Parse(["rescue-blind-overlap", "--project", "fixture.trackdub", "--model", "sepformer-libri3mix", "--source-count", "3", "--start-seconds", "1", "--end-seconds", "3", "--audio-only"]).Errors);
    }

    [Fact]
    public void Explicit_rescue_resolves_global_cpu_pin()
    {
        var parsed = Program.BuildRootCommand().Parse(["rescue-blind-overlap", "--project", "fixture.trackdub", "--model", "sepformer-libri3mix", "--source-count", "3", "--start-seconds", "1", "--end-seconds", "3", "--execution-provider", "cpu", "--require-execution-provider"]);
        Assert.Empty(parsed.Errors);
        Assert.True(CliParseHelpers.TryResolveExecutionProviderPin(parsed, out var provider, out bool require));
        Assert.Equal(Trackdub.Domain.ExecutionProviderKind.Cpu, provider);
        Assert.True(require);
    }
}
