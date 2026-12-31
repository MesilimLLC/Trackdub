using Trackdub.Cli;

namespace Trackdub.Sdk.Tests;

public sealed class ReviewedModelCommandTests
{
    [Theory]
    [InlineData("metrika-face-medium")]
    [InlineData("metrika-face-small")]
    public void FacePreview_RequiresExactRevisionAndPinnedModel(string alias)
    {
        var args = new[] { "face-detect", "--project", "fixture.trackdub", "--revision", Guid.NewGuid().ToString(), "--frame-pts", "1200", "--model", alias };
        Assert.Empty(Program.BuildRootCommand().Parse(args).Errors);
        Assert.NotEmpty(Program.BuildRootCommand().Parse(args[..^2]).Errors);
        Assert.NotEmpty(Program.BuildRootCommand().Parse(args.Select(s => s == "1200" ? "-1" : s).ToArray()).Errors);
    }

    [Fact]
    public void VisualRescue_RequiresExplicitReviewedTargetAndModel()
    {
        var args = new[] { "rescue-visual-overlap", "--project", "fixture.trackdub", "--revision", Guid.NewGuid().ToString(), "--speaker", Guid.NewGuid().ToString(), "--track", Guid.NewGuid().ToString(), "--start-pts", "1200", "--end-pts", "2400", "--model", "av-mossformer2" };
        Assert.Empty(Program.BuildRootCommand().Parse(args).Errors);
        Assert.NotEmpty(Program.BuildRootCommand().Parse(args[..^2]).Errors);
        Assert.NotEmpty(Program.BuildRootCommand().Parse(args.Select(s => s == "2400" ? "1200" : s).ToArray()).Errors);
    }
}
