using System.Security.Cryptography;
using System.Text;
using Trackdub.Application.SemanticPrompts;
using Trackdub.Domain.SemanticPrompts;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.Tests;

public sealed class SemanticCaptionAdapterTests
{
    private static readonly VisualSourceKey Source = new(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
        0, 1, 90000, 0, 90000, 640, 360, 0, 1, 1, "display-v1");

    [Fact]
    public void ParsesActualCaptionAndDetectionOutputShapesIntoSharedPlan()
    {
        byte[] audio = Encoding.UTF8.GetBytes("""{"cands":["a man is speaking while music plays in the background"],"tags":[["Speech","Music"]]}""");
        byte[] detection = Encoding.UTF8.GetBytes("""{"<OD>":{"bboxes":[[100,20,500,359],[220,40,300,125]],"labels":["man","human face"]}}""");
        var audioEvidence = SemanticCaptionAdapters.ParseCoNeTTE(audio, Source.Sha256, "conette", "r1", new(0, 90000), new string('e', 64));
        var frame = SemanticCaptionAdapters.ParseFlorenceObjects(detection, Source, 18000,
            new string('b', 64), 640, 360, "florence", "r1");
        var plan = SemanticPromptPlanner.Plan(Source.Sha256, audioEvidence, frame);
        var seed = Assert.Single(plan.PersonSeeds);
        Assert.Equal("man", seed.Label);
        Assert.Equal(Convert.ToHexString(SHA256.HashData(audio)), audioEvidence.Origin.OutputSha256);
        Assert.Equal(Convert.ToHexString(SHA256.HashData(detection)), frame.Origin.OutputSha256);
        Assert.Equal(["man speaking"], plan.SpeechSuggestions);
        Assert.Equal(["music"], plan.OtherSoundSuggestions);

        byte[] cropJson = Encoding.UTF8.GetBytes("""{"<MORE_DETAILED_CAPTION>":"a man wearing a grey blazer and a black t-shirt"}""");
        var crop = SemanticCaptionAdapters.ParseFlorenceTargetCaption(cropJson, seed,
            new string('c', 64), "florence", "r1");
        Assert.Equal("man in a grey blazer speaking",
            SemanticPromptPlanner.DescribeSelectedTarget(seed, crop, audioEvidence).Description);
    }

    [Theory]
    [InlineData("""{"cands":["a man speaking","a woman speaking"],"tags":[["Speech"]]}""")]
    [InlineData("""{"cands":["a man speaking"],"tags":["Speech"]}""")]
    [InlineData("""{"cands":[42],"tags":[["Speech"]]}""")]
    public void RejectsWrongAudioBatchShape(string json)
    {
        Assert.Throws<InvalidDataException>(() => SemanticCaptionAdapters.ParseCoNeTTE(
            Encoding.UTF8.GetBytes(json), Source.Sha256, "conette", "r1"));
    }

    [Theory]
    [InlineData("""{"<OD>":{"bboxes":[[100,20,500,359]],"labels":[]}}""")]
    [InlineData("""{"<OD>":{"bboxes":[[100,20,500]],"labels":["man"]}}""")]
    [InlineData("""{"<OD>":{"bboxes":[[100,20,500,"bogus"]],"labels":["man"]}}""")]
    public void RejectsMalformedDetectionOutput(string json)
    {
        Assert.Throws<InvalidDataException>(() => SemanticCaptionAdapters.ParseFlorenceObjects(
            Encoding.UTF8.GetBytes(json), Source, 18000, new string('b', 64), 640, 360, "florence", "r1"));
    }
}
