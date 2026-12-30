using System.Collections.Immutable;
using Trackdub.Application.SemanticPrompts;
using Trackdub.Domain.SemanticPrompts;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.Tests;

public sealed class SemanticAudioEventHandoffTests
{
    private static readonly string SourceHash = new('a', 64);
    private static readonly string AudioHash = new('b', 64);
    private static readonly string FrameHash = new('c', 64);
    private static readonly VisualSourceKey Source = new(Guid.NewGuid(), Guid.NewGuid(), SourceHash,
        0, 1, 16000, 1600, 8 * 16000, 640, 360, 0, 1, 1, "display-v1");
    private static readonly VisualInterval AudioRange = new(1600, 1600 + (8 * 16000));
    private static AudioEventTaggingEvidence Evidence(float speech, float music) => new(SourceHash, AudioHash,
        "mispeech/ced-small", "pinned", 8 * 16000, [.. Enumerable.Range(0, 6)
            .Select(i => new AudioEventScoreWindow(i * 16000, (i + 3) * 16000,
                new Dictionary<string, float> { ["Speech"] = speech, ["Music"] = music, ["Female speech"] = .99f }.ToImmutableDictionary()))]);
    private static VisualSemanticEvidence Frame(long pts) => new(Source, pts, FrameHash, 640, 360,
        [new SemanticDetection("man", 120, 20, 500, 350)], new("florence", "pinned", new string('d', 64)));

    [Fact]
    public void FusesAlignedGenericSpeechAndMusicWithVisiblePersonProposal()
    {
        var audio = Evidence(.7f, .6f);
        var visual = Frame(1600 + (2 * 16000));
        var plan = SemanticAudioEventHandoff.PlanAtFrame(audio, AudioRange, AudioHash, visual);
        Assert.Equal(["speech"], plan.SpeechSuggestions);
        Assert.Equal(["music"], plan.OtherSoundSuggestions);
        var seed = Assert.Single(plan.PersonSeeds);
        var crop = new SemanticTargetCaption(seed, new string('e', 64), "man wearing a grey blazer",
            new("florence", "pinned", new string('f', 64)));
        var proposal = SemanticAudioEventHandoff.DescribeTarget(audio, AudioRange, AudioHash, seed, crop);
        Assert.Equal("man in a grey blazer speaking", proposal.Description);
        Assert.Equal(new VisualInterval(1600 + 16000, 1600 + (7 * 16000)), proposal.AudioSourceRange);
        Assert.Equal(AudioHash, proposal.AudioInputSha256);
        Assert.Equal("mispeech/ced-small", proposal.AudioOrigin?.ModelId);
    }

    [Fact]
    public void NoSpeechOrUnscoredEdgesCannotAuthorizeSpecificSpeakerPrompt()
    {
        var visual = Frame(1600 + 8000);
        var seed = Assert.Single(SemanticAudioEventHandoff.PlanAtFrame(Evidence(.8f, .8f),
            AudioRange, AudioHash, visual).PersonSeeds);
        var crop = new SemanticTargetCaption(seed, new string('e', 64), "man wearing a grey blazer",
            new("florence", "pinned", new string('f', 64)));
        Assert.Equal("speech", SemanticAudioEventHandoff.DescribeTarget(Evidence(.8f, .8f),
            AudioRange, AudioHash, seed, crop).Description);
        var mid = Frame(1600 + (2 * 16000));
        var plan = SemanticAudioEventHandoff.PlanAtFrame(Evidence(.1f, .8f), AudioRange, AudioHash, mid);
        Assert.Empty(plan.SpeechSuggestions);
        Assert.Equal(["music"], plan.OtherSoundSuggestions);
    }

    [Fact]
    public void RejectsMismatchedHashAndMisalignedRange()
    {
        var visual = Frame(1600 + (2 * 16000));
        Assert.Throws<ArgumentException>(() => SemanticAudioEventHandoff.PlanAtFrame(Evidence(.8f, .8f),
            AudioRange, new string('e', 64), visual));
        Assert.Throws<ArgumentException>(() => SemanticAudioEventHandoff.PlanAtFrame(Evidence(.8f, .8f),
            AudioRange with { End = AudioRange.End - 1 }, AudioHash, visual));
    }
}
