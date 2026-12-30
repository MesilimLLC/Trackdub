using System.Collections.Immutable;
using Trackdub.Domain.SemanticPrompts;

namespace Trackdub.Domain.Tests;

public sealed class AudioEventCandidateTests
{
    private static readonly string Hash = new('a', 64);

    private static AudioEventScoreWindow Window(int startSeconds, float speech, float music = 0f) =>
        new(startSeconds * 16000, (startSeconds + 3) * 16000,
            new Dictionary<string, float>(StringComparer.Ordinal) { ["Speech"] = speech, ["Music"] = music, ["Male speech"] = 0.99f }.ToImmutableDictionary(StringComparer.Ordinal));

    [Fact]
    public void DeriveRequiresTwoHighWindowsAndRetainsLowThresholdUntilDrop()
    {
        var evidence = new AudioEventTaggingEvidence(Hash, Hash, "mispeech/ced-small", "revision", 8 * 16000,
            [Window(0, .1f), Window(1, .4f), Window(2, .5f), Window(3, .25f), Window(4, .1f), Window(5, .1f)]);
        AudioEventCandidateSet result = AudioEventCandidatePlanner.Derive(evidence);
        var candidate = Assert.Single(result.Candidates);
        Assert.Equal("speech", candidate.Prompt);
        Assert.Equal(2 * 16000, candidate.StartSample);
        Assert.Equal(5 * 16000, candidate.EndSample);
        Assert.Equal(16000, result.ObservedStartSample);
        Assert.Equal(7 * 16000, result.ObservedEndSample);
        Assert.False(result.Calibrated);
    }

    [Fact]
    public void DeriveKeepsSpeechAndMusicSeparateAndDoesNotInventGender()
    {
        var evidence = new AudioEventTaggingEvidence(Hash, Hash, "mispeech/ced-small", "revision", 4 * 16000,
            [Window(0, .8f, .7f), Window(1, .8f, .7f)]);
        AudioEventCandidateSet result = AudioEventCandidatePlanner.Derive(evidence);
        Assert.Equal(["speech", "music"], result.Candidates.Select(c => c.Prompt).ToArray());
        Assert.All(result.Candidates, c =>
        {
            Assert.Equal(16000, c.StartSample);
            Assert.Equal(3 * 16000, c.EndSample);
        });
    }

    [Theory]
    [InlineData(float.NaN)]
    [InlineData(-0.01f)]
    [InlineData(1.01f)]
    public void DeriveRejectsInvalidScores(float invalid)
    {
        var evidence = new AudioEventTaggingEvidence(Hash, Hash, "mispeech/ced-small", "revision", 3 * 16000,
            [Window(0, invalid)]);
        Assert.Throws<ArgumentException>(() => AudioEventCandidatePlanner.Derive(evidence));
    }

    [Fact]
    public void DeriveRejectsMissingWindowsRatherThanClaimingCoverage()
    {
        var evidence = new AudioEventTaggingEvidence(Hash, Hash, "ced", "revision", 6 * 16000,
            [Window(0, .8f), Window(2, .8f)]);
        Assert.Throws<ArgumentException>(() => AudioEventCandidatePlanner.Derive(evidence));
    }

    [Fact]
    public void ShortAudioRemainsUnscored()
    {
        var evidence = new AudioEventTaggingEvidence(Hash, Hash, "ced", "revision", 2 * 16000, []);
        var result = AudioEventCandidatePlanner.Derive(evidence);
        Assert.Empty(result.Candidates);
        Assert.Equal(0, result.ObservedStartSample);
        Assert.Equal(0, result.ObservedEndSample);
    }
}
