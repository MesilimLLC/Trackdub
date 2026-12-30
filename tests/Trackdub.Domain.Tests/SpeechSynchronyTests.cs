using Trackdub.Domain.VisualTracking;

namespace Trackdub.Domain.Tests;

public sealed class SpeechSynchronyTests
{
    private static readonly double[] Movement = Enumerable.Range(0, 80)
        .Select(i => ((i * i) % 31) / 70d).ToArray();
    private static readonly LipActivity Face = new("face", 5, Movement);
    private static readonly SpeechEnvelope Audio = new("voice", [.. new double[7], .. Movement.Select(x => x * x)]);

    [Fact]
    public void Aligns_source_offset_and_audio_lag()
    {
        var match = Assert.Single(SpeechSynchrony.Associate([Face], [Audio]));
        Assert.Equal("face", match.ProposedTrack);
        Assert.Equal(2, match.LagFrames);
        Assert.Equal(1, match.Correlation, 6);
    }

    [Fact]
    public void Abstains_on_competing_faces_or_channels()
    {
        var other = Face with { Track = "other" };
        Assert.Null(Assert.Single(SpeechSynchrony.Associate([Face, other], [Audio])).ProposedTrack);
        Assert.All(SpeechSynchrony.Associate([Face], [Audio, Audio with { Channel = "leak" }]),
            candidate => Assert.Null(candidate.ProposedTrack));
    }

    [Fact]
    public void Rejects_invalid_alignment_and_abstains_for_missing_or_static_evidence()
    {
        Assert.Throws<ArgumentException>(() => SpeechSynchrony.Associate([Face with { StartFrame = 8 }], [Audio]));
        Assert.Throws<ArgumentException>(() => SpeechSynchrony.Associate([Face with { Apertures = [double.NaN] }], [Audio]));
        Assert.Null(Assert.Single(SpeechSynchrony.Associate([], [Audio])).ProposedTrack);
        Assert.Null(Assert.Single(SpeechSynchrony.Associate([Face with { Apertures = new double[80] }], [Audio])).ProposedTrack);
        Assert.Null(Assert.Single(SpeechSynchrony.Associate([Face], [Audio with { Rms = new double[87] }])).ProposedTrack);
    }

    [Fact]
    public void RejectsPeriodicAndOneSidedEvidenceEvenAtHighCorrelation()
    {
        double[] periodic = [.. Enumerable.Range(0, 96).Select(i => (i % 6) / 20d)];
        double[] oneSided = [.. Movement.Take(40), .. new double[40]];
        foreach (var match in new[] { periodic, oneSided }.Select(values =>
            SpeechSynchrony.CheckIsolatedTurn([new("face", 0, values)],
                new("voice", [.. values.Select(x => x * x)]))))
        {
            Assert.Equal(1, match.Correlation, 6);
            Assert.Null(match.ProposedTrack);
            Assert.Equal("InconsistentMotion", match.Outcome);
        }
    }

    [Fact]
    public void ShortTracksOnEitherSideOfACutNeverCombine()
    {
        var match = SpeechSynchrony.CheckIsolatedTurn(
            [new("before", 5, Movement[..40]), new("after", 45, Movement[40..])], Audio);
        Assert.Equal("InsufficientFrames", match.Outcome);
        Assert.Null(match.ProposedTrack);
    }
}
