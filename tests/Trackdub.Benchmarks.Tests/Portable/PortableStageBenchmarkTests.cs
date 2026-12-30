using Trackdub.Benchmarks.Portable;

namespace Trackdub.Benchmarks.Tests.Portable;

public sealed class PortableStageBenchmarkTests
{
    [Fact]
    public void TryParse_AcceptsAllSupportedStagesAndRejectsUnknown()
    {
        string[] allStages =
        [
            "translation", "separation", "tts", "vad", "diarization", "text-refinement",
            "speech-enhancement", "overlap-rescue", "forced-alignment",
            "face-detection", "face-landmarks", "lip-synthesis",
        ];
        foreach (string stage in allStages)
        {
            using var err = new StringWriter();
            bool needsFixture = stage is "separation" or "vad" or "diarization"
                or "speech-enhancement" or "overlap-rescue" or "forced-alignment"
                or "face-detection" or "face-landmarks" or "lip-synthesis";
            string[] args = needsFixture
                ? ["--stage", stage, "--model", "spleeter", "--output", "out.json", "--fixture", "source.wav"]
                : ["--stage", stage, "--model", "opus-en-es", "--output", "out.json"];
            Assert.True(PortableStageBenchmarkOptions.TryParse(args, err, out PortableStageBenchmarkOptions? opts), err.ToString());
            Assert.NotNull(opts);
            Assert.Equal(stage, opts.Stage);
        }

        using var badErr = new StringWriter();
        Assert.False(PortableStageBenchmarkOptions.TryParse(
            ["--stage", "unknown-stage", "--model", "opus-en-es", "--output", "out.json"], badErr, out _));
    }

    [Fact]
    public void TryParse_RequiresFixtureForAudioStages()
    {
        using var err = new StringWriter();
        Assert.False(PortableStageBenchmarkOptions.TryParse(
            ["--stage", "separation", "--model", "sam-audio", "--output", "out.json"], err, out _));
        Assert.Contains("--fixture", err.ToString(), StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void ComputeChrF_ReturnsPerfectForIdenticalAndLowerForMismatch()
    {
        double exact = PortableStageBenchmarkRunner.ComputeChrF(
            "El tren sale al mediodía.",
            "El tren sale al mediodía.");
        double partial = PortableStageBenchmarkRunner.ComputeChrF(
            "El tren sale tarde.",
            "El tren sale al mediodía.");
        double empty = PortableStageBenchmarkRunner.ComputeChrF("", "El tren sale al mediodía.");

        Assert.Equal(100.0, exact);
        Assert.InRange(partial, 10.0, 90.0);
        Assert.Equal(0.0, empty);
    }

    [Fact]
    public void TryParse_SourceLanguageDefaultsToNullUnlessSpecified()
    {
        using var err = new StringWriter();
        Assert.True(PortableStageBenchmarkOptions.TryParse(
            ["--stage", "face-detection", "--model", "blaze-face-short-range", "--output", "out.json", "--fixture", "source.wav"],
            err,
            out PortableStageBenchmarkOptions? opts),
            err.ToString());
        Assert.NotNull(opts);
        Assert.Null(opts.SourceLanguage);

        using var errEs = new StringWriter();
        Assert.True(PortableStageBenchmarkOptions.TryParse(
            ["--stage", "face-detection", "--model", "blaze-face-short-range", "--output", "out.json", "--fixture", "source.wav", "--source-language", "es"],
            errEs,
            out PortableStageBenchmarkOptions? esOpts),
            errEs.ToString());
        Assert.NotNull(esOpts);
        Assert.Equal("es", esOpts.SourceLanguage);
    }

    [Fact]
    public void TryParse_VoiceCloningConsentDefaultsFalseAndOptsInExplicitly()
    {
        using var err1 = new StringWriter();
        Assert.True(PortableStageBenchmarkOptions.TryParse(
            ["--stage", "tts", "--model", "chatterbox-multilingual-onnx", "--output", "out.json",
             "--reference-audio", "ref.wav", "--reference-text", "Hello world."],
            err1, out PortableStageBenchmarkOptions? defaultOpts), err1.ToString());
        Assert.NotNull(defaultOpts);
        Assert.False(defaultOpts.GrantVoiceCloningConsent);
        Assert.Equal("ref.wav", defaultOpts.ReferenceAudioPath);
        Assert.Equal("Hello world.", defaultOpts.ReferenceText);

        using var err2 = new StringWriter();
        Assert.True(PortableStageBenchmarkOptions.TryParse(
            ["--stage", "tts", "--model", "qwen3-tts-0.6b-base", "--output", "out.json",
             "--reference-audio", "ref.wav", "--reference-text", "Hello world.",
             "--grant-voice-cloning-consent"],
            err2, out PortableStageBenchmarkOptions? optInOpts), err2.ToString());
        Assert.NotNull(optInOpts);
        Assert.True(optInOpts.GrantVoiceCloningConsent);
        Assert.Equal("ref.wav", optInOpts.ReferenceAudioPath);
        Assert.Equal("Hello world.", optInOpts.ReferenceText);
    }
}
