using Trackdub.Benchmarks.Portable;

namespace Trackdub.Benchmarks.Tests.Portable;

public sealed class PortableWorkloadFingerprintTests : IDisposable
{
    private readonly string _directory = Directory.CreateTempSubdirectory("trackdub-workload-").FullName;

    public void Dispose() => Directory.Delete(_directory, recursive: true);

    private static PortableStageBenchmarkOptions Options(string stage) =>
        new() { Stage = stage, ModelAlias = "model", OutputPath = "report.json" };

    private static string Fingerprint(PortableStageBenchmarkOptions options) =>
        PortableWorkloadFingerprint.ForStage(options, "fixture");

    [Fact]
    public void Translation_DependsOnTargetLanguageButNotOnProviderOrVariant()
    {
        PortableStageBenchmarkOptions options = Options("translation");

        Assert.NotEqual(Fingerprint(options), Fingerprint(options with { TargetLanguage = "de" }));
        Assert.Equal(Fingerprint(options), Fingerprint(options with { Provider = "cuda", Variant = "int8" }));
        Assert.Equal(Fingerprint(options), Fingerprint(options with { Text = PortableStageBenchmarkOptions.DefaultText }));
        Assert.Equal(Fingerprint(Options("vad")), Fingerprint(Options("vad") with { TargetLanguage = "de" }));
    }

    [Theory]
    [InlineData("translation")]
    [InlineData("text-refinement")]
    [InlineData("tts")]
    [InlineData("forced-alignment")]
    public void TextStages_HashTheEffectiveEnglishDefault(string stage)
    {
        PortableStageBenchmarkOptions omitted = Options(stage);
        PortableStageBenchmarkOptions explicitEnglish = omitted with { SourceLanguage = "en" };
        PortableStageBenchmarkOptions spanish = omitted with { SourceLanguage = "es" };

        Assert.Null(omitted.SourceLanguage);
        Assert.Equal("en", omitted.TextStageSourceLanguage);
        Assert.Equal(Fingerprint(omitted), Fingerprint(explicitEnglish));
        Assert.NotEqual(Fingerprint(omitted), Fingerprint(spanish));
    }

    [Fact]
    public void Asr_DependsOnTheResolvedTranscriptButNotOnWhereItCameFrom()
    {
        var options = new PortableAsrBenchmarkOptions { FixturePath = "clip.wav", OutputPath = "report.json", ModelAlias = "model" };
        string Asr(PortableAsrBenchmarkOptions value, string transcript) =>
            PortableWorkloadFingerprint.ForAsr(value, "fixture", transcript);

        Assert.Equal(Asr(options, "noon"), Asr(options with { QualityEvalSetPath = "edited-manifest.json" }, "noon"));
        Assert.NotEqual(Asr(options, "noon"), Asr(options, "midnight"));
    }

    [Fact]
    public void Tts_HashesTheEffectiveVoiceAndTheReferenceByContent()
    {
        PortableStageBenchmarkOptions options = Options("tts");
        string first = Path.Join(_directory, "first.wav");
        string copy = Path.Join(_directory, "copy.wav");
        File.WriteAllText(first, "reference");
        File.WriteAllText(copy, "reference");

        Assert.Equal(Fingerprint(options), Fingerprint(options with { VoiceId = "af_heart" }));
        Assert.NotEqual(Fingerprint(options), Fingerprint(options with { ReferenceAudioPath = first }));
        Assert.Equal(
            Fingerprint(options with { ReferenceAudioPath = first }),
            Fingerprint(options with { ReferenceAudioPath = copy }));
    }
}
