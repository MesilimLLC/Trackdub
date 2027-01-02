using Trackdub.Inference.Onnx.NemotronAsr;
using Xunit;

namespace Trackdub.Inference.Onnx.Tests.NemotronAsr;

public sealed class NemotronAsrDinRunnerTests
{
    [Fact]
    public void IsDinExportEntry_MatchesEncoderStepOnly()
    {
        Assert.True(NemotronAsrDinRunner.IsDinExportEntry(Path.Join("models", "windows-rtx", "encoder_step.onnx")));
        Assert.True(NemotronAsrDinRunner.IsDinExportEntry("windows-rtx/encoder_step.onnx"));
        Assert.False(NemotronAsrDinRunner.IsDinExportEntry("encoder.onnx"));
        Assert.False(NemotronAsrDinRunner.IsDinExportEntry(string.Empty));
    }

    [Fact]
    public void IsBundleComplete_ReturnsFalseWhenFilesMissing()
    {
        string tempDir = Path.Join(Path.GetTempPath(), $"nemotron-din-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            Assert.False(NemotronAsrDinRunner.IsBundleComplete(tempDir));
            File.WriteAllText(Path.Join(tempDir, "encoder_step.onnx"), string.Empty);
            Assert.False(NemotronAsrDinRunner.IsBundleComplete(tempDir));
        }
        finally
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void ResolvePromptId_PrefersExactThenBaseThenAuto()
    {
        var meta = new NemotronAsrDinRunner.DinMetadata(
            BlankTokenId: 13087,
            MaxSymbolsPerStep: 10,
            DecoderHiddenSize: 640,
            JointDim: 1024,
            NumDecoderLayers: 2,
            SampleRate: 16_000,
            NumMelBins: 128,
            SubsamplingFactor: 8,
            MaxMelFrames: 121,
            ChunkFeatureFramesFirst: 98,
            ChunkFeatureFramesNext: 112,
            ShiftFeatureFramesFirst: 98,
            ShiftFeatureFramesNext: 112,
            PreEncodeCacheFramesFirst: 0,
            PreEncodeCacheFramesNext: 9,
            ValidOutLen: 14,
            RightContext: 13,
            AttentionCacheShape: [24, 1, 28, 1024],
            ConvolutionCacheShape: [24, 1, 1024, 8],
            DefaultPromptId: 0,
            StripLangTags: true,
            PromptDictionary: new Dictionary<string, long>(StringComparer.OrdinalIgnoreCase)
            {
                ["en-US"] = 0,
                ["es-ES"] = 2,
                ["es"] = 3,
                ["auto"] = 101,
            });

        Assert.Equal(2, NemotronAsrDinRunner.ResolvePromptId(meta, "es-ES"));
        Assert.Equal(3, NemotronAsrDinRunner.ResolvePromptId(meta, "es-MX"));
        Assert.Equal(101, NemotronAsrDinRunner.ResolvePromptId(meta, "zz-ZZ"));
        Assert.Equal(101, NemotronAsrDinRunner.ResolvePromptId(meta, null));
        Assert.Equal(0, NemotronAsrDinRunner.ResolvePromptId(meta, "en"));
        Assert.Equal(0, NemotronAsrDinRunner.ResolvePromptId(meta, "en_US"));
        Assert.Equal(2, NemotronAsrDinRunner.ResolvePromptId(meta, "es_ES"));
    }

    [Fact]
    public void ComputeEncodedFrames_SubtractsCacheActuallyPresentInChunk()
    {
        var meta = new NemotronAsrDinRunner.DinMetadata(
            BlankTokenId: 13087,
            MaxSymbolsPerStep: 10,
            DecoderHiddenSize: 640,
            JointDim: 1024,
            NumDecoderLayers: 2,
            SampleRate: 16_000,
            NumMelBins: 128,
            SubsamplingFactor: 8,
            MaxMelFrames: 121,
            ChunkFeatureFramesFirst: 98,
            ChunkFeatureFramesNext: 112,
            ShiftFeatureFramesFirst: 98,
            ShiftFeatureFramesNext: 112,
            PreEncodeCacheFramesFirst: 0,
            PreEncodeCacheFramesNext: 9,
            ValidOutLen: 14,
            RightContext: 13,
            AttentionCacheShape: [24, 1, 28, 1024],
            ConvolutionCacheShape: [24, 1, 1024, 8],
            DefaultPromptId: 0,
            StripLangTags: true,
            PromptDictionary: new Dictionary<string, long>());

        // First chunk: no pre-encode cache present, so all 98 frames count (ceil(98/8)=13).
        Assert.Equal(13, NemotronAsrDinRunner.ComputeEncodedFrames(meta, curChunkLen: 98, preCacheFrames: 0));
        // Next chunk: 9 cache frames + 112 new frames; only the 112 new frames count (112/8=14).
        Assert.Equal(14, NemotronAsrDinRunner.ComputeEncodedFrames(meta, curChunkLen: 121, preCacheFrames: 9));
        Assert.Equal(0, NemotronAsrDinRunner.ComputeEncodedFrames(meta, curChunkLen: 9, preCacheFrames: 9));
    }

    [Fact]
    public void NormalizeBaseLanguage_StripsLocaleSuffixForDashAndUnderscoreForms()
    {
        Assert.Equal("es", NemotronAsrDinRunner.NormalizeBaseLanguage("es-ES"));
        Assert.Equal("es", NemotronAsrDinRunner.NormalizeBaseLanguage("es_ES"));
        Assert.Equal("en", NemotronAsrDinRunner.NormalizeBaseLanguage(" en_US "));
        Assert.Equal("es", NemotronAsrDinRunner.NormalizeBaseLanguage("es"));
        Assert.Null(NemotronAsrDinRunner.NormalizeBaseLanguage(null));
        Assert.Null(NemotronAsrDinRunner.NormalizeBaseLanguage(" "));
    }

    [Fact]
    public void DecodeVocabTokens_StripsLanguageTagsAndCapturesLanguage()
    {
        var vocab = new Dictionary<long, string>
        {
            [1] = "\u2581Hola",
            [2] = "\u2581mundo.",
            [3] = "<es-ES>",
        };

        (string text, string? lang) = NemotronAsrDinRunner.DecodeVocabTokens(vocab, [1, 2, 3], stripLangTags: true);

        Assert.Equal("Hola mundo.", text);
        Assert.Equal("es", lang);
    }
}
