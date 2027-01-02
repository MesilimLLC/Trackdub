using Microsoft.ML.OnnxRuntime;
using Trackdub.Inference.Onnx.Whisper;
using Xunit;

namespace Trackdub.Inference.Onnx.Tests.Whisper;

public sealed class WhisperDinTranscriptionEngineTests
{
    [Fact]
    public void EngineFamilyName_MatchesConstant()
    {
        Assert.Equal("whisper-din-onnx", WhisperDinTranscriptionEngine.EngineFamilyName);
        Assert.Equal("whisper-large-v3-turbo-fp16-din-onnx", WhisperDinTranscriptionEngine.DefaultModelId);
    }

    [Fact]
    public void IsBundleComplete_ReturnsFalseForMissingFiles()
    {
        string tempDir = Path.Join(Path.GetTempPath(), $"whisper-din-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            Assert.False(WhisperDinTranscriptionEngine.IsBundleComplete(tempDir));
            File.WriteAllText(Path.Join(tempDir, "mel.onnx"), string.Empty);
            Assert.False(WhisperDinTranscriptionEngine.IsBundleComplete(tempDir));
        }
        finally
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void BuildAudioWindow_PadsShortClipAndTruncatesLongClip()
    {
        float[] shortClip = [1f, 2f, 3f];
        float[] padded = WhisperDinTranscriptionEngine.BuildAudioWindow(shortClip, 0, 3);
        Assert.Equal(480_000, padded.Length);
        Assert.Equal(1f, padded[0]);
        Assert.Equal(3f, padded[2]);
        Assert.Equal(0f, padded[3]);

        float[] sliced = WhisperDinTranscriptionEngine.BuildAudioWindow(shortClip, 1, 3);
        Assert.Equal(2f, sliced[0]);
        Assert.Equal(3f, sliced[1]);
        Assert.Equal(0f, sliced[2]);
    }

    [Fact]
    public void ArgMaxFloat16_RespectsSuppressedTokens()
    {
        Float16[] logits = [(Float16)1.0f, (Float16)5.0f, (Float16)3.0f];
        var suppressed = new HashSet<int> { 1 };

        int best = WhisperDinKvDecoder.ArgMaxFloat16(logits, allowedIds: null, suppressed, out bool hasNonFinite);

        Assert.Equal(2, best);
        Assert.False(hasNonFinite);
    }

    [Fact]
    public void ArgMaxFloat16_RespectsAllowedIds()
    {
        Float16[] logits = [(Float16)10.0f, (Float16)2.0f, (Float16)4.0f, (Float16)1.0f];
        var allowed = new HashSet<int> { 1, 2, 3 };

        int best = WhisperDinKvDecoder.ArgMaxFloat16(logits, allowed, suppressedIds: null, out bool hasNonFinite);

        Assert.Equal(2, best);
        Assert.False(hasNonFinite);
    }

    [Fact]
    public void ArgMaxFloat16_FlagsNonFiniteAndSkipsThem()
    {
        Float16[] logits = [(Float16)float.NaN, (Float16)1.5f, (Float16)float.PositiveInfinity];

        int best = WhisperDinKvDecoder.ArgMaxFloat16(logits, allowedIds: null, suppressedIds: null, out bool hasNonFinite);

        Assert.Equal(1, best);
        Assert.True(hasNonFinite);
    }

    [Fact]
    public async Task WhisperTokenizerDecoder_LoadsGenerationConfigWhenConfigJsonIsAbsent()
    {
        string tempDir = Path.Join(Path.GetTempPath(), $"whisper-din-tok-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            await File.WriteAllTextAsync(
                Path.Join(tempDir, "vocab.json"),
                """{"<|endoftext|>":50257,"<|startoftranscript|>":50258,"<|en|>":50259,"<|transcribe|>":50360,"<|notimestamps|>":50364}""",
                TestContext.Current.CancellationToken);
            await File.WriteAllTextAsync(
                Path.Join(tempDir, "generation_config.json"),
                """{"decoder_start_token_id":50258,"eos_token_id":50257,"suppress_tokens":[],"begin_suppress_tokens":[220,50257]}""",
                TestContext.Current.CancellationToken);

            WhisperTokenizerDecoder tokenizer = await WhisperTokenizerDecoder.LoadAsync(tempDir);
            Assert.Equal(50258, tokenizer.DecoderStartToken);
            Assert.Equal(50257, tokenizer.EndOfTranscriptToken);
            Assert.Equal([50258, 50259, 50360, 50364], tokenizer.BuildTranscriptionPrompt(50259));

            File.Delete(Path.Join(tempDir, "generation_config.json"));
            await Assert.ThrowsAsync<FileNotFoundException>(() => WhisperTokenizerDecoder.LoadAsync(tempDir));
        }
        finally
        {
            if (Directory.Exists(tempDir))
            {
                Directory.Delete(tempDir, recursive: true);
            }
        }
    }
}
