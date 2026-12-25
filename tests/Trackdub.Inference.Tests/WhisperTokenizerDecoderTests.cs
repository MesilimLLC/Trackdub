using Trackdub.Inference.Onnx.Whisper;
using Trackdub.TestDoubles;

namespace Trackdub.Inference.Tests;

public sealed class WhisperTokenizerDecoderTests
{
    [Fact]
    public async Task SelectNextToken_SuppressesEndOfTranscriptOnlyForFirstOutputToken()
    {
        DirectoryInfo modelRoot = Directory.CreateTempSubdirectory("trackdub-whisper-tokenizer-");
        try
        {
            await File.WriteAllTextAsync(Path.Join(modelRoot.FullName, "vocab.json"), "{}");
            await File.WriteAllTextAsync(
                Path.Join(modelRoot.FullName, "config.json"),
                """
                {
                  "decoder_start_token_id": 0,
                  "eos_token_id": 2,
                  "suppress_tokens": [4],
                  "begin_suppress_tokens": [2, 3]
                }
                """);
            WhisperTokenizerDecoder tokenizer = await WhisperTokenizerDecoder.LoadAsync(modelRoot.FullName);
            float[] logits = [float.NegativeInfinity, 0f, 2f, 1f, 3f];

            var first = WhisperOnnxAudioTranscriptionEngine.SelectNextToken(logits, tokenizer, isFirstOutputToken: true);
            var later = WhisperOnnxAudioTranscriptionEngine.SelectNextToken(logits, tokenizer, isFirstOutputToken: false);

            Assert.Equal(1, first.TokenId);
            Assert.Equal(1d, first.Confidence);
            Assert.Equal(tokenizer.EndOfTranscriptToken, later.TokenId);
            Assert.Equal(1d / (1d + Math.Exp(-1d) + Math.Exp(-2d)), later.Confidence!.Value, precision: 10);
        }
        finally
        {
            modelRoot.Delete(recursive: true);
        }
    }

    [Fact]
    public async Task LoadAsync_ResolvesTimestampBeginAfterAddedTokensAndFallsBackToGenerationConfig()
    {
        DirectoryInfo modelRoot = Directory.CreateTempSubdirectory("trackdub-whisper-largev3-tokenizer-");
        try
        {
            await File.WriteAllTextAsync(Path.Join(modelRoot.FullName, "vocab.json"), "{}");
            await File.WriteAllTextAsync(
                Path.Join(modelRoot.FullName, "config.json"),
                """
                {
                  "decoder_start_token_id": 50258,
                  "eos_token_id": 50257
                }
                """);
            await File.WriteAllTextAsync(
                Path.Join(modelRoot.FullName, "generation_config.json"),
                """
                {
                  "suppress_tokens": [1, 2, 7],
                  "begin_suppress_tokens": [220, 50257]
                }
                """);
            await File.WriteAllTextAsync(
                Path.Join(modelRoot.FullName, "tokenizer_config.json"),
                """
                {
                  "added_tokens_decoder": {
                    "50364": { "content": "<|notimestamps|>" },
                    "50365": { "content": "<|0.00|>" }
                  }
                }
                """);

            WhisperTokenizerDecoder tokenizer = await WhisperTokenizerDecoder.LoadAsync(modelRoot.FullName);

            Assert.Equal(50365, tokenizer.TimestampBeginToken);
            Assert.Contains(7, tokenizer.GetSuppressedTokens(isFirstOutputToken: false));
            Assert.DoesNotContain(50257, tokenizer.GetSuppressedTokens(isFirstOutputToken: false));
            Assert.Contains(50257, tokenizer.GetSuppressedTokens(isFirstOutputToken: true));
            Assert.Contains(220, tokenizer.GetSuppressedTokens(isFirstOutputToken: true));
        }
        finally
        {
            modelRoot.Delete(recursive: true);
        }
    }

    [Fact]
    public async Task LoadAsync_PrefersGenerationConfigTokenIdsOverStaleConfigJson()
    {
        DirectoryInfo modelRoot = Directory.CreateTempSubdirectory("trackdub-whisper-largev3-override-");
        try
        {
            await File.WriteAllTextAsync(Path.Join(modelRoot.FullName, "vocab.json"), "{}");
            await File.WriteAllTextAsync(
                Path.Join(modelRoot.FullName, "config.json"),
                """
                {
                  "decoder_start_token_id": 50257,
                  "eos_token_id": 50256,
                  "begin_suppress_tokens": [220, 50256]
                }
                """);
            await File.WriteAllTextAsync(
                Path.Join(modelRoot.FullName, "generation_config.json"),
                """
                {
                  "decoder_start_token_id": 50258,
                  "eos_token_id": 50257,
                  "suppress_tokens": [1, 2, 7],
                  "begin_suppress_tokens": [220, 50257]
                }
                """);
            await File.WriteAllTextAsync(
                Path.Join(modelRoot.FullName, "added_tokens.json"),
                """
                {
                  "<|notimestamps|>": 50364,
                  "<|0.00|>": 50365
                }
                """);

            WhisperTokenizerDecoder tokenizer = await WhisperTokenizerDecoder.LoadAsync(modelRoot.FullName);

            Assert.Equal(50258, tokenizer.DecoderStartToken);
            Assert.Equal(50257, tokenizer.EndOfTranscriptToken);
            Assert.Equal(50365, tokenizer.TimestampBeginToken);
            Assert.Contains(50257, tokenizer.GetSuppressedTokens(isFirstOutputToken: true));
            Assert.DoesNotContain(50256, tokenizer.GetSuppressedTokens(isFirstOutputToken: true));
        }
        finally
        {
            modelRoot.Delete(recursive: true);
        }
    }

    [RequiresBundledModelFact("whisper-tiny-onnx/vocab.json", "whisper-tiny-onnx/config.json")]
    public async Task BuildTranscriptionPrompt_DoesNotReuseForcedEnglishToken()
    {
        string modelRootPath = ResolveModelRootPath("whisper-tiny-onnx");
        var tokenizer = await WhisperTokenizerDecoder.LoadAsync(modelRootPath);

        IReadOnlyList<int> prompt = tokenizer.BuildTranscriptionPrompt(languageTokenId: 50262);

        Assert.Equal([50258, 50262, 50359, 50363], prompt);
        Assert.DoesNotContain(50259, prompt);
        Assert.Equal("en", tokenizer.TryGetLanguageCode(50259));
        Assert.Equal("es", tokenizer.TryGetLanguageCode(50262));
        Assert.Null(tokenizer.TryGetLanguageCode(50359));
    }

    private static string ResolveModelRootPath(string modelDirectoryName) =>
        Path.GetFullPath(Path.Join(TestRepoRootResolver.FindRepoRoot(), "models", modelDirectoryName));
}
