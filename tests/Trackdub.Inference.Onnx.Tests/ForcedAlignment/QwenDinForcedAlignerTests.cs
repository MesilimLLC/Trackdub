using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.ForcedAlignment;
using Xunit;

namespace Trackdub.Inference.Onnx.Tests.ForcedAlignment;

public sealed class QwenDinForcedAlignerTests
{
    private static readonly QwenDinForcedAligner.DinAlignerMetadata SampleMeta = new(
        AudioStartTokenId: 151669,
        AudioTokenId: 151676,
        AudioEndTokenId: 151670,
        TimestampTokenId: 151705,
        MelBins: 128,
        NWindow: 50,
        NWindowInfer: 800,
        HiddenSize: 4,
        NumLabels: 5000,
        SecondsPerClass: 0.08);

    [Fact]
    public void AdapterMetadata_IsExplicitOptInAndWordLevelOnly()
    {
        using var aligner = new QwenDinForcedAligner(Path.GetTempPath());
        Assert.Equal(QwenDinForcedAligner.DefaultProviderId, aligner.ProviderId);
        Assert.Equal(QwenDinForcedAligner.DefaultModelId, aligner.ModelId);
        Assert.False(aligner.SupportsAutomaticSelection);
        Assert.False(aligner.SupportsPhonemeTimings);
        Assert.False(aligner.IsAvailable);
    }

    [Fact]
    public async Task AlignAsync_UnsupportedLanguage_ReturnsSkipped()
    {
        using var aligner = new QwenDinForcedAligner(Path.GetTempPath());
        ForcedAlignmentResult result = await aligner.AlignAsync(
            new ForcedAlignmentRequest("unused.wav", "hello", "xx", "seg-1", new ForcedAlignmentOptions()),
            TestContext.Current.CancellationToken);

        Assert.Equal(ForcedAlignmentStatus.Skipped, result.Status);
        Assert.Contains("not supported", result.SkipReason, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task AlignAsync_EmptyTranscript_ReturnsSkipped()
    {
        using var aligner = new QwenDinForcedAligner(Path.GetTempPath());
        ForcedAlignmentResult result = await aligner.AlignAsync(
            new ForcedAlignmentRequest("unused.wav", "   ", "en", "seg-2", new ForcedAlignmentOptions()),
            TestContext.Current.CancellationToken);

        Assert.Equal(ForcedAlignmentStatus.Skipped, result.Status);
        Assert.False(string.IsNullOrWhiteSpace(result.SkipReason));
    }

    [Fact]
    public async Task AlignAsync_MissingBundle_ReturnsSkipped()
    {
        string missingDir = Path.Join(Path.GetTempPath(), $"trackdub-missing-din-{Guid.NewGuid():N}");
        using var aligner = new QwenDinForcedAligner(missingDir);
        ForcedAlignmentResult result = await aligner.AlignAsync(
            new ForcedAlignmentRequest("unused.wav", "hello world", "en", "seg-3", new ForcedAlignmentOptions()),
            TestContext.Current.CancellationToken);

        Assert.Equal(ForcedAlignmentStatus.Skipped, result.Status);
        Assert.False(string.IsNullOrWhiteSpace(result.SkipReason));
    }

    [Fact]
    public void CountAudioTokens_MatchesDinDeployChunkRounding()
    {
        Assert.Equal(0, QwenDinForcedAligner.CountAudioTokens(0, 800, 100));
        Assert.Equal(130, QwenDinForcedAligner.CountAudioTokens(1000, 800, 100));
        Assert.Equal(318, QwenDinForcedAligner.CountAudioTokens(2448, 800, 100));
    }

    [Fact]
    public void PrepareDinTokens_BuildsAudioEnvelopeAndTwoTrailingTimestampSlotsPerWord()
    {
        var vocab = new Dictionary<string, long>(StringComparer.Ordinal)
        {
            ["a"] = 10,
            ["b"] = 11,
            ["ab"] = 12,
        };
        (string, string)[] merges = [("a", "b")];

        (long[] ids, int[] tsPos, bool[] audioMask) = QwenTimestampProcessor.PrepareDinTokens(
            "ab b",
            audioStartTokenId: 151669,
            audioTokenId: 151676,
            audioEndTokenId: 151670,
            audioTokenCount: 3,
            timestampTokenId: 151705,
            vocab,
            merges);

        Assert.Equal([151669, 151676, 151676, 151676, 151670, 12, 151705, 151705, 11, 151705, 151705], ids);
        Assert.Equal([6, 7, 9, 10], tsPos);
        Assert.Equal([false, true, true, true, false, false, false, false, false, false, false], audioMask);
    }

    [Fact]
    public void BuildEncoderWindow_ZeroPadsPartialTailAndMasksInactiveTokens()
    {
        var mel = new DenseTensor<float>(new float[1 * 128 * 150], [1, 128, 150]);
        mel[0, 0, 10] = 2.5f;

        QwenDinForcedAligner.EncoderWindowBatch batch = QwenDinForcedAligner.BuildEncoderWindow(mel, validMelFrames: 150, startFrame: 0, SampleMeta);

        Assert.Equal(8 * 128 * 100, batch.MelChunks.Length);
        Assert.Equal(104, batch.ValidIndices.Length);
        Assert.Equal(104 * 104, batch.AttentionBias.Length);
        Assert.Equal(20, batch.ValidTokens);
        Assert.Equal(2.5f, (float)batch.MelChunks[10]);
        Assert.Equal(0f, (float)batch.AttentionBias[19]);
        Assert.Equal(-10_000f, (float)batch.AttentionBias[20]);
    }

    [Fact]
    public void BuildAlignerAttentionBias_IsLowerTriangularCausal()
    {
        Float16[] bias = QwenDinForcedAligner.BuildAlignerAttentionBias(3);
        Assert.Equal(0f, (float)bias[0]);
        Assert.Equal(-10_000f, (float)bias[1]);
        Assert.Equal(-10_000f, (float)bias[2]);
        Assert.Equal(0f, (float)bias[3]);
        Assert.Equal(0f, (float)bias[4]);
        Assert.Equal(-10_000f, (float)bias[5]);
        Assert.Equal(0f, (float)bias[6]);
        Assert.Equal(0f, (float)bias[7]);
        Assert.Equal(0f, (float)bias[8]);
    }

    [Fact]
    public void PackAudioEmbeddings_PlacesEmbeddingsOnlyAtTrueMaskPositions()
    {
        Float16[] emb = [(Float16)1f, (Float16)2f, (Float16)3f, (Float16)4f];
        bool[] mask = [false, true, false];
        Float16[] packed = QwenDinForcedAligner.PackAudioEmbeddings(emb, mask, seqLen: 3, hiddenSize: 4);

        Assert.Equal(0f, (float)packed[0]);
        Assert.Equal(1f, (float)packed[4]);
        Assert.Equal(4f, (float)packed[7]);
        Assert.Equal(0f, (float)packed[8]);
    }

    [Fact]
    public void ExtractWordTimingsFromSlotLogits_ReturnsOrderedTimingsAndConfidence()
    {
        const int classes = 10;
        var logits = new float[2 * classes];
        logits[(0 * classes) + 2] = 10f; // word 0 start = 0.16s
        logits[(1 * classes) + 5] = 10f; // word 0 end = 0.40s

        (WordTiming[] timings, double meanConf) = QwenTimestampProcessor.ExtractWordTimingsFromSlotLogits(
            logits,
            slotCount: 2,
            classCount: classes,
            words: ["hello"],
            secondsPerClass: 0.08);

        Assert.Single(timings);
        Assert.Equal("hello", timings[0].Text);
        Assert.Equal(TimeSpan.FromSeconds(0.16), timings[0].Start);
        Assert.Equal(TimeSpan.FromSeconds(0.40), timings[0].End);
        Assert.True(meanConf > 0.99);
    }

    [Fact]
    public void AreAllFinite_DetectsNaNAndInfinity()
    {
        Assert.True(QwenDinForcedAligner.AreAllFinite([(Float16)0f, (Float16)1.5f, (Float16)(-2f)]));
        Assert.False(QwenDinForcedAligner.AreAllFinite([(Float16)0f, (Float16)float.NaN]));
        Assert.False(QwenDinForcedAligner.AreAllFinite([(Float16)float.PositiveInfinity]));
    }

    [Fact]
    public async Task LoadTokenizerFromTokenizerJsonAsync_SupportsArrayAndStringMerges()
    {
        string path = Path.Join(Path.GetTempPath(), $"qwen-din-tok-{Guid.NewGuid():N}.json");
        try
        {
            await File.WriteAllTextAsync(
                path,
                """{"model":{"vocab":{"a":1,"b":2,"ab":3},"merges":[["a","b"],"a ab"]}}""",
                TestContext.Current.CancellationToken);

            (IReadOnlyDictionary<string, long> vocab, IReadOnlyList<(string First, string Second)> merges) =
                await QwenDinForcedAligner.LoadTokenizerFromTokenizerJsonAsync(path, TestContext.Current.CancellationToken);

            Assert.Equal(3, vocab.Count);
            Assert.Equal([("a", "b"), ("a", "ab")], merges);
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    [Fact]
    public void ExtractValidFrames_MatchesExtractWithMaskOnValidColumns()
    {
        var extractor = new QwenAudioFeatureExtractor();
        var samples = new float[16_000];
        for (int i = 0; i < samples.Length; i++)
        {
            samples[i] = 0.5f * MathF.Sin((2f * MathF.PI * 440f * i) / 16_000f);
        }

        (DenseTensor<float> full, _, int fullValidFrames) = extractor.ExtractWithMask(samples);
        (float[] fast, int fastValidFrames) = extractor.ExtractValidFrames(samples);

        Assert.Equal(fullValidFrames, fastValidFrames);
        float maxDiff = 0f;
        for (int m = 0; m < 128; m++)
        {
            for (int f = 0; f < fastValidFrames; f++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(full[0, m, f] - fast[(m * fastValidFrames) + f]));
            }
        }

        Assert.True(maxDiff < 1e-4f, $"Max mel diff {maxDiff} exceeded 1e-4.");
    }

    [Fact]
    public void ExtractValidFrames_SilenceMatchesExtractWithMask()
    {
        var extractor = new QwenAudioFeatureExtractor();
        (DenseTensor<float> full, _, int fullValidFrames) = extractor.ExtractWithMask(new float[16_000]);
        (float[] fast, int fastValidFrames) = extractor.ExtractValidFrames(new float[16_000]);

        Assert.Equal(fullValidFrames, fastValidFrames);
        for (int m = 0; m < 128; m++)
        {
            for (int f = 0; f < fastValidFrames; f++)
            {
                Assert.Equal(full[0, m, f], fast[(m * fastValidFrames) + f], 1e-5f);
            }
        }
    }

    [Fact]
    public void ExtractValidFrames_TrailingImpulseBoundary_MatchesExtractWithMask()
    {
        var extractor = new QwenAudioFeatureExtractor();
        var samples = new float[16_159];
        samples[^1] = 1f;

        (DenseTensor<float> full, _, int fullValidFrames) = extractor.ExtractWithMask(samples);
        (float[] fast, int fastValidFrames) = extractor.ExtractValidFrames(samples);

        Assert.Equal(101, fullValidFrames);
        Assert.Equal(fullValidFrames, fastValidFrames);
        float maxDiff = 0f;
        for (int m = 0; m < 128; m++)
        {
            for (int f = 0; f < fastValidFrames; f++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(full[0, m, f] - fast[(m * fastValidFrames) + f]));
            }
        }

        Assert.True(maxDiff < 1e-4f, $"Max mel diff {maxDiff} exceeded 1e-4.");
    }

    [Fact]
    public async Task AlignAsync_AfterDispose_ThrowsObjectDisposedException()
    {
        var aligner = new QwenDinForcedAligner(Path.GetTempPath());
        aligner.Dispose();
        aligner.Dispose(); // Idempotent double-dispose

        await Assert.ThrowsAsync<ObjectDisposedException>(() => aligner.AlignAsync(
            new ForcedAlignmentRequest("unused.wav", "hello", "en", "seg-disposed", new ForcedAlignmentOptions()),
            TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task AlignAsync_EmptyAudioWav_ReturnsFailed()
    {
        string bundleDir = CreateMinimalDummyBundle();
        string wavPath = Path.Join(bundleDir, "empty.wav");
        WriteEmptyMonoPcm16Wav(wavPath);
        try
        {
            using var aligner = new QwenDinForcedAligner(bundleDir);
            ForcedAlignmentResult result = await aligner.AlignAsync(
                new ForcedAlignmentRequest(wavPath, "hello", "en", "seg-empty-audio", new ForcedAlignmentOptions()),
                TestContext.Current.CancellationToken);

            Assert.Equal(ForcedAlignmentStatus.Failed, result.Status);
            Assert.Contains("data chunk", result.SkipReason, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            Directory.Delete(bundleDir, recursive: true);
        }
    }

    [Fact]
    public async Task AlignAsync_HashMismatch_ReturnsFailed()
    {
        string bundleDir = CreateMinimalDummyBundle();
        var wrongHashes = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["encoder.onnx"] = new string('0', 64),
            ["encoder.onnx.data"] = new string('0', 64),
            ["aligner.onnx"] = new string('0', 64),
            ["aligner.onnx.data"] = new string('0', 64),
            ["metadata.json"] = new string('0', 64),
            ["native.json"] = new string('0', 64),
            ["processor/tokenizer.json"] = new string('0', 64),
        };
        try
        {
            using var aligner = new QwenDinForcedAligner(bundleDir, expectedFileHashes: wrongHashes);
            Assert.True(aligner.IsAvailable);

            ForcedAlignmentResult result = await aligner.AlignAsync(
                new ForcedAlignmentRequest("unused.wav", "hello", "en", "seg-bad-hash", new ForcedAlignmentOptions()),
                TestContext.Current.CancellationToken);

            Assert.Equal(ForcedAlignmentStatus.Failed, result.Status);
            Assert.Contains("SHA-256 mismatch", result.SkipReason, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            Directory.Delete(bundleDir, recursive: true);
        }
    }

    private static string CreateMinimalDummyBundle()
    {
        string dir = Path.Join(Path.GetTempPath(), $"qwen-din-bundle-{Guid.NewGuid():N}");
        Directory.CreateDirectory(Path.Join(dir, "processor"));
        File.WriteAllBytes(Path.Join(dir, "encoder.onnx"), [1]);
        File.WriteAllBytes(Path.Join(dir, "encoder.onnx.data"), [1]);
        File.WriteAllBytes(Path.Join(dir, "aligner.onnx"), [1]);
        File.WriteAllBytes(Path.Join(dir, "aligner.onnx.data"), [1]);
        File.WriteAllText(
            Path.Join(dir, "metadata.json"),
            """{"audio_token_id":151676,"timestamp_token_id":151705,"num_labels":5000,"timestamp_segment_time":80,"audio_config":{"num_mel_bins":128,"n_window":50,"n_window_infer":800},"text_config":{"hidden_size":4}}""");
        File.WriteAllText(
            Path.Join(dir, "native.json"),
            """{"audio_start":[151669],"audio_end":[151670]}""");
        File.WriteAllText(
            Path.Join(dir, "processor", "tokenizer.json"),
            """{"model":{"vocab":{"h":1},"merges":[]}}""");
        return dir;
    }

    private static void WriteEmptyMonoPcm16Wav(string path)
    {
        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs);
        bw.Write("RIFF"u8);
        bw.Write(36);
        bw.Write("WAVE"u8);
        bw.Write("fmt "u8);
        bw.Write(16);
        bw.Write((short)1);      // PCM
        bw.Write((short)1);      // Mono
        bw.Write(16_000);        // SampleRate
        bw.Write(32_000);        // ByteRate
        bw.Write((short)2);      // BlockAlign
        bw.Write((short)16);     // BitsPerSample
        bw.Write("data"u8);
        bw.Write(0);             // 0 data bytes
    }
}
