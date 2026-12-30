using Trackdub.Inference.Onnx;
using Trackdub.Inference.Onnx.Ced;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Domain.SemanticPrompts;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class CedAudioTaggerTests
{
    private static readonly string Hash = new('a', 64);
    private static readonly string[] Labels = Enumerable.Range(0, 527)
        .Select(i => i == 0 ? "Speech" : i == 137 ? "Music" : $"label-{i}").ToArray();

    [Fact]
    public async Task TagsCompleteWindowsWithoutPaddingAndRetainsRawScores()
    {
        float[] pcm = new float[(4 * 16000) + 20];
        var evidence = await CedAudioTagger.BuildEvidenceAsync(pcm, Hash, "ced", "revision", Labels,
            (window, _) =>
            {
                Assert.Equal(48000, window.Length);
                float[] values = new float[527];
                values[0] = .7f;
                values[137] = .4f;
                return Task.FromResult(values);
            }, CancellationToken.None);
        Assert.Equal(2, evidence.Windows.Length);
        Assert.Equal(16000, evidence.Windows[1].StartSample);
        Assert.Equal(64000, evidence.Windows[1].EndSample);
        Assert.Equal(.7f, evidence.Windows[1].Scores["Speech"]);
        Assert.Equal(.4f, evidence.Windows[1].Scores["Music"]);
        Assert.Matches("^[A-F0-9]{64}$", evidence.AudioInputSha256);
        Assert.Equal(Hash, evidence.SourceSha256);
    }

    [Fact]
    public async Task RejectsNonfiniteInputBeforeRunningModel()
    {
        float[] pcm = new float[48000];
        pcm[14] = float.NaN;
        await Assert.ThrowsAsync<ArgumentException>(() => CedAudioTagger.BuildEvidenceAsync(pcm, Hash, "ced", "revision", Labels,
            (_, _) => throw new InvalidOperationException("Model should not run"), CancellationToken.None));
    }

    [Theory]
    [InlineData(1.1f)]
    [InlineData(-1.1f)]
    public async Task AcceptsBoundedResamplerOvershootWithoutAlteringHashedBytes(float overshoot)
    {
        float[] pcm = new float[48000];
        pcm[0] = overshoot;
        var evidence = await CedAudioTagger.BuildEvidenceAsync(pcm, Hash, "ced", "revision", Labels,
            (_, _) => Task.FromResult(new float[527]), CancellationToken.None);
        Assert.Matches("^[A-F0-9]{64}$", evidence.AudioInputSha256);

        float[] expected = new float[48000];
        expected[0] = overshoot;
        byte[] expectedBytes = new byte[expected.Length * sizeof(float)];
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(expectedBytes, overshoot);
        using var hash = System.Security.Cryptography.IncrementalHash.CreateHash(System.Security.Cryptography.HashAlgorithmName.SHA256);
        hash.AppendData(expectedBytes);
        Assert.Equal(Convert.ToHexString(hash.GetHashAndReset()), evidence.AudioInputSha256);
    }

    [Theory]
    [InlineData(1.1001f)]
    [InlineData(-1.1001f)]
    public async Task RejectsSamplesBeyondTheBoundedResamplerOvershoot(float sample)
    {
        float[] pcm = new float[48000];
        pcm[7] = sample;
        await Assert.ThrowsAsync<ArgumentException>(() => CedAudioTagger.BuildEvidenceAsync(pcm, Hash, "ced", "revision", Labels,
            (_, _) => throw new InvalidOperationException("Model should not run"), CancellationToken.None));
    }

    [Fact]
    public async Task RejectsInfiniteInputBeforeRunningModel()
    {
        float[] pcm = new float[48000];
        pcm[3] = float.PositiveInfinity;
        await Assert.ThrowsAsync<ArgumentException>(() => CedAudioTagger.BuildEvidenceAsync(pcm, Hash, "ced", "revision", Labels,
            (_, _) => throw new InvalidOperationException("Model should not run"), CancellationToken.None));
    }

    [Fact]
    public async Task SnapshotsCallerBufferBeforeHashingAndInference()
    {
        float[] pcm = new float[96000];
        var evidence = await CedAudioTagger.BuildEvidenceAsync(pcm, Hash, "ced", "revision", Labels,
            (window, _) =>
            {
                // Mutating the caller's array during inference must not alter the hashed input.
                pcm[0] = .5f;
                return Task.FromResult(new float[527]);
            }, CancellationToken.None);
        var expected = await CedAudioTagger.BuildEvidenceAsync(new float[96000], Hash, "ced", "revision", Labels,
            (_, _) => Task.FromResult(new float[527]), CancellationToken.None);
        Assert.Equal(expected.AudioInputSha256, evidence.AudioInputSha256);
    }

    [Theory]
    [InlineData(-0.01f)]
    [InlineData(1.01f)]
    public async Task RejectsOutOfRangeModelScores(float score)
    {
        await Assert.ThrowsAsync<InvalidDataException>(() => CedAudioTagger.BuildEvidenceAsync(new float[48000], Hash,
            "ced", "revision", Labels, (_, _) =>
            {
                float[] scores = new float[527];
                scores[0] = score;
                return Task.FromResult(scores);
            }, CancellationToken.None));
    }

    [Fact]
    public async Task RejectsNonFiniteModelScores()
    {
        await Assert.ThrowsAsync<InvalidDataException>(() => CedAudioTagger.BuildEvidenceAsync(new float[48000], Hash,
            "ced", "revision", Labels, (_, _) =>
            {
                float[] scores = new float[527];
                scores[3] = float.NaN;
                return Task.FromResult(scores);
            }, CancellationToken.None));
    }

    [Fact]
    public async Task RejectsInputBeyondTheMaximumSampleBudget()
    {
        float[] pcm = new float[AudioEventCandidatePlanner.MaximumSamples + 1];
        await Assert.ThrowsAsync<ArgumentException>(() => CedAudioTagger.BuildEvidenceAsync(pcm, Hash, "ced", "revision", Labels,
            (_, _) => throw new InvalidOperationException("Model should not run"), CancellationToken.None));
    }

    [Fact]
    public async Task HonorsCancellationBeforeRunningTheModel()
    {
        using var cancellation = new CancellationTokenSource();
        await cancellation.CancelAsync();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => CedAudioTagger.BuildEvidenceAsync(
            new float[48000], Hash, "ced", "revision", Labels,
            (_, _) => throw new InvalidOperationException("Model should not run"), cancellation.Token));
    }

    [Fact]
    public async Task RejectsDisambiguatedLabelsThatExceedTheLabelBudget()
    {
        string[] labels = [.. Labels];
        // 125 raw characters plus a "#526" suffix exceeds the 128 character score-key budget.
        labels[506] = labels[507] = new string('x', 125);
        await Assert.ThrowsAsync<ArgumentException>(() => CedAudioTagger.BuildEvidenceAsync(new float[48000], Hash,
            "ced", "revision", labels, (_, _) => Task.FromResult(new float[527]), CancellationToken.None));
    }

    [Fact]
    public async Task RejectsMissingLabelsArgument()
    {
        await Assert.ThrowsAsync<ArgumentNullException>(() => CedAudioTagger.BuildEvidenceAsync(new float[48000], Hash,
            "ced", "revision", null!, (_, _) => Task.FromResult(new float[527]), CancellationToken.None));
    }

    [Fact]
    public void ConstructorRejectsNullDependencies()
    {
        Assert.Throws<ArgumentNullException>(() => new CedAudioTagger(null!, null!));
        Assert.Throws<ArgumentNullException>(() => new CedAudioTagger(new BenchmarkModelPathResolver(), null!));
    }

    [Fact]
    public async Task RejectsIncorrectOutputSize()
    {
        await Assert.ThrowsAsync<InvalidDataException>(() => CedAudioTagger.BuildEvidenceAsync(new float[48000], Hash,
            "ced", "revision", Labels, (_, _) => Task.FromResult(new float[526]), CancellationToken.None));
    }

    [Fact]
    public async Task PreservesRepeatedLabelsByTheirDistinctClassIndices()
    {
        string[] labels = [.. Labels];
        labels[506] = labels[507] = labels[508] = "Inside";
        var evidence = await CedAudioTagger.BuildEvidenceAsync(new float[48000], Hash, "ced", "revision", labels,
            (_, _) =>
            {
                float[] scores = new float[527];
                scores[506] = .1f;
                scores[507] = .2f;
                scores[508] = .3f;
                return Task.FromResult(scores);
            }, CancellationToken.None);
        var window = Assert.Single(evidence.Windows);
        Assert.Equal(527, window.Scores.Count);
        Assert.Equal(.1f, window.Scores["Inside#506"]);
        Assert.Equal(.2f, window.Scores["Inside#507"]);
        Assert.Equal(.3f, window.Scores["Inside#508"]);
    }

    [Fact]
    public async Task RealPinnedCpuModelEmitsFinite527Scores()
    {
        string? root = Environment.GetEnvironmentVariable("TRACKDUB_TEST_CED_MODEL_ROOT");
        Assert.SkipWhen(string.IsNullOrWhiteSpace(root), "Set TRACKDUB_TEST_CED_MODEL_ROOT to run the verified model.");
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out var registry, out _));
        Assert.True(registry!.TryResolve(CedAudioTagger.ModelId, out var resolved));
        var tagger = new CedAudioTagger(new BenchmarkModelPathResolver(registry), registry);
        var evidence = await tagger.TagResolvedAsync(root!, resolved!.Entry, Hash, new float[4 * 16000], TestContext.Current.CancellationToken);
        Assert.Equal(2, evidence.Windows.Length);
        Assert.All(evidence.Windows, window =>
        {
            Assert.Equal(527, window.Scores.Count);
            Assert.All(window.Scores.Values, value => Assert.InRange(value, 0f, 1f));
        });
        _ = AudioEventCandidatePlanner.Derive(evidence);
    }
    [Fact]
    public async Task RealPinnedCpuModelReproducesReferenceSpeechAndMusicScores()
    {
        string? root = Environment.GetEnvironmentVariable("TRACKDUB_TEST_CED_MODEL_ROOT");
        string? audioPath = Environment.GetEnvironmentVariable("TRACKDUB_TEST_CED_AUDIO_F32");
        string? referencePath = Environment.GetEnvironmentVariable("TRACKDUB_TEST_CED_REFERENCE_JSON");
        Assert.SkipWhen(string.IsNullOrWhiteSpace(root) || string.IsNullOrWhiteSpace(audioPath) ||
            string.IsNullOrWhiteSpace(referencePath), "Set the CED model, PCM and reference environment paths.");
        byte[] bytes = await File.ReadAllBytesAsync(audioPath!, TestContext.Current.CancellationToken);
        var pcm = new float[bytes.Length / sizeof(float)];
        for (int i = 0; i < pcm.Length; i++)
            pcm[i] = System.Buffers.Binary.BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(i * sizeof(float)));
        using var doc = System.Text.Json.JsonDocument.Parse(
            await File.ReadAllBytesAsync(referencePath!, TestContext.Current.CancellationToken));
        string id = Path.GetFileNameWithoutExtension(audioPath);
        var expected = doc.RootElement.EnumerateArray().Where(row =>
            row.GetProperty("id").GetString() == id && row.GetProperty("window_seconds").GetInt32() == 3).ToArray();
        Assert.NotEmpty(expected);
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out var registry, out _));
        Assert.True(registry!.TryResolve(CedAudioTagger.ModelId, out var resolved));
        var tagger = new CedAudioTagger(new BenchmarkModelPathResolver(registry), registry);
        var evidence = await tagger.TagResolvedAsync(root!, resolved!.Entry, Hash, pcm, TestContext.Current.CancellationToken);
        Assert.Equal(expected.Length, evidence.Windows.Length);
        foreach (var row in expected)
        {
            var window = Assert.Single(evidence.Windows, x => x.StartSample == row.GetProperty("start_sample").GetInt32());
            var scores = row.GetProperty("scores");
            Assert.InRange(MathF.Abs(scores[0].GetSingle() - window.Scores["Speech"]), 0f, .02f);
            Assert.InRange(MathF.Abs(scores[137].GetSingle() - window.Scores["Music"]), 0f, .02f);
        }
    }
}
