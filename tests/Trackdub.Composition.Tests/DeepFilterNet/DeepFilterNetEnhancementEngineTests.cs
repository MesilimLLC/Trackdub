using Trackdub.Composition.DeepFilterNet;
using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Inference.Onnx;
using Trackdub.Inference.Onnx.DeepFilterNet;

namespace Trackdub.Composition.Tests.DeepFilterNet;

public sealed class DeepFilterNetEnhancementEngineTests
{
    [Fact]
    public void BuildBackendProfile_WithoutProviderTag_KeepsLegacyProfile()
    {
        Assert.Equal("atten-lim-6db", DeepFilterNetEnhancementEngine.BuildBackendProfile(6, null));
        Assert.Equal("unlimited", DeepFilterNetEnhancementEngine.BuildBackendProfile(0, null));
    }

    [Fact]
    public void BuildBackendProfile_WithProviderTag_AppendsEffectiveProvider()
    {
        Assert.Equal(
            "atten-lim-6db/tensorrt-rtx",
            DeepFilterNetEnhancementEngine.BuildBackendProfile(6, "tensorrt-rtx"));
        Assert.Equal(
            "unlimited/cuda",
            DeepFilterNetEnhancementEngine.BuildBackendProfile(0, "cuda"));
    }

    [Fact]
    public void Constructor_RejectsUndefinedProvider()
    {
        var paths = new DeepFilterNetModelPaths(
            "root",
            Path.Join("root", "enc.onnx"),
            Path.Join("root", "erb_dec.onnx"),
            Path.Join("root", "df_dec.onnx"),
            CommercialAllowed: true,
            CommercialUseVerified: true);

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new DeepFilterNetEnhancementEngine(paths, provider: (ExecutionProviderKind)999));
    }

    [Fact]
    public void EnsureRequiredProvider_WhenRequiredAndEffectiveProviderDiffers_Throws()
    {
        InvalidOperationException exception = Assert.Throws<InvalidOperationException>(() =>
            DeepFilterNetEnhancementEngine.EnsureRequiredProvider(
                ExecutionProviderKind.Cuda,
                "cpu",
                requirePreferredProvider: true));

        Assert.Contains("cuda", exception.Message, StringComparison.Ordinal);
        Assert.Contains("cpu", exception.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(ExecutionProviderKind.Cpu, "cpu")]
    [InlineData(ExecutionProviderKind.DirectMl, "dml")]
    [InlineData(ExecutionProviderKind.Cuda, "cuda")]
    [InlineData(ExecutionProviderKind.TensorRTRtx, "tensorrt-rtx")]
    public void EnsureRequiredProvider_WhenRequiredAndEffectiveProviderMatches_DoesNotThrow(
        ExecutionProviderKind requestedProvider,
        string selectedProvider)
    {
        DeepFilterNetEnhancementEngine.EnsureRequiredProvider(
            requestedProvider,
            selectedProvider,
            requirePreferredProvider: true);
    }

    [Fact]
    public void EnsureRequiredProvider_WhenNotRequired_AllowsFallback()
    {
        DeepFilterNetEnhancementEngine.EnsureRequiredProvider(
            ExecutionProviderKind.Cuda,
            "cpu",
            requirePreferredProvider: false);
    }

    // Live-model test, skipped unless TRACKDUB_DF_MODEL_DIR points at a directory
    // containing enc.onnx, erb_dec.onnx and df_dec.onnx (same gate as the
    // Inference.Tests DeepFilterNet integration tests). Set
    // TRACKDUB_DF_TEST_PROVIDER (for example "trt-rtx" or "cuda") to exercise a
    // GPU provider through the production engine; the run then requires that
    // provider instead of silently falling back.
    [Fact]
    public async Task EnhanceAsync_LiveModel_ProducesEnhancedWav()
    {
        string? root = Environment.GetEnvironmentVariable("TRACKDUB_DF_MODEL_DIR");
        if (string.IsNullOrWhiteSpace(root)
            || !File.Exists(Path.Join(root, "enc.onnx"))
            || !File.Exists(Path.Join(root, "erb_dec.onnx"))
            || !File.Exists(Path.Join(root, "df_dec.onnx")))
        {
            Assert.Skip("Set TRACKDUB_DF_MODEL_DIR to a directory containing enc.onnx, erb_dec.onnx and df_dec.onnx to run this integration test.");
        }

        ExecutionProviderKind provider = ExecutionProviderKind.Cpu;
        string? providerTag = Environment.GetEnvironmentVariable("TRACKDUB_DF_TEST_PROVIDER");
        if (!string.IsNullOrWhiteSpace(providerTag))
        {
            if (!ExecutionProviderTokens.TryParseCli(providerTag, out ExecutionProviderKind? parsed)
                || parsed is not { } kind
                || !Enum.IsDefined(kind))
            {
                throw new InvalidOperationException(
                    $"TRACKDUB_DF_TEST_PROVIDER='{providerTag}' does not resolve to a defined execution provider.");
            }

            provider = kind;
        }

        string tempRoot = Path.Join(Path.GetTempPath(), $"trackdub-df-engine-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempRoot);
        try
        {
            string sourcePath = Path.Join(tempRoot, "source.wav");
            string destinationPath = Path.Join(tempRoot, "enhanced.wav");
            WriteSilentPcm16Wav(sourcePath, sampleRate: 16000, sampleCount: 16000);

            var paths = new DeepFilterNetModelPaths(
                root,
                Path.Join(root, "enc.onnx"),
                Path.Join(root, "erb_dec.onnx"),
                Path.Join(root, "df_dec.onnx"),
                CommercialAllowed: true,
                CommercialUseVerified: true);
            var engine = new DeepFilterNetEnhancementEngine(
                paths,
                provider: provider,
                requirePreferredProvider: provider != ExecutionProviderKind.Cpu,
                hasExplicitProviderPreference: provider != ExecutionProviderKind.Cpu);

            SpeechAudioEnhancementResult result = await engine.EnhanceAsync(
                new SpeechAudioEnhancementRequest(sourcePath, destinationPath),
                TestContext.Current.CancellationToken);

            Assert.Equal(SpeechAudioEnhancementBackend.DeepFilterNet, result.Backend);
            Assert.True(File.Exists(destinationPath));
            Assert.True(new FileInfo(destinationPath).Length > 44);
            if (provider != ExecutionProviderKind.Cpu)
            {
                // GPU runs carry the exact effective provider label in the profile; a
                // silent CPU fallback (".../cpu") must not pass as a GPU run.
                string expectedProviderLabel = ProviderNames.FormatProviderLabel(provider);
                Assert.Equal($"atten-lim-6db/{expectedProviderLabel}", result.BackendProfile);
            }
        }
        finally
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    private static void WriteSilentPcm16Wav(string path, int sampleRate, int sampleCount)
    {
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);
        int dataBytes = sampleCount * sizeof(short);
        writer.Write("RIFF"u8);
        writer.Write(36 + dataBytes);
        writer.Write("WAVE"u8);
        writer.Write("fmt "u8);
        writer.Write(16);
        writer.Write((short)1);
        writer.Write((short)1);
        writer.Write(sampleRate);
        writer.Write(sampleRate * sizeof(short));
        writer.Write((short)sizeof(short));
        writer.Write((short)16);
        writer.Write("data"u8);
        writer.Write(dataBytes);
        writer.Write(new byte[dataBytes]);
    }
}
