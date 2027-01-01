using Microsoft.ML.OnnxRuntime;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Onnx.Qwen3Tts.Models;
using Trackdub.Inference.Onnx.Qwen3Tts.Pipeline;
using Xunit;

namespace Trackdub.Inference.Onnx.Tests.Qwen3Tts;

public sealed class VoiceCloneReferenceCacheTests : IDisposable
{
    private readonly string tempDir;

    public VoiceCloneReferenceCacheTests()
    {
        tempDir = Path.Join(Path.GetTempPath(), $"trackdub-vcl-cache-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
    }

    public void Dispose()
    {
        if (Directory.Exists(tempDir))
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void GetOrAdd_RepeatedIclCalls_ExtractsEmbeddingAndCodesOnce()
    {
        string wav = WriteTempFile("ref.wav", [1, 2, 3, 4]);
        var cache = new VoiceCloneReferenceCache();
        int embCalls = 0;
        int codeCalls = 0;

        var first = cache.GetOrAdd(
            wav,
            includeAudioCodes: true,
            _ => { embCalls++; return [0.5f, 1.0f]; },
            _ => { codeCalls++; return new long[1, 2, 16]; });

        var second = cache.GetOrAdd(
            wav,
            includeAudioCodes: true,
            _ => { embCalls++; return [9.0f]; },
            _ => { codeCalls++; return new long[1, 5, 16]; });

        Assert.Equal(1, embCalls);
        Assert.Equal(1, codeCalls);
        Assert.Same(first, second);
        Assert.Equal(1, cache.Count);
    }

    [Fact]
    public void GetOrAdd_EmbeddingThenIcl_ReusesEmbeddingAndPreservesCodesOnEmbeddingOnlyCall()
    {
        string wav = WriteTempFile("ref.wav", [1, 2, 3, 4]);
        var cache = new VoiceCloneReferenceCache();
        int embCalls = 0;
        int codeCalls = 0;

        var embOnly = cache.GetOrAdd(
            wav,
            includeAudioCodes: false,
            _ => { embCalls++; return [1.0f, 2.0f]; },
            _ => { codeCalls++; return new long[1, 3, 16]; });
        Assert.Null(embOnly.RefAudioCodes);
        Assert.Equal(1, embCalls);
        Assert.Equal(0, codeCalls);

        var upgraded = cache.GetOrAdd(
            wav,
            includeAudioCodes: true,
            _ => { embCalls++; return [9.0f]; },
            _ => { codeCalls++; return new long[1, 3, 16]; });
        Assert.Same(embOnly.SpeakerEmbedding, upgraded.SpeakerEmbedding);
        Assert.NotNull(upgraded.RefAudioCodes);
        Assert.Equal(1, embCalls);
        Assert.Equal(1, codeCalls);

        var afterUpgrade = cache.GetOrAdd(
            wav,
            includeAudioCodes: false,
            _ => { embCalls++; return [8.0f]; },
            _ => { codeCalls++; return new long[1, 4, 16]; });
        Assert.NotNull(afterUpgrade.RefAudioCodes);
        Assert.Same(upgraded.RefAudioCodes, afterUpgrade.RefAudioCodes);
        Assert.Equal(1, embCalls);
        Assert.Equal(1, codeCalls);
    }

    [Fact]
    public void GetOrAdd_ModifiedFile_InvalidatesCacheEntry()
    {
        string wav = WriteTempFile("ref.wav", [1, 2, 3, 4]);
        var cache = new VoiceCloneReferenceCache();
        int embCalls = 0;
        int codeCalls = 0;

        cache.GetOrAdd(
            wav,
            includeAudioCodes: true,
            _ => { embCalls++; return [1.0f]; },
            _ => { codeCalls++; return new long[1, 2, 16]; });

        File.WriteAllBytes(wav, [1, 2, 3, 4, 5, 6]);
        File.SetLastWriteTimeUtc(wav, File.GetLastWriteTimeUtc(wav).AddSeconds(2));

        cache.GetOrAdd(
            wav,
            includeAudioCodes: true,
            _ => { embCalls++; return [2.0f]; },
            _ => { codeCalls++; return new long[1, 3, 16]; });

        Assert.Equal(2, embCalls);
        Assert.Equal(2, codeCalls);
    }

    [Fact]
    public void GetOrAdd_ExceedingCapacity_EvictsLeastRecentlyUsed()
    {
        string a = WriteTempFile("a.wav", [1]);
        string b = WriteTempFile("b.wav", [2]);
        string c = WriteTempFile("c.wav", [3]);
        var cache = new VoiceCloneReferenceCache(maxEntries: 2);
        int aCalls = 0, bCalls = 0;

        cache.GetOrAdd(a, false, _ => { aCalls++; return [1f]; }, _ => new long[1, 1, 16]);
        cache.GetOrAdd(b, false, _ => { bCalls++; return [2f]; }, _ => new long[1, 1, 16]);
        // Touch A so B becomes least recently used.
        cache.GetOrAdd(a, false, _ => { aCalls++; return [1f]; }, _ => new long[1, 1, 16]);
        // Insert C -> evicts B.
        cache.GetOrAdd(c, false, _ => [3f], _ => new long[1, 1, 16]);

        Assert.Equal(2, cache.Count);
        cache.GetOrAdd(a, false, _ => { aCalls++; return [1f]; }, _ => new long[1, 1, 16]);
        cache.GetOrAdd(b, false, _ => { bCalls++; return [2f]; }, _ => new long[1, 1, 16]);

        Assert.Equal(1, aCalls);
        Assert.Equal(2, bCalls);
    }

    [Fact]
    public void Constructor_And_MissingFile_ValidateArguments()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new VoiceCloneReferenceCache(maxEntries: 0));
        var cache = new VoiceCloneReferenceCache();
        Assert.Throws<FileNotFoundException>(() =>
            cache.GetOrAdd(Path.Join(tempDir, "missing.wav"), false, _ => [1f], _ => new long[1, 1, 16]));
    }

    [Fact]
    public async Task SpeechTokenizer_UsesPooledSessionWithoutCreatingDirectSession()
    {
        string modelPath = WriteTempFile("tokenizer12hz_encode.onnx", [0x4F, 0x4E, 0x4E, 0x58]);
        using var pool = new InferenceSessionPool(maxSessions: 2, enableMemoryAdmission: false);
        int directFactoryCalls = 0;
        int pooledFactoryCalls = 0;
        byte[] identityModel = BuildIdentityOnnxModel();

        using var pin = await OnnxExecutionSessionFactory.PinPooledSingleAsync(
            new OnnxExecutionSessionFactory.PooledSessionRequest
            {
                EngineFamily = "qwen3-tts-speech-tok-test",
                Provider = ExecutionProviderKind.Cpu,
                CancellationToken = CancellationToken.None,
                Pool = pool,
                SessionFactory = (_, _) =>
                {
                    pooledFactoryCalls++;
                    return new InferenceSession(identityModel);
                },
            },
            modelPath);

        var pooled = new QwenPooledSession(pin);
        using (var tokenizer = new SpeechTokenizer(
            modelPath,
            () =>
            {
                directFactoryCalls++;
                throw new InvalidOperationException("Direct session factory must not be invoked when pooled.");
            },
            pooled))
        {
            // Confirm constructor did not invoke the direct factory and disposal releases the pin cleanly.
            Assert.Equal(0, directFactoryCalls);
            Assert.Equal(1, pooledFactoryCalls);
        }

        await Assert.ThrowsAsync<ObjectDisposedException>(() => pooled.AcquireAsync(TestContext.Current.CancellationToken));
    }

    private string WriteTempFile(string name, byte[] bytes)
    {
        string path = Path.Join(tempDir, name);
        File.WriteAllBytes(path, bytes);
        return path;
    }

    private static byte[] BuildIdentityOnnxModel() =>
    [
        0x08, 0x07, 0x3A, 0x3A, 0x0A, 0x10, 0x0A, 0x01, 0x78, 0x12, 0x01, 0x79, 0x22, 0x08,
        0x49, 0x64, 0x65, 0x6E, 0x74, 0x69, 0x74, 0x79, 0x12, 0x04, 0x74, 0x65, 0x73, 0x74,
        0x5A, 0x0F, 0x0A, 0x01, 0x78, 0x12, 0x0A, 0x0A, 0x08, 0x08, 0x01, 0x12, 0x04, 0x0A,
        0x02, 0x08, 0x01, 0x62, 0x0F, 0x0A, 0x01, 0x79, 0x12, 0x0A, 0x0A, 0x08, 0x08, 0x01,
        0x12, 0x04, 0x0A, 0x02, 0x08, 0x01, 0x42, 0x04, 0x0A, 0x00, 0x10, 0x09,
    ];
}
