using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.ForcedAlignment;

namespace Trackdub.Inference.Onnx.Tests.ForcedAlignment;

public sealed class QwenForcedAlignerMaskTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task FullPrecisionModelChecksEveryPinnedFileBeforeInference(bool tamper)
    {
        var root = Directory.CreateTempSubdirectory("trackdub-aligner-");
        try
        {
            string[] files = ["onnx/model.onnx", "onnx/model.onnx_data", "config.json", "vocab.json", "merges.txt"];
            var hashes = new Dictionary<string, string>();
            foreach (string file in files)
            {
                string path = Path.Join(root.FullName, file);
                Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                byte[] payload = System.Text.Encoding.UTF8.GetBytes(file);
                await File.WriteAllBytesAsync(path, payload, TestContext.Current.CancellationToken);
                hashes[file] = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(payload));
            }

            using var aligner = new QwenForcedAligner(root.FullName, fullPrecision: true, fullPrecisionHashes: hashes);
            if (tamper)
            {
                await File.WriteAllTextAsync(Path.Join(root.FullName, "onnx/model.onnx_data"), "tampered", TestContext.Current.CancellationToken);
                await Assert.ThrowsAsync<InvalidDataException>(() => aligner.VerifyFullPrecisionFilesAsync(TestContext.Current.CancellationToken));
            }
            else
            {
                await aligner.VerifyFullPrecisionFilesAsync(TestContext.Current.CancellationToken);
            }
        }
        finally
        {
            root.Delete(recursive: true);
        }
    }

    [Fact]
    public void ExtractWithMask_ShortSequence_SetsValidPrefixAndZeroTail()
    {
        var extractor = new QwenAudioFeatureExtractor();
        float[] shortAudio = new float[160]; // 10 ms at 16 kHz -> 2 frames

        (DenseTensor<float> mel, DenseTensor<long> mask, int validFrames) = extractor.ExtractWithMask(shortAudio);

        Assert.Equal([1, 128, 3_000], mel.Dimensions.ToArray());
        Assert.Equal([1, 3_000], mask.Dimensions.ToArray());
        Assert.Equal(2, validFrames);
        Assert.Equal(1L, mask[0, 0]);
        Assert.Equal(1L, mask[0, 1]);
        Assert.Equal(0L, mask[0, 2]);
        Assert.Equal(0L, mask[0, 2_999]);
    }

    [Theory]
    [InlineData(0, 1)]
    [InlineData(32_000, 201)]      // 2.0 s
    [InlineData(101_394, 634)]     // ~6.34 s (source.wav length at 16 kHz)
    [InlineData(480_000, 3_000)]   // 30.0 s (full window)
    [InlineData(640_000, 3_000)]   // 40.0 s (trimmed to 30.0 s)
    public void ExtractWithMask_VariableLength_ComputesExpectedValidFramesAndMaskBoundary(
        int sampleCount,
        int expectedValidFrames)
    {
        var extractor = new QwenAudioFeatureExtractor();
        float[] audio = new float[sampleCount];

        (_, DenseTensor<long> mask, int validFrames) = extractor.ExtractWithMask(audio);

        Assert.Equal(expectedValidFrames, validFrames);
        for (int i = 0; i < expectedValidFrames; i++)
        {
            Assert.Equal(1L, mask[0, i]);
        }

        for (int i = expectedValidFrames; i < 3_000; i++)
        {
            Assert.Equal(0L, mask[0, i]);
        }
    }

    [Fact]
    public void CreateFeatureAttentionMaskInput_ConvertsToInt32Int64AndSingle()
    {
        var mask = new DenseTensor<long>(new long[] { 1, 1, 0, 0 }, [1, 4]);

        NamedOnnxValue int32Input = QwenForcedAligner.CreateFeatureAttentionMaskInput(mask, typeof(int), 4);
        Tensor<int> int32Tensor = int32Input.AsTensor<int>();
        Assert.Equal("feature_attention_mask", int32Input.Name);
        Assert.Equal([1, 1, 0, 0], int32Tensor.ToArray());

        NamedOnnxValue int64Input = QwenForcedAligner.CreateFeatureAttentionMaskInput(mask, typeof(long), 4);
        Assert.Equal([1L, 1L, 0L, 0L], int64Input.AsTensor<long>().ToArray());

        NamedOnnxValue floatInput = QwenForcedAligner.CreateFeatureAttentionMaskInput(mask, typeof(float), 4);
        Assert.Equal([1f, 1f, 0f, 0f], floatInput.AsTensor<float>().ToArray());
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(5)]
    public void CreateFeatureAttentionMaskInput_ThrowsWhenNumFramesOutOfRange(int numFrames)
    {
        var mask = new DenseTensor<long>(new long[] { 1, 1, 0, 0 }, [1, 4]);

        Assert.Throws<ArgumentOutOfRangeException>(
            () => QwenForcedAligner.CreateFeatureAttentionMaskInput(mask, typeof(int), numFrames));
    }
}
