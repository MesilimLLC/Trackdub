using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.ParakeetTdt;
using Xunit;

namespace Trackdub.Inference.Onnx.Tests.ParakeetTdt;

public sealed class ParakeetTdtDinRunnerTests
{
    [Fact]
    public void IsDinExportEntry_MatchesEncoderOnnxOnly()
    {
        Assert.True(ParakeetTdtDinRunner.IsDinExportEntry(Path.Join("models", "windows-rtx", "encoder.onnx")));
        Assert.True(ParakeetTdtDinRunner.IsDinExportEntry("windows-rtx/encoder.onnx"));
        Assert.True(ParakeetTdtDinRunner.IsDinExportEntry("encoder.onnx"));
        Assert.False(ParakeetTdtDinRunner.IsDinExportEntry("encoder-model.onnx"));
        Assert.False(ParakeetTdtDinRunner.IsDinExportEntry(string.Empty));
    }

    [Fact]
    public void ResolvePreprocessorPath_UsesParentSharedNemo128WhenAbsentInVariantDir()
    {
        string root = Path.Join(Path.GetTempPath(), $"parakeet-din-test-{Guid.NewGuid():N}");
        string rtx = Path.Join(root, "windows-rtx");
        Directory.CreateDirectory(rtx);
        try
        {
            Assert.Null(ParakeetTdtDinRunner.ResolvePreprocessorPath(rtx));
            Assert.False(ParakeetTdtDinRunner.IsBundleComplete(rtx));

            string sharedNemo = Path.Join(root, "nemo128.onnx");
            File.WriteAllText(sharedNemo, string.Empty);
            Assert.Equal(sharedNemo, ParakeetTdtDinRunner.ResolvePreprocessorPath(rtx));
            Assert.False(ParakeetTdtDinRunner.IsBundleComplete(rtx));

            foreach (string rel in new[] { "encoder.onnx", "predict_step.onnx", "metadata.json", "tokenizer.json" })
            {
                File.WriteAllText(Path.Join(rtx, rel), string.Empty);
            }

            Assert.True(ParakeetTdtDinRunner.IsBundleComplete(rtx));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void TransposeMelAndBuildMask_TransposesAndClampsValidLength()
    {
        var mel = new DenseTensor<float>([1, 2, 3]);
        mel[0, 0, 0] = 1f;
        mel[0, 1, 0] = 2f;
        mel[0, 0, 1] = 3f;
        mel[0, 1, 1] = 4f;
        mel[0, 0, 2] = 5f;
        mel[0, 1, 2] = 6f;

        (float[] transposed, bool[] mask) = ParakeetTdtDinRunner.TransposeMelAndBuildMask(
            mel, melLength: 2, out int frames, out int bins);

        Assert.Equal(3, frames);
        Assert.Equal(2, bins);
        Assert.Equal([1f, 2f, 3f, 4f, 5f, 6f], transposed);
        Assert.Equal([true, true, false], mask);
    }

    [Fact]
    public void LoadTokenizerPieces_SupportsArrayAndObjectVocabs()
    {
        string tempDir = Path.Join(Path.GetTempPath(), $"parakeet-din-tok-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string arrayPath = Path.Join(tempDir, "tok_array.json");
            File.WriteAllText(arrayPath, """{"model":{"vocab":[["\u2581hello",0.0],["<blk>",0.0]]}}""");
            string[] arrayPieces = ParakeetTdtDinRunner.LoadTokenizerPieces(arrayPath);
            Assert.Equal(["\u2581hello", "<blk>"], arrayPieces);
            Assert.False(ParakeetTdtDinRunner.IsControlPiece(arrayPieces[0]));
            Assert.True(ParakeetTdtDinRunner.IsControlPiece(arrayPieces[1]));

            string objPath = Path.Join(tempDir, "tok_obj.json");
            File.WriteAllText(objPath, """{"model":{"vocab":{"\u2581hi":0,"<unk>":1}}}""");
            string[] objPieces = ParakeetTdtDinRunner.LoadTokenizerPieces(objPath);
            Assert.Equal(["\u2581hi", "<unk>"], objPieces);
        }
        finally
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }

    [Theory]
    [InlineData(new bool[] { }, 0)]
    [InlineData(new bool[] { false, false, false }, 0)]
    [InlineData(new bool[] { true, true, true }, 3)]
    [InlineData(new bool[] { true, true, false, false }, 2)]
    [InlineData(new bool[] { false, true, false }, 2)]
    public void ComputeValidFrames_ReturnsOnePastLastTrueOrZero(bool[] mask, int expected)
    {
        var tensor = new DenseTensor<bool>(mask, [1, mask.Length]);
        Assert.Equal(expected, ParakeetTdtDinRunner.ComputeValidFrames(tensor, mask.Length));
    }

    [Fact]
    public void BuildPredictorProfile_MatchesMetadataDimensions()
    {
        var meta = new ParakeetTdtDinRunner.DinMetadata(
            BlankTokenId: 8192,
            MaxSymbolsPerStep: 10,
            DecoderHiddenSize: 640,
            JointDim: 640,
            NumDecoderLayers: 2,
            SampleRate: 16_000,
            HopLength: 160,
            SubsamplingFactor: 8,
            Durations: [0, 1, 2, 3, 4]);

        Assert.Equal(
            "input_id:1x1,hidden:2x1x640,cell:2x1x640,encoder_frame:1x1x640",
            ParakeetTdtDinRunner.BuildPredictorProfile(meta));
    }
}
