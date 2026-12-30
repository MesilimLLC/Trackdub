using System.Buffers.Binary;
using System.Text;
using Microsoft.ML.OnnxRuntime;
using Trackdub.Inference.Onnx.ActiveSpeaking;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class TalkNetCandidateScorerTests
{
    [Fact]
    public void PreservesRawGrayscaleAndDoesNotRepeatFinalFrame()
    {
        const int pixels = 112 * 112;
        var frames = new byte[3 * pixels];
        Array.Fill(frames, (byte)13, 0, pixels);
        Array.Fill(frames, (byte)249, pixels, pixels);
        Array.Fill(frames, (byte)67, 2 * pixels, pixels);
        var prepared = TalkNetCandidateScorer.Prepare(new short[3 * 640], frames, 3,
            TestContext.Current.CancellationToken);
        Assert.Equal(2, prepared.Mfcc.UsableVideoFrames);
        Assert.Equal(1, prepared.Mfcc.UnscoredTrailingVideoFrames);
        Assert.Equal(2 * pixels, prepared.FacePixels.Length);
        Assert.All(prepared.FacePixels.Take(pixels), b => Assert.Equal(13f, b));
        Assert.All(prepared.FacePixels.Skip(pixels), b => Assert.Equal(249f, b));
    }

    [Fact]
    public void RejectsMouthSizeInsteadOfFullFaceAndMissingFrames()
    {
        Assert.Throws<ArgumentException>(() => TalkNetCandidateScorer.Prepare(new short[1280],
            new byte[2 * 96 * 96], 2, TestContext.Current.CancellationToken));
        Assert.Throws<ArgumentException>(() => TalkNetCandidateScorer.Prepare(new short[1280],
            new byte[112 * 112], 2, TestContext.Current.CancellationToken));
    }

    [Fact]
    public void ScoreRejectsNullSessionAndMismatchedGraphSignature()
    {
        var ct = TestContext.Current.CancellationToken;
        var pcm = new short[3 * 640];
        var faces = new byte[3 * 112 * 112];

        Assert.Throws<ArgumentNullException>(() =>
            TalkNetCandidateScorer.Score(null!, pcm, faces, 3, ct));

        using var mismatch = new InferenceSession(Spleeter.SpleeterInputNameResolutionTests.MinimalOnnxIdentityModel);
        Assert.Throws<InvalidDataException>(() =>
            TalkNetCandidateScorer.Score(mismatch, pcm, faces, 3, ct));
    }

    [Fact]
    public void ScoreReturnsScoresAndRejectsNonFiniteOutputs()
    {
        var ct = TestContext.Current.CancellationToken;
        var pcm = new short[3 * 640];
        var faces = new byte[3 * 112 * 112];
        Array.Fill(faces, (byte)42);

        using var validSession = new InferenceSession(BuildTalkNetTestModel(divideByZero: false));
        var result = TalkNetCandidateScorer.Score(validSession, pcm, faces, 3, ct);
        Assert.Equal(2, result.RawScores.Length);
        Assert.Equal(1, result.UnscoredTrailingVideoFrames);
        Assert.All(result.RawScores, s => Assert.Equal(42f, s, 0.01f));

        using var nanSession = new InferenceSession(BuildTalkNetTestModel(divideByZero: true));
        Assert.Throws<InvalidDataException>(() =>
            TalkNetCandidateScorer.Score(nanSession, pcm, faces, 3, ct));
    }

    private static byte[] BuildTalkNetTestModel(bool divideByZero)
    {
        // Opset 13 graph with inputs inputA [1, T_a, 13] and inputV [1, T_v, 112, 112],
        // output scores [T_v] = ReduceMean(inputV, axes=[0,2,3], keepdims=0) (optionally / 0).
        var nodes = new List<byte[]>
        {
            Node("ReduceMean", ["inputV"], [divideByZero ? "mean" : "scores"],
                AttrInts("axes", [0, 2, 3]),
                AttrInt("keepdims", 0))
        };
        var initializers = new List<byte[]>();
        if (divideByZero)
        {
            initializers.Add(FloatScalarInitializer("zero", 0f));
            nodes.Add(Node("Div", ["mean", "zero"], ["scores"]));
        }

        byte[] graph = Concat(
            nodes.Select(n => FieldBytes(1, n))
            .Concat([FieldBytes(2, Encoding.UTF8.GetBytes("talknet_test"))])
            .Concat(initializers.Select(i => FieldBytes(5, i)))
            .Concat([
                FieldBytes(11, ValueInfo("inputA", [1, -1, 13])),
                FieldBytes(11, ValueInfo("inputV", [1, -1, 112, 112])),
                FieldBytes(12, ValueInfo("scores", [-1]))
            ]));

        return Concat([
            FieldVarint(1, 8), // ir_version = 8
            FieldBytes(7, graph),
            FieldBytes(8, Concat([FieldVarint(2, 13)])) // opset_import: version 13
        ]);
    }

    private static byte[] Node(string opType, string[] inputs, string[] outputs, params byte[][] attrs) =>
        Concat(inputs.Select(i => FieldString(1, i))
            .Concat(outputs.Select(o => FieldString(2, o)))
            .Concat([FieldString(4, opType)])
            .Concat(attrs.Select(a => FieldBytes(5, a))));

    private static byte[] AttrInt(string name, long value) =>
        Concat([FieldString(1, name), FieldVarint(3, (ulong)value), FieldVarint(20, 2)]);

    private static byte[] AttrInts(string name, long[] values) =>
        Concat([FieldString(1, name), FieldVarint(20, 7), .. values.Select(v => FieldVarint(8, (ulong)v))]);

    private static byte[] FloatScalarInitializer(string name, float value)
    {
        byte[] raw = new byte[4];
        BinaryPrimitives.WriteSingleLittleEndian(raw, value);
        return Concat([FieldVarint(2, 1), FieldString(8, name), FieldBytes(9, raw)]);
    }

    private static byte[] ValueInfo(string name, long[] dims)
    {
        byte[] shape = Concat(dims.Select(d =>
            FieldBytes(1, d < 0 ? FieldString(2, "T") : FieldVarint(1, (ulong)d))));
        byte[] tensorType = Concat([FieldVarint(1, 1), FieldBytes(2, shape)]);
        byte[] typeProto = FieldBytes(1, tensorType);
        return Concat([FieldString(1, name), FieldBytes(2, typeProto)]);
    }

    private static byte[] FieldString(int field, string value) => FieldBytes(field, Encoding.UTF8.GetBytes(value));
    private static byte[] FieldBytes(int field, byte[] value) => Concat([Varint((ulong)((field << 3) | 2)), Varint((ulong)value.Length), value]);
    private static byte[] FieldVarint(int field, ulong value) => Concat([Varint((ulong)((field << 3) | 0)), Varint(value)]);

    private static byte[] Varint(ulong value)
    {
        var bytes = new List<byte>();
        while (value >= 0x80)
        {
            bytes.Add((byte)((value & 0x7F) | 0x80));
            value >>= 7;
        }
        bytes.Add((byte)value);
        return [.. bytes];
    }

    private static byte[] Concat(IEnumerable<byte[]> parts)
    {
        int total = parts.Sum(p => p.Length);
        var result = new byte[total];
        int offset = 0;
        foreach (var part in parts)
        {
            part.CopyTo(result, offset);
            offset += part.Length;
        }
        return result;
    }
}
