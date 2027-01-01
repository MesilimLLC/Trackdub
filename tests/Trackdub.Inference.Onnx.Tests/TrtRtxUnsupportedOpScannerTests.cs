using System.Text;
using Trackdub.Inference.Onnx.TensorRtRtx;
using Xunit;

namespace Trackdub.Inference.Onnx.Tests;

/// <summary>Unit tests for <see cref="TrtRtxUnsupportedOpScanner"/>.</summary>
public sealed class TrtRtxUnsupportedOpScannerTests
{
    /// <summary>Minimal protobuf Node.op_type encoding (field 4, wire type 2).</summary>
    private static byte[] OpType(string name)
    {
        byte[] nameBytes = Encoding.ASCII.GetBytes(name);
        byte[] marker = new byte[nameBytes.Length + 2];
        marker[0] = 0x22;
        marker[1] = (byte)nameBytes.Length;
        nameBytes.CopyTo(marker, 2);
        return marker;
    }

    private static byte[] EncodeVarint(ulong value)
    {
        var bytes = new List<byte>();
        do
        {
            byte b = (byte)(value & 0x7F);
            value >>= 7;
            if (value != 0)
            {
                b |= 0x80;
            }

            bytes.Add(b);
        }
        while (value != 0);
        return bytes.ToArray();
    }

    private static byte[] EncodeLengthDelimited(int fieldNumber, ReadOnlySpan<byte> payload)
    {
        byte[] tag = EncodeVarint((ulong)((fieldNumber << 3) | 2));
        byte[] len = EncodeVarint((ulong)payload.Length);
        byte[] result = new byte[tag.Length + len.Length + payload.Length];
        tag.CopyTo(result, 0);
        len.CopyTo(result, tag.Length);
        payload.CopyTo(result.AsSpan(tag.Length + len.Length));
        return result;
    }

    private static byte[] EncodeString(int fieldNumber, string value) =>
        EncodeLengthDelimited(fieldNumber, Encoding.UTF8.GetBytes(value));

    private static byte[] Concat(params byte[][] parts)
    {
        int total = parts.Sum(static p => p.Length);
        byte[] result = new byte[total];
        int offset = 0;
        foreach (byte[] part in parts)
        {
            part.CopyTo(result, offset);
            offset += part.Length;
        }

        return result;
    }

    private static byte[] BuildNodeProto(string opType, string? domain = null, params byte[][] attributes)
    {
        var parts = new List<byte[]> { EncodeString(4, opType) };
        if (domain is not null)
        {
            parts.Add(EncodeString(7, domain));
        }

        parts.AddRange(attributes);
        return Concat(parts.ToArray());
    }

    private static byte[] BuildGraphProto(byte[][] nodes, byte[]? extraInitializer = null)
    {
        var parts = nodes.Select(n => EncodeLengthDelimited(1, n)).ToList();
        if (extraInitializer is not null)
        {
            parts.Add(EncodeLengthDelimited(5, extraInitializer));
        }

        return Concat(parts.ToArray());
    }

    private static byte[] BuildModelProto(byte[] graph, params byte[][] functions)
    {
        var parts = new List<byte[]> { EncodeLengthDelimited(7, graph) };
        parts.AddRange(functions.Select(f => EncodeLengthDelimited(25, f)));
        return Concat(parts.ToArray());
    }

    private static byte[] BuildSubgraphAttribute(int fieldNumber, byte[] subgraph) =>
        EncodeLengthDelimited(5, EncodeLengthDelimited(fieldNumber, subgraph));

    private static byte[] BuildFunctionProto(params byte[][] nodes) =>
        Concat(nodes.Select(n => EncodeLengthDelimited(7, n)).ToArray());

    private static void WithTempModel(byte[] bytes, Action<string> test)
    {
        string path = Path.Join(Path.GetTempPath(), $"trt-scan-{Guid.NewGuid():N}.onnx");
        File.WriteAllBytes(path, bytes);
        try
        {
            TrtRtxUnsupportedOpScanner.ResetCache();
            test(path);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void FindUnsupportedOps_EmptyFile_ReturnsEmpty()
    {
        WithTempModel([], path =>
            Assert.Empty(TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path)));
    }

    [Fact]
    public void FindUnsupportedOps_StandardOpsOnly_ReturnsEmpty()
    {
        WithTempModel(
            Encoding.ASCII.GetBytes("LayerNormalization Gelu Add MatMul Softmax"),
            path => Assert.Empty(TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path)));
    }

    [Fact]
    public void FindUnsupportedOps_TensorNameContainingOpType_IsNotAHit()
    {
        // Surgery leaves tensor ids like ".../MultiHeadAttention_output_0"; those are not ops.
        WithTempModel(
            Encoding.ASCII.GetBytes("/encoder/encoders.0/self_attn/MultiHeadAttention_output_0 LayerNormalization"),
            path => Assert.Empty(TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path)));
    }

    [Fact]
    public void FindUnsupportedOps_SkipLayerNormalizationAndBiasGelu_AreReported()
    {
        using var stream = new MemoryStream();
        stream.Write("prefix "u8);
        stream.Write(OpType("SkipLayerNormalization"));
        stream.Write(" mid "u8);
        stream.Write(OpType("BiasGelu"));
        stream.Write(" suffix com.microsoft"u8);

        WithTempModel(stream.ToArray(), path =>
        {
            IReadOnlyList<string> ops = TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path);
            Assert.Contains("SkipLayerNormalization", ops);
            Assert.Contains("BiasGelu", ops);
            Assert.True(TrtRtxUnsupportedOpScanner.ContainsUnsupportedOps(path));
        });
    }

    [Fact]
    public void FindUnsupportedOps_MissingFile_ReturnsEmpty()
    {
        TrtRtxUnsupportedOpScanner.ResetCache();
        Assert.Empty(TrtRtxUnsupportedOpScanner.FindUnsupportedOps(
            Path.Join(Path.GetTempPath(), $"trt-scan-missing-{Guid.NewGuid():N}.onnx")));
    }

    [Fact]
    public void FindUnsupportedOps_StandardOnnxAttentionEmptyDomain_ReturnsEmpty()
    {
        byte[] model = BuildModelProto(BuildGraphProto([BuildNodeProto("Attention")]));
        WithTempModel(model, path =>
            Assert.Empty(TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path)));
    }

    [Fact]
    public void FindUnsupportedOps_StandardOnnxAttentionAiOnnxDomain_ReturnsEmpty()
    {
        byte[] model = BuildModelProto(BuildGraphProto([BuildNodeProto("Attention", domain: "ai.onnx")]));
        WithTempModel(model, path =>
            Assert.Empty(TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path)));
    }

    [Fact]
    public void FindUnsupportedOps_ContribMicrosoftAttention_IsReported()
    {
        byte[] model = BuildModelProto(BuildGraphProto([BuildNodeProto("Attention", domain: "com.microsoft")]));
        WithTempModel(model, path =>
        {
            IReadOnlyList<string> ops = TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path);
            Assert.Equal(["Attention"], ops);
            Assert.True(TrtRtxUnsupportedOpScanner.ContainsUnsupportedOps(path));
        });
    }

    [Fact]
    public void FindUnsupportedOps_StandardAttentionAlongsideContribSkipLayerNorm_ReportsOnlyContrib()
    {
        byte[] model = BuildModelProto(BuildGraphProto([
            BuildNodeProto("Attention", domain: ""),
            BuildNodeProto("SkipLayerNormalization", domain: "com.microsoft"),
        ]));
        WithTempModel(model, path =>
        {
            IReadOnlyList<string> ops = TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path);
            Assert.Equal(["SkipLayerNormalization"], ops);
        });
    }

    [Fact]
    public void FindUnsupportedOps_ContribAttentionInsideSubgraphAttribute_IsReported()
    {
        byte[] subG = BuildGraphProto([BuildNodeProto("Attention", domain: "com.microsoft")]);
        byte[] subGraphs = BuildGraphProto([BuildNodeProto("BiasGelu", domain: "com.microsoft")]);
        byte[] ifNode = BuildNodeProto(
            "If",
            domain: "",
            BuildSubgraphAttribute(6, subG),
            BuildSubgraphAttribute(11, subGraphs));
        byte[] model = BuildModelProto(BuildGraphProto([ifNode]));

        WithTempModel(model, path =>
        {
            IReadOnlyList<string> ops = TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path);
            Assert.Equal(["Attention", "BiasGelu"], ops);
        });
    }

    [Fact]
    public void FindUnsupportedOps_ContribAttentionInsideFunctionProto_IsReported()
    {
        byte[] fn = BuildFunctionProto(BuildNodeProto("Attention", domain: "com.microsoft"));
        byte[] model = BuildModelProto(BuildGraphProto([BuildNodeProto("Add")]), fn);

        WithTempModel(model, path =>
        {
            IReadOnlyList<string> ops = TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path);
            Assert.Equal(["Attention"], ops);
        });
    }

    [Fact]
    public void FindUnsupportedOps_ModelProtoWithLargeInitializer_SkipsWeightsAndDetectsContribOp()
    {
        // Embed a fake raw marker inside initializer weights to prove weights are skipped by Seek.
        byte[] fakeWeights = Concat(new byte[1024], OpType("SkipLayerNormalization"), new byte[1024]);
        byte[] model = BuildModelProto(BuildGraphProto(
            [BuildNodeProto("Attention", domain: ""), BuildNodeProto("FastGelu", domain: "com.microsoft")],
            extraInitializer: fakeWeights));

        WithTempModel(model, path =>
        {
            IReadOnlyList<string> ops = TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path);
            Assert.Equal(["FastGelu"], ops);
        });
    }

    [Fact]
    public void FindUnsupportedOps_DeeplyNestedSubgraphExceedingLimit_FallsBackAndReportsContribOp()
    {
        byte[] graph = BuildGraphProto([BuildNodeProto("Attention", domain: "com.microsoft")]);
        for (int i = 0; i < 17; i++)
        {
            graph = BuildGraphProto([BuildNodeProto("If", domain: "", BuildSubgraphAttribute(6, graph))]);
        }

        byte[] model = BuildModelProto(graph);
        WithTempModel(model, path =>
        {
            IReadOnlyList<string> ops = TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path);
            Assert.Equal(["Attention"], ops);
        });
    }

    [Fact]
    public void FindUnsupportedOps_OversizedDomainField_FallsBackAndReportsContribOp()
    {
        // Oversized domain on Attention would fail open as empty/standard domain if TryReadString returned true.
        // A separate com.microsoft NoOp provides the domain marker only when ScanRawMarkers fallback runs.
        string hugeDomain = new string('x', 65 * 1024);
        byte[] model = BuildModelProto(BuildGraphProto([
            BuildNodeProto("Attention", domain: hugeDomain),
            BuildNodeProto("NoOp", domain: "com.microsoft"),
        ]));

        WithTempModel(model, path =>
        {
            IReadOnlyList<string> ops = TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path);
            Assert.Equal(["Attention"], ops);
        });
    }

    [Fact]
    public void FindUnsupportedOps_VarintOverflowIn10thByte_FallsBackAndReportsContribOp()
    {
        // Field 99 (invalid/unknown varint) with 10-byte overflowing varint (10th byte = 0x02),
        // followed by a raw Attention + com.microsoft marker so fallback detection is exercised.
        byte[] overflowVarint = [0x98, 0x06, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x02];
        byte[] payload = Concat(
            overflowVarint,
            BuildGraphProto([BuildNodeProto("Attention", domain: "com.microsoft")]));

        WithTempModel(payload, path =>
        {
            IReadOnlyList<string> ops = TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path);
            Assert.Equal(["Attention"], ops);
        });
    }

    [Fact]
    public void FindUnsupportedOps_ContribMicrosoftMatMulNBits_IsReported()
    {
        byte[] model = BuildModelProto(BuildGraphProto([BuildNodeProto("MatMulNBits", domain: "com.microsoft")]));
        WithTempModel(model, path =>
        {
            IReadOnlyList<string> ops = TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path);
            Assert.Equal(["MatMulNBits"], ops);
            Assert.True(TrtRtxUnsupportedOpScanner.ContainsUnsupportedOps(path));
        });
    }

    [Fact]
    public void FindUnsupportedOps_StandardOnnxMatMulNBitsEmptyDomain_ReturnsEmpty()
    {
        byte[] model = BuildModelProto(BuildGraphProto([BuildNodeProto("MatMulNBits", domain: "")]));
        WithTempModel(model, path =>
            Assert.Empty(TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path)));
    }

    [Fact]
    public void FindUnsupportedOps_StandardOnnxMatMulNBitsAiOnnxDomain_ReturnsEmpty()
    {
        byte[] model = BuildModelProto(BuildGraphProto([BuildNodeProto("MatMulNBits", domain: "ai.onnx")]));
        WithTempModel(model, path =>
            Assert.Empty(TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path)));
    }

    [Fact]
    public void FindUnsupportedOps_ContribMicrosoftMatMulNBitsInsideSubgraphAttribute_IsReported()
    {
        byte[] subG = BuildGraphProto([BuildNodeProto("MatMulNBits", domain: "com.microsoft")]);
        byte[] ifNode = BuildNodeProto("If", domain: "", BuildSubgraphAttribute(6, subG));
        byte[] model = BuildModelProto(BuildGraphProto([ifNode]));
        WithTempModel(model, path =>
            Assert.Equal(["MatMulNBits"], TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path)));
    }

    [Fact]
    public void FindUnsupportedOps_ContribMicrosoftMatMulNBitsInsideFunctionProto_IsReported()
    {
        byte[] fn = BuildFunctionProto(BuildNodeProto("MatMulNBits", domain: "com.microsoft"));
        byte[] model = BuildModelProto(BuildGraphProto([BuildNodeProto("Add")]), fn);
        WithTempModel(model, path =>
            Assert.Equal(["MatMulNBits"], TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path)));
    }

    [Fact]
    public void FindUnsupportedOps_RawFallbackMatMulNBitsWithMicrosoftDomain_IsReported()
    {
        byte[] raw = Concat(
            [0xFF, 0xFF, 0xFF],
            OpType("MatMulNBits"),
            [0x3A, (byte)"com.microsoft".Length],
            System.Text.Encoding.ASCII.GetBytes("com.microsoft"));
        WithTempModel(raw, path =>
            Assert.Equal(["MatMulNBits"], TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path)));
    }

    [Fact]
    public void FindUnsupportedOps_RawFallbackMatMulNBitsWithoutMicrosoftDomain_ReturnsEmpty()
    {
        byte[] raw = Concat([0xFF, 0xFF, 0xFF], OpType("MatMulNBits"));
        WithTempModel(raw, path =>
            Assert.Empty(TrtRtxUnsupportedOpScanner.FindUnsupportedOps(path)));
    }
}
