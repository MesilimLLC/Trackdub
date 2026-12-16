using System.Buffers.Binary;
using System.Text;

namespace Trackdub.Inference.Onnx.Tests.Fixtures;

/// <summary>
/// Tiny in-memory ONNX protobuf serializer for building deterministic synthetic
/// <see cref="Microsoft.ML.OnnxRuntime.InferenceSession"/> graphs in unit tests.
/// </summary>
internal static class MinimalOnnxBuilder
{
    public const int ElemFloat = 1;
    public const int ElemInt64 = 7;

    public static byte[] BuildModel(
        string graphName,
        Action<GraphBuilder> configure,
        long irVersion = 9,
        long opsetVersion = 13)
    {
        var gb = new GraphBuilder(graphName);
        configure(gb);
        byte[] graphBytes = gb.Build();

        using var ms = new MemoryStream();
        WriteVarintField(ms, 1, irVersion);
        WriteBytesField(ms, 7, graphBytes);
        WriteBytesField(ms, 8, BuildOpsetImport(opsetVersion));
        return ms.ToArray();
    }

    private static byte[] BuildOpsetImport(long version)
    {
        using var ms = new MemoryStream();
        WriteStringField(ms, 1, string.Empty);
        WriteVarintField(ms, 2, version);
        return ms.ToArray();
    }

    internal sealed class GraphBuilder(string name)
    {
        private readonly List<byte[]> _nodes = [];
        private readonly List<byte[]> _initializers = [];
        private readonly List<byte[]> _inputs = [];
        private readonly List<byte[]> _outputs = [];

        public void AddInput(string tensorName, int elemType, params object[] dims) =>
            _inputs.Add(BuildValueInfo(tensorName, elemType, dims));

        public void AddOutput(string tensorName, int elemType, params object[] dims) =>
            _outputs.Add(BuildValueInfo(tensorName, elemType, dims));

        public void AddInt64Initializer(string tensorName, long[] dims, long[] values)
        {
            using var ms = new MemoryStream();
            foreach (long d in dims) WriteVarintField(ms, 1, d);
            WriteVarintField(ms, 2, ElemInt64);
            foreach (long v in values) WriteVarintField(ms, 7, v);
            WriteStringField(ms, 8, tensorName);
            _initializers.Add(ms.ToArray());
        }

        public void AddFloatInitializer(string tensorName, long[] dims, float[] values)
        {
            using var ms = new MemoryStream();
            foreach (long d in dims) WriteVarintField(ms, 1, d);
            WriteVarintField(ms, 2, ElemFloat);
            foreach (float v in values) WriteFixed32FloatField(ms, 4, v);
            WriteStringField(ms, 8, tensorName);
            _initializers.Add(ms.ToArray());
        }

        public void AddNode(
            string opType,
            string[] inputs,
            string[] outputs,
            params (string AttrName, long IntValue)[] intAttrs)
        {
            using var ms = new MemoryStream();
            foreach (string input in inputs) WriteStringField(ms, 1, input);
            foreach (string output in outputs) WriteStringField(ms, 2, output);
            WriteStringField(ms, 4, opType);
            foreach ((string attrName, long intValue) in intAttrs)
            {
                WriteBytesField(ms, 5, BuildIntAttr(attrName, intValue));
            }

            _nodes.Add(ms.ToArray());
        }

        public byte[] Build()
        {
            using var ms = new MemoryStream();
            foreach (byte[] node in _nodes) WriteBytesField(ms, 1, node);
            WriteStringField(ms, 2, name);
            foreach (byte[] init in _initializers) WriteBytesField(ms, 5, init);
            foreach (byte[] input in _inputs) WriteBytesField(ms, 11, input);
            foreach (byte[] output in _outputs) WriteBytesField(ms, 12, output);
            return ms.ToArray();
        }
    }

    private static byte[] BuildIntAttr(string attrName, long value)
    {
        using var ms = new MemoryStream();
        WriteStringField(ms, 1, attrName);
        WriteVarintField(ms, 3, value);
        WriteVarintField(ms, 20, 2); // AttributeType.INT
        return ms.ToArray();
    }

    private static byte[] BuildValueInfo(string tensorName, int elemType, object[] dims)
    {
        using var shapeMs = new MemoryStream();
        foreach (object dim in dims)
        {
            using var dimMs = new MemoryStream();
            if (dim is int i) WriteVarintField(dimMs, 1, i);
            else if (dim is long l) WriteVarintField(dimMs, 1, l);
            else if (dim is string s) WriteStringField(dimMs, 2, s);
            WriteBytesField(shapeMs, 1, dimMs.ToArray());
        }

        using var tensorTypeMs = new MemoryStream();
        WriteVarintField(tensorTypeMs, 1, elemType);
        WriteBytesField(tensorTypeMs, 2, shapeMs.ToArray());

        using var typeMs = new MemoryStream();
        WriteBytesField(typeMs, 1, tensorTypeMs.ToArray());

        using var viMs = new MemoryStream();
        WriteStringField(viMs, 1, tensorName);
        WriteBytesField(viMs, 2, typeMs.ToArray());
        return viMs.ToArray();
    }

    private static void WriteVarintField(Stream s, int fieldNumber, long value)
    {
        WriteTag(s, fieldNumber, 0);
        WriteVarint(s, unchecked((ulong)value));
    }

    private static void WriteStringField(Stream s, int fieldNumber, string value)
    {
        byte[] utf8 = Encoding.UTF8.GetBytes(value);
        WriteBytesField(s, fieldNumber, utf8);
    }

    private static void WriteBytesField(Stream s, int fieldNumber, byte[] bytes)
    {
        WriteTag(s, fieldNumber, 2);
        WriteVarint(s, (ulong)bytes.Length);
        s.Write(bytes);
    }

    private static void WriteFixed32FloatField(Stream s, int fieldNumber, float value)
    {
        WriteTag(s, fieldNumber, 5);
        Span<byte> buf = stackalloc byte[4];
        BinaryPrimitives.WriteSingleLittleEndian(buf, value);
        s.Write(buf);
    }

    private static void WriteTag(Stream s, int fieldNumber, int wireType) =>
        WriteVarint(s, (ulong)((fieldNumber << 3) | wireType));

    private static void WriteVarint(Stream s, ulong value)
    {
        while (value >= 0x80)
        {
            s.WriteByte((byte)((value & 0x7F) | 0x80));
            value >>= 7;
        }

        s.WriteByte((byte)value);
    }
}
