namespace Trackdub.Inference.Onnx.Tests;

/// <summary>
/// Hand-encoded minimal ONNX protobufs for tests that need real model metadata without
/// depending on a checked-in model file.
/// </summary>
internal static class TestOnnxModels
{
    public static byte[] BuildUnaryModel(string inputName, string outputName, long[] dims, string opType = "Identity")
    {
        byte[] node = Concat(
            FieldString(1, inputName),
            FieldString(2, outputName),
            FieldString(3, $"{opType}0"),
            FieldString(4, opType));
        byte[] input = BuildValueInfo(inputName, dims);
        byte[] output = BuildValueInfo(outputName, dims);
        byte[] graph = Concat(
            FieldBytes(1, node),
            FieldString(2, "test_graph"),
            FieldBytes(11, input),
            FieldBytes(12, output));
        byte[] opset = Concat(FieldVarint(2, 13));
        return Concat(
            FieldVarint(1, 8),
            FieldBytes(7, graph),
            FieldBytes(8, opset));
    }

    private static byte[] BuildValueInfo(string name, long[] dims)
    {
        var dimBytes = new List<byte[]>(dims.Length);
        for (int axis = 0; axis < dims.Length; axis++)
        {
            long dimension = dims[axis];
            byte[] dimMsg = dimension >= 0
                ? FieldVarint(1, (ulong)dimension)
                : FieldString(2, $"sym_{axis}");
            dimBytes.Add(FieldBytes(1, dimMsg));
        }

        byte[] shape = Concat(dimBytes.ToArray());
        byte[] tensor = Concat(FieldVarint(1, 1), FieldBytes(2, shape)); // FLOAT = 1
        byte[] type = FieldBytes(1, tensor);
        return Concat(FieldString(1, name), FieldBytes(2, type));
    }

    private static byte[] FieldVarint(int field, ulong value) =>
        [.. EncodeVarint((ulong)(field << 3)), .. EncodeVarint(value)];

    private static byte[] FieldString(int field, string value) =>
        FieldBytes(field, System.Text.Encoding.UTF8.GetBytes(value));

    private static byte[] FieldBytes(int field, byte[] payload) =>
        [.. EncodeVarint((ulong)((field << 3) | 2)), .. EncodeVarint((ulong)payload.Length), .. payload];

    private static byte[] EncodeVarint(ulong value)
    {
        var bytes = new List<byte>(10);
        do
        {
            byte b = (byte)(value & 0x7F);
            value >>= 7;
            if (value != 0) b |= 0x80;
            bytes.Add(b);
        } while (value != 0);
        return bytes.ToArray();
    }

    private static byte[] Concat(params byte[][] parts)
    {
        int total = parts.Sum(static p => p.Length);
        var result = new byte[total];
        int offset = 0;
        foreach (byte[] p in parts)
        {
            p.CopyTo(result, offset);
            offset += p.Length;
        }
        return result;
    }
}
