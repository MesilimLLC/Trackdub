using System.Buffers.Binary;
using System.Text;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Trackdub.Inference.Onnx.NativeCudaTensorRt;

/// <summary>
/// Builds the bytes of a minimal valid ONNX model used by the sacrificial CUDA probe process.
/// The graph is Conv(x, w) followed by Relu over small float tensors sized to engage the kernel
/// path: an elementwise-only model (Relu alone) never engages cuDNN, so it cannot reproduce the
/// native crash class this probe exists for (cuDNN/cuDNN-runtime version mismatch, broken
/// driver). The kernel <c>w</c> is encoded as a graph initializer rather than a runtime input
/// because classic TensorRT only assigns a Conv whose weights are constant; a runtime-input
/// weight would let the TRT EP fall back to CPU for the Conv and build no conv engine, hiding
/// the very nvinfer/cuDNN/cudart path the probe is meant to exercise. CUDA also takes the
/// constant-weight path. This encoding avoids shipping a binary asset; validity is pinned by a
/// test that round-trips these bytes through a CPU session.
/// </summary>
internal static class CudaProbeModel
{
    public const float ProbeInputValue = -2.5f;
    public const float ProbeWeightValue = 1.0f;
    private static readonly int[] InputShape = [1, 1, 8, 8];
    private static readonly int[] WeightShape = [1, 1, 3, 3];

    /// <summary>
    /// The probe inputs matching the model graph: the input plane filled with ProbeInputValue.
    /// The convolution kernel is a constant initializer baked into the model bytes, so it is not
    /// supplied at run time. Single source of truth for the child probe execution and the
    /// encoding-validity test.
    /// </summary>
    public static List<NamedOnnxValue> CreateInputs()
    {
        return
        [
            NamedOnnxValue.CreateFromTensor("x", new DenseTensor<float>(Fill(ProbeInputValue, InputShape), InputShape)),
        ];
    }

    private static float[] Fill(float value, int[] shape) =>
        Enumerable.Repeat(value, shape.Aggregate(1, static (a, b) => a * b)).ToArray();

    public static byte[] BuildProbeModel()
    {
        byte[] inputInfo = BuildValueInfo("x", InputShape);
        byte[] weightInitializer = BuildInitializer("w", WeightShape, ProbeWeightValue);
        byte[] outputInfo = BuildValueInfo(
            "y",
            [
                InputShape[0],
                InputShape[1],
                InputShape[2] - WeightShape[2] + 1,
                InputShape[3] - WeightShape[3] + 1,
            ]);

        byte[] convNode = Protobuf.Concat(
            Protobuf.StringField(1, "x"),
            Protobuf.StringField(1, "w"),
            Protobuf.StringField(2, "c"),
            Protobuf.StringField(4, "Conv"));
        byte[] reluNode = Protobuf.Concat(
            Protobuf.StringField(1, "c"),
            Protobuf.StringField(2, "y"),
            Protobuf.StringField(4, "Relu"));

        byte[] graph = Protobuf.Concat(
            Protobuf.LengthDelimited(1, convNode),
            Protobuf.LengthDelimited(1, reluNode),
            Protobuf.StringField(2, "probe"),
            Protobuf.LengthDelimited(5, weightInitializer),
            Protobuf.LengthDelimited(11, inputInfo),
            Protobuf.LengthDelimited(12, outputInfo));

        byte[] opset = Protobuf.VarintField(2, 13);

        return Protobuf.Concat(
            Protobuf.VarintField(1, 7),
            Protobuf.LengthDelimited(7, graph),
            Protobuf.LengthDelimited(8, opset));
    }

    private static byte[] BuildValueInfo(string name, int[] dimensions)
    {
        byte[] shape = [];
        foreach (int dimension in dimensions)
        {
            shape = Protobuf.Concat(shape, Protobuf.LengthDelimited(1, Protobuf.VarintField(1, (uint)dimension)));
        }

        byte[] tensorType = Protobuf.Concat(
            Protobuf.VarintField(1, 1),
            Protobuf.LengthDelimited(2, shape));
        return Protobuf.Concat(
            Protobuf.StringField(1, name),
            Protobuf.LengthDelimited(2, Protobuf.LengthDelimited(1, tensorType)));
    }

    /// <summary>
    /// Encodes a constant float tensor as a GraphProto initializer (TensorProto): dims (field 1),
    /// data_type FLOAT (field 2), name (field 8), and little-endian raw_data (field 9). Using
    /// raw_data keeps the encoding compact and independent of the packed-repeated defaults.
    /// </summary>
    private static byte[] BuildInitializer(string name, int[] dimensions, float value)
    {
        byte[] tensor = Protobuf.VarintField(2, 1);
        foreach (int dimension in dimensions)
        {
            tensor = Protobuf.Concat(tensor, Protobuf.VarintField(1, (uint)dimension));
        }

        tensor = Protobuf.Concat(tensor, Protobuf.StringField(8, name));
        return Protobuf.Concat(tensor, Protobuf.LengthDelimited(9, EncodeFloats(value, dimensions)));
    }

    private static byte[] EncodeFloats(float value, int[] dimensions)
    {
        int count = dimensions.Aggregate(1, static (a, b) => a * b);
        byte[] raw = new byte[count * sizeof(float)];
        for (int index = 0; index < count; index++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(index * sizeof(float)), value);
        }

        return raw;
    }

    private static class Protobuf
    {
        public static byte[] VarintField(int fieldNumber, uint value) =>
            Concat(Tag(fieldNumber, 0), Varint(value));

        public static byte[] StringField(int fieldNumber, string value) =>
            LengthDelimited(fieldNumber, Encoding.UTF8.GetBytes(value));

        public static byte[] LengthDelimited(int fieldNumber, byte[] payload) =>
            Concat(Tag(fieldNumber, 2), Varint((uint)payload.Length), payload);

        public static byte[] Concat(params byte[][] parts)
        {
            int length = 0;
            foreach (byte[] part in parts)
            {
                length += part.Length;
            }

            var result = new byte[length];
            int offset = 0;
            foreach (byte[] part in parts)
            {
                part.CopyTo(result, offset);
                offset += part.Length;
            }

            return result;
        }

        private static byte[] Tag(int fieldNumber, int wireType) => Varint((uint)((fieldNumber << 3) | wireType));

        private static byte[] Varint(uint value)
        {
            var bytes = new System.Collections.Generic.List<byte>(5);
            while (value > 0x7F)
            {
                bytes.Add((byte)((value & 0x7F) | 0x80));
                value >>= 7;
            }

            bytes.Add((byte)value);
            return bytes.ToArray();
        }
    }
}
