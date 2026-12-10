using System.Buffers.Binary;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

namespace Trackdub.Inference.Onnx.Qwen3Tts.Models;

/// <summary>Writes little-endian float32 arrays in NumPy <c>.npy</c> format v1.0.</summary>
internal static class NpyWriter
{
    /// <summary>Writes the header for a C-ordered (<paramref name="rows"/>, <paramref name="columns"/>) float32 array.</summary>
    public static void WriteFloat2DHeader(Stream stream, int rows, int columns)
    {
        string dict = string.Create(
            CultureInfo.InvariantCulture,
            $"{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {columns}), }}");

        // Magic (6) + version (2) + header length (2) + dict, padded with spaces and ended by a
        // newline so the data starts on a 64-byte boundary, as the format specifies.
        const int prefixLength = 10;
        int unpadded = prefixLength + dict.Length + 1;
        int padding = (64 - (unpadded % 64)) % 64;
        string header = dict + new string(' ', padding) + "\n";

        Span<byte> prefix = stackalloc byte[prefixLength];
        prefix[0] = 0x93;
        "NUMPY"u8.CopyTo(prefix[1..]);
        prefix[6] = 1;
        prefix[7] = 0;
        BinaryPrimitives.WriteUInt16LittleEndian(prefix[8..], checked((ushort)header.Length));
        stream.Write(prefix);
        stream.Write(Encoding.ASCII.GetBytes(header));
    }

    /// <summary>Writes the elements of <paramref name="array"/> in row-major order.</summary>
    public static void WriteFloat2DData(Stream stream, float[,] array)
    {
        ArgumentNullException.ThrowIfNull(array);
        ReadOnlySpan<float> flat = MemoryMarshal.CreateReadOnlySpan(
            ref Unsafe.As<byte, float>(ref MemoryMarshal.GetArrayDataReference(array)), array.Length);
        stream.Write(MemoryMarshal.AsBytes(flat));
    }

    /// <summary>Writes <paramref name="array"/> to <paramref name="path"/> as a complete <c>.npy</c> file.</summary>
    public static void WriteFloat2D(string path, float[,] array)
    {
        ArgumentNullException.ThrowIfNull(array);
        using var stream = File.Create(path);
        WriteFloat2DHeader(stream, array.GetLength(0), array.GetLength(1));
        WriteFloat2DData(stream, array);
    }
}
