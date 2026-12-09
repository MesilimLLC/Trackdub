using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Trackdub.Inference.Onnx.Qwen3Tts.Models;

/// <summary>
/// CPU matrix math behind the Qwen3-TTS embedding projections. Weights arrive as row-major
/// <c>float[,]</c> arrays from <see cref="NpyReader"/>; they are read through a flat span so
/// <see cref="TensorPrimitives.Dot(ReadOnlySpan{float}, ReadOnlySpan{float})"/> can use SIMD.
/// </summary>
/// <remarks>
/// Results match a sequential scalar loop only to float rounding: SIMD dot products add the
/// terms in a different order.
/// </remarks>
internal static class ProjectionMath
{
    /// <summary>
    /// Tokens projected together. Each weight row (8 KB for 2,048 columns) is read once per block
    /// and reused for every token in it, while the block's inputs (about 256 KB) stay in cache.
    /// </summary>
    private const int BlockTokens = 32;

    /// <summary>Matrix-vector product: <c>output = weight @ input</c>, weight is (rows, cols).</summary>
    /// <param name="weight">Row-major weight matrix.</param>
    /// <param name="input">Vector with at least <c>cols</c> elements; extra elements are ignored.</param>
    /// <param name="output">Receives <c>rows</c> values.</param>
    public static void MatVec(float[,] weight, ReadOnlySpan<float> input, Span<float> output)
    {
        ArgumentNullException.ThrowIfNull(weight);
        int rows = weight.GetLength(0);
        int cols = weight.GetLength(1);
        ReadOnlySpan<float> flat = Flatten(weight);
        ReadOnlySpan<float> vector = input[..cols];

        for (int i = 0; i < rows; i++)
        {
            output[i] = TensorPrimitives.Dot(flat.Slice(i * cols, cols), vector);
        }
    }

    /// <summary>
    /// Projects every row of <paramref name="table"/>: <c>result[t] = weight @ table[t] + bias</c>,
    /// with each table row zero-padded to the weight width when it is narrower. Equivalent to
    /// calling <see cref="MatVec"/> per row and adding the bias, but processes tokens in blocks and
    /// runs the blocks in parallel.
    /// </summary>
    public static float[,] ProjectRows(float[,] table, float[,] weight, float[] bias)
    {
        ArgumentNullException.ThrowIfNull(table);
        ArgumentNullException.ThrowIfNull(weight);
        ArgumentNullException.ThrowIfNull(bias);

        int vocab = table.GetLength(0);
        int inDim = table.GetLength(1);
        int rows = weight.GetLength(0);
        int cols = weight.GetLength(1);
        if (inDim > cols)
        {
            throw new ArgumentException(
                $"Table width ({inDim}) exceeds the projection weight width ({cols}).", nameof(table));
        }

        if (bias.Length != rows)
        {
            throw new ArgumentException(
                $"Bias length ({bias.Length}) does not match the projection weight rows ({rows}).", nameof(bias));
        }

        var result = new float[vocab, rows];
        int blockCount = (vocab + BlockTokens - 1) / BlockTokens;
        Parallel.For(0, blockCount, block => ProjectBlock(table, weight, bias, result, block * BlockTokens));
        return result;
    }

    private static void ProjectBlock(float[,] table, float[,] weight, float[] bias, float[,] result, int first)
    {
        int inDim = table.GetLength(1);
        int rows = weight.GetLength(0);
        int cols = weight.GetLength(1);
        int count = Math.Min(BlockTokens, table.GetLength(0) - first);

        float[] inputBuffer = ArrayPool<float>.Shared.Rent(count * cols);
        float[] outputBuffer = ArrayPool<float>.Shared.Rent(count * rows);
        try
        {
            ReadOnlySpan<float> source = Flatten(table);
            ReadOnlySpan<float> flatWeight = Flatten(weight);
            Span<float> inputs = inputBuffer.AsSpan(0, count * cols);
            inputs.Clear();
            for (int b = 0; b < count; b++)
            {
                source.Slice((first + b) * inDim, inDim).CopyTo(inputs.Slice(b * cols, inDim));
            }

            for (int i = 0; i < rows; i++)
            {
                ReadOnlySpan<float> weightRow = flatWeight.Slice(i * cols, cols);
                float rowBias = bias[i];
                for (int b = 0; b < count; b++)
                {
                    outputBuffer[(b * rows) + i] = TensorPrimitives.Dot(weightRow, inputs.Slice(b * cols, cols)) + rowBias;
                }
            }

            // Blocks write disjoint rows of the result, so no synchronization is needed.
            Span<float> destination = FlattenWritable(result);
            for (int b = 0; b < count; b++)
            {
                outputBuffer.AsSpan(b * rows, rows).CopyTo(destination.Slice((first + b) * rows, rows));
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(inputBuffer);
            ArrayPool<float>.Shared.Return(outputBuffer);
        }
    }

    // A rank-2 array is stored as one contiguous row-major block, so its elements can be viewed
    // as a flat span without copying.
    private static ReadOnlySpan<float> Flatten(float[,] array) =>
        MemoryMarshal.CreateReadOnlySpan(
            ref Unsafe.As<byte, float>(ref MemoryMarshal.GetArrayDataReference(array)), array.Length);

    private static Span<float> FlattenWritable(float[,] array) =>
        MemoryMarshal.CreateSpan(
            ref Unsafe.As<byte, float>(ref MemoryMarshal.GetArrayDataReference(array)), array.Length);
}
