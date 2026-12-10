using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace Trackdub.Inference.Onnx.Qwen3Tts.Models;

/// <summary>
/// Read-only row-major float32 matrix, held either in memory or in a <c>.npy</c> file that is read
/// one row at a time.
/// </summary>
/// <remarks>
/// File-backed tables are for large lookup tables where each job touches only a few rows: the
/// 1.7B text embedding is 1.24 GB, but a job reads a few hundred of its 151,936 rows. Reads use
/// positional I/O, so concurrent lookups are safe and the OS page cache keeps hot rows.
/// </remarks>
internal sealed class NpyMatrix : IDisposable
{
    private readonly float[,]? _memory;
    private readonly SafeFileHandle? _file;
    private readonly long _dataOffset;

    private NpyMatrix(float[,] memory)
    {
        _memory = memory;
        Rows = memory.GetLength(0);
        Columns = memory.GetLength(1);
    }

    private NpyMatrix(SafeFileHandle file, long dataOffset, int rows, int columns)
    {
        _file = file;
        _dataOffset = dataOffset;
        Rows = rows;
        Columns = columns;
    }

    public int Rows { get; }

    public int Columns { get; }

    /// <summary>Wraps an in-memory table; the array is not copied.</summary>
    public static NpyMatrix FromArray(float[,] array)
    {
        ArgumentNullException.ThrowIfNull(array);
        return new NpyMatrix(array);
    }

    /// <summary>Opens a 2-D float32 <c>.npy</c> file, reading only its header.</summary>
    /// <exception cref="InvalidDataException">The file is not a 2-D float32 array or is truncated.</exception>
    public static NpyMatrix OpenFile(string path) => OpenFile(path, firstRow: 0, rowCount: null);

    /// <summary>
    /// Opens rows <paramref name="firstRow"/> to <paramref name="firstRow"/> + <paramref name="rowCount"/>
    /// of a 2-D float32 <c>.npy</c> file as a matrix of their own.
    /// </summary>
    public static NpyMatrix OpenFile(string path, int firstRow, int? rowCount)
    {
        SafeFileHandle handle = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete);
        try
        {
            string dtype;
            int[] shape;
            long dataOffset;
            // A FileStream built on the handle would close it when disposed, so the header is read
            // through a stream of its own.
            using (var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete))
            {
                (dtype, shape) = NpyReader.ReadHeader(stream);
                dataOffset = stream.Position;
            }

            if (dtype != "<f4")
                throw new InvalidDataException($"Expected float32 (<f4) in {path}, got {dtype}");
            if (shape.Length != 2)
                throw new InvalidDataException($"Expected a 2D array in {path}, got {shape.Length}D");

            long expectedLength = dataOffset + ((long)shape[0] * shape[1] * sizeof(float));
            long actualLength = RandomAccess.GetLength(handle);
            if (actualLength != expectedLength)
                throw new InvalidDataException(
                    $"{path} is {actualLength} bytes; a ({shape[0]}, {shape[1]}) float32 array needs {expectedLength}");

            int rows = rowCount ?? shape[0] - firstRow;
            if (firstRow < 0 || rows < 0 || (long)firstRow + rows > shape[0])
                throw new ArgumentOutOfRangeException(
                    nameof(rowCount), $"Rows {firstRow}..{firstRow + rows} are outside the {shape[0]} rows of {path}");

            long sectionOffset = dataOffset + ((long)firstRow * shape[1] * sizeof(float));
            return new NpyMatrix(handle, sectionOffset, rows, shape[1]);
        }
        catch
        {
            handle.Dispose();
            throw;
        }
    }

    /// <summary>Copies row <paramref name="row"/> into the first <see cref="Columns"/> elements of <paramref name="destination"/>.</summary>
    public void CopyRow(int row, Span<float> destination)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(row);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(row, Rows);
        if (destination.Length < Columns)
            throw new ArgumentException($"Destination must hold at least {Columns} elements", nameof(destination));

        Span<float> target = destination[..Columns];
        if (_memory is not null)
        {
            Flatten(_memory).Slice(row * Columns, Columns).CopyTo(target);
            return;
        }

        ReadExactly(_dataOffset + ((long)row * Columns * sizeof(float)), MemoryMarshal.AsBytes(target));
    }

    /// <summary>Returns the whole table as an array (the backing array itself when in memory).</summary>
    public float[,] ToArray()
    {
        if (_memory is not null)
            return _memory;

        var result = new float[Rows, Columns];
        Span<float> flat = MemoryMarshal.CreateSpan(
            ref Unsafe.As<byte, float>(ref MemoryMarshal.GetArrayDataReference(result)), result.Length);
        ReadExactly(_dataOffset, MemoryMarshal.AsBytes(flat));
        return result;
    }

    public void Dispose() => _file?.Dispose();

    private void ReadExactly(long offset, Span<byte> buffer)
    {
        while (!buffer.IsEmpty)
        {
            int read = RandomAccess.Read(_file!, buffer, offset);
            if (read == 0)
                throw new EndOfStreamException("NPY file ended before the requested data");
            buffer = buffer[read..];
            offset += read;
        }
    }

    private static ReadOnlySpan<float> Flatten(float[,] array) =>
        MemoryMarshal.CreateReadOnlySpan(
            ref Unsafe.As<byte, float>(ref MemoryMarshal.GetArrayDataReference(array)), array.Length);
}
