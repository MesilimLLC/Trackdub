using Trackdub.Inference.Onnx.Qwen3Tts.Models;

namespace Trackdub.Inference.Onnx.Tests.Qwen3Tts;

public sealed class NpyMatrixTests : IDisposable
{
    private readonly string _directory = Directory.CreateTempSubdirectory("npy-matrix-").FullName;

    public void Dispose() => Directory.Delete(_directory, recursive: true);

    private static float[,] Sequence(int rows, int cols)
    {
        var matrix = new float[rows, cols];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                matrix[i, j] = (i * 100) + j + 0.5f;
            }
        }

        return matrix;
    }

    private static float[] Row(float[,] matrix, int row)
    {
        var values = new float[matrix.GetLength(1)];
        for (int j = 0; j < values.Length; j++)
        {
            values[j] = matrix[row, j];
        }

        return values;
    }

    [Fact]
    public void WrittenFile_IsReadByNpyReader_WithDataOn64ByteBoundary()
    {
        float[,] source = Sequence(7, 3);
        string path = Path.Join(_directory, "a.npy");

        NpyWriter.WriteFloat2D(path, source);

        Assert.Equal(source, NpyReader.ReadFloat2D(path));
        Assert.Equal(0, (new FileInfo(path).Length - (source.Length * sizeof(float))) % 64);
    }

    [Fact]
    public void OpenFile_CopiesRequestedRows()
    {
        float[,] source = Sequence(9, 5);
        string path = Path.Join(_directory, "a.npy");
        NpyWriter.WriteFloat2D(path, source);

        using NpyMatrix matrix = NpyMatrix.OpenFile(path);

        Assert.Equal(9, matrix.Rows);
        Assert.Equal(5, matrix.Columns);
        foreach (int row in new[] { 0, 4, 8 })
        {
            var buffer = new float[5];
            matrix.CopyRow(row, buffer);
            Assert.Equal(Row(source, row), buffer);
        }

        Assert.Equal(source, matrix.ToArray());
    }

    [Fact]
    public void CopyRow_WritesOnlyTheFirstColumnsOfALongerDestination()
    {
        string path = Path.Join(_directory, "a.npy");
        NpyWriter.WriteFloat2D(path, Sequence(2, 3));
        using NpyMatrix matrix = NpyMatrix.OpenFile(path);
        float[] buffer = [-1, -1, -1, -1];

        matrix.CopyRow(1, buffer);

        Assert.Equal([100.5f, 101.5f, 102.5f, -1], buffer);
    }

    [Fact]
    public void OpenFile_Section_ExposesOnlyItsRows()
    {
        float[,] source = Sequence(10, 4);
        string path = Path.Join(_directory, "a.npy");
        NpyWriter.WriteFloat2D(path, source);

        using NpyMatrix section = NpyMatrix.OpenFile(path, firstRow: 3, rowCount: 4);

        Assert.Equal(4, section.Rows);
        var buffer = new float[4];
        section.CopyRow(0, buffer);
        Assert.Equal(Row(source, 3), buffer);
        section.CopyRow(3, buffer);
        Assert.Equal(Row(source, 6), buffer);
        Assert.Throws<ArgumentOutOfRangeException>(() => section.CopyRow(4, buffer));
        Assert.Throws<ArgumentOutOfRangeException>(() => NpyMatrix.OpenFile(path, firstRow: 8, rowCount: 3));
    }

    [Fact]
    public void OpenFile_RejectsTruncatedFile()
    {
        string path = Path.Join(_directory, "a.npy");
        NpyWriter.WriteFloat2D(path, Sequence(4, 4));
        using (var stream = new FileStream(path, FileMode.Open))
        {
            stream.SetLength(stream.Length - 4);
        }

        Assert.Throws<InvalidDataException>(() => NpyMatrix.OpenFile(path));
    }

    [Fact]
    public void CopyRow_RejectsOutOfRangeRowAndShortDestination()
    {
        using NpyMatrix matrix = NpyMatrix.FromArray(Sequence(3, 2));

        Assert.Throws<ArgumentOutOfRangeException>(() => matrix.CopyRow(3, new float[2]));
        Assert.Throws<ArgumentOutOfRangeException>(() => matrix.CopyRow(-1, new float[2]));
        Assert.Throws<ArgumentException>(() => matrix.CopyRow(0, new float[1]));
    }

    [Fact]
    public void Dispose_ReleasesTheFile()
    {
        string path = Path.Join(_directory, "a.npy");
        NpyWriter.WriteFloat2D(path, Sequence(2, 2));
        NpyMatrix matrix = NpyMatrix.OpenFile(path);

        matrix.Dispose();

        Assert.Throws<ObjectDisposedException>(() => matrix.CopyRow(0, new float[2]));
        File.Delete(path);
    }
}
