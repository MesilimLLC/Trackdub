using Trackdub.Inference.Onnx.Qwen3Tts.Models;

namespace Trackdub.Inference.Onnx.Tests.Qwen3Tts;

public sealed class EmbeddingStoreTests : IDisposable
{
    private const int TextVocab = 10;
    private const int TextHidden = 8;
    private const int Fc1Out = 6;
    private const int Hidden = 4;
    private const int TalkerVocab = 12;
    private const int CpVocab = 5;
    private const int CpProjected = 3;
    private const float Tolerance = 1e-5f;

    private readonly string _root = Directory.CreateTempSubdirectory("embedding-store-").FullName;
    private readonly string _embeddings;
    private readonly string _cache;
    private readonly string _config;
    private readonly Random _random = new(42);
    private float[,] _talker = null!;
    private readonly float[][,] _cp = new float[15][,];
    private readonly float[,] _weight;
    private readonly float[] _bias;
    private readonly float[,] _text;

    public EmbeddingStoreTests()
    {
        _embeddings = Directory.CreateDirectory(Path.Join(_root, "embeddings")).FullName;
        _cache = Path.Join(_root, "cache");
        _config = Path.Join(_root, "config.json");
        File.WriteAllText(_config, """{"talker": {}, "code_predictor": {"hidden_size": 3}, "tts": {}}""");
        File.WriteAllText(Path.Join(_embeddings, "speaker_ids.json"), """{"vivian": 7}""");

        _text = Write("text_embedding.npy", Random(TextVocab, TextHidden));
        Write("text_projection_fc1_weight.npy", Random(Fc1Out, TextHidden));
        Write1D("text_projection_fc1_bias.npy", Fc1Out);
        Write("text_projection_fc2_weight.npy", Random(Hidden, Fc1Out));
        Write1D("text_projection_fc2_bias.npy", Hidden);
        _talker = Write("talker_codec_embedding.npy", Random(TalkerVocab, Hidden));
        for (int g = 0; g < 15; g++)
        {
            _cp[g] = Write($"cp_codec_embedding_{g}.npy", Random(CpVocab, Hidden));
        }

        _weight = Write("cp_projection_weight.npy", Random(CpProjected, Hidden));
        _bias = Write1D("cp_projection_bias.npy", CpProjected);
    }

    public void Dispose() => Directory.Delete(_root, recursive: true);

    [Fact]
    public void LookupsReturnTheFileRows()
    {
        using var store = new EmbeddingStore(_embeddings, _config, _cache);

        var text = new float[TextHidden];
        store.TextEmbedding(9, text);
        Assert.Equal(Row(_text, 9), text);

        var talker = new float[Hidden];
        store.TalkerCodecEmbedding(11, talker);
        Assert.Equal(Row(_talker, 11), talker);
        Assert.Equal(Row(_talker, 7), store.GetSpeakerEmbedding(store.GetSpeakerId("vivian")));

        var cp = new float[Hidden];
        store.CpCodecEmbedding(14, 4, cp);
        Assert.Equal(Row(_cp[14], 4), cp);
    }

    public enum CodecTable { Talker, LaterCodePredictorGroup }

    [Theory]
    [InlineData(CodecTable.Talker)]
    [InlineData(CodecTable.LaterCodePredictorGroup)]
    public void WrongCodecTableWidth_IsRejectedBeforeUse(CodecTable table)
    {
        var (fileName, rows) = table == CodecTable.Talker
            ? ("talker_codec_embedding.npy", TalkerVocab)
            : ("cp_codec_embedding_14.npy", CpVocab);
        Write(fileName, Random(rows, Hidden - 1));
        // This bundle does not expose the optional projection.
        File.Move(Path.Join(_embeddings, "cp_projection_bias.npy"), Path.Join(_root, "unused_projection_bias.npy"));

        var error = Assert.Throws<InvalidDataException>(() =>
        {
            using var store = new EmbeddingStore(_embeddings, _config, _cache);
        });
        Assert.Contains(fileName, error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void FirstLoad_ProjectsTablesAndWritesTheCache()
    {
        using (var store = new EmbeddingStore(_embeddings, _config, _cache))
        {
            AssertProjectedTablesMatchInputs(store);
        }

        string file = Assert.Single(Directory.GetFiles(_cache));
        Assert.EndsWith(".npy", file, StringComparison.Ordinal);
        Assert.Equal((TalkerVocab + (15 * CpVocab), CpProjected), Shape(file));

        using var cachedStore = new EmbeddingStore(_embeddings, _config, _cache);
        AssertProjectedTablesMatchInputs(cachedStore);
    }

    [Fact]
    public void LaterLoad_ReadsTheCachedTables()
    {
        using (new EmbeddingStore(_embeddings, _config, _cache))
        {
        }

        // Replace the cached values with a marker; a store that reads the cache returns them,
        // one that recomputes returns the real projection.
        string file = Assert.Single(Directory.GetFiles(_cache));
        var marker = new float[TalkerVocab + (15 * CpVocab), CpProjected];
        marker[0, 0] = 123f;
        marker[TalkerVocab + (2 * CpVocab) + 1, 2] = 456f;
        NpyWriter.WriteFloat2D(file, marker);

        using var store = new EmbeddingStore(_embeddings, _config, _cache);

        var row = new float[CpProjected];
        store.ProjectedTalkerCodecEmbedding(0, row);
        Assert.Equal([123f, 0f, 0f], row);
        store.ProjectedCpCodecEmbedding(2, 1, row);
        Assert.Equal([0f, 0f, 456f], row);
    }

    [Fact]
    public void ChangedInput_UsesANewCacheFile()
    {
        using (new EmbeddingStore(_embeddings, _config, _cache))
        {
        }

        _talker = Write("talker_codec_embedding.npy", Random(TalkerVocab, Hidden));
        File.SetLastWriteTimeUtc(Path.Join(_embeddings, "talker_codec_embedding.npy"), DateTime.UtcNow.AddMinutes(1));

        using (var store = new EmbeddingStore(_embeddings, _config, _cache))
        {
            AssertProjectedTablesMatchInputs(store);
        }

        Assert.Equal(2, Directory.GetFiles(_cache).Length);
    }

    [Fact]
    public void WrongShapeOrTruncatedCache_IsIgnored()
    {
        using (new EmbeddingStore(_embeddings, _config, _cache))
        {
        }

        string file = Assert.Single(Directory.GetFiles(_cache));
        NpyWriter.WriteFloat2D(file, new float[3, CpProjected]);
        using (var store = new EmbeddingStore(_embeddings, _config, _cache))
        {
            AssertProjectedTablesMatchInputs(store);
        }

        using (var stream = new FileStream(file, FileMode.Open))
        {
            stream.SetLength(stream.Length - 8);
        }

        using (var store = new EmbeddingStore(_embeddings, _config, _cache))
        {
            AssertProjectedTablesMatchInputs(store);
        }
    }

    [Fact]
    public void UnwritableCacheLocation_StillProjects()
    {
        string blocked = Path.Join(_root, "not-a-directory");
        File.WriteAllText(blocked, "x");

        using var store = new EmbeddingStore(_embeddings, _config, Path.Join(blocked, "cache"));

        AssertProjectedTablesMatchInputs(store);
        Assert.Empty(Directory.GetFiles(_root, "*.tmp", SearchOption.AllDirectories));
    }

    [Fact]
    public void Dispose_ReleasesTheFiles()
    {
        var store = new EmbeddingStore(_embeddings, _config, _cache);
        store.Dispose();

        Directory.Delete(_embeddings, recursive: true);
        Directory.Delete(_cache, recursive: true);
    }

    private void AssertProjectedTablesMatchInputs(EmbeddingStore store)
    {
        var row = new float[CpProjected];
        for (int t = 0; t < TalkerVocab; t++)
        {
            store.ProjectedTalkerCodecEmbedding(t, row);
            AssertClose(Project(_talker, t), row);
        }

        for (int g = 0; g < 15; g++)
        {
            for (int t = 0; t < CpVocab; t++)
            {
                store.ProjectedCpCodecEmbedding(g, t, row);
                AssertClose(Project(_cp[g], t), row);
            }
        }
    }

    private float[] Project(float[,] table, int row)
    {
        var result = new float[CpProjected];
        for (int i = 0; i < CpProjected; i++)
        {
            double sum = _bias[i];
            for (int j = 0; j < Hidden; j++)
            {
                sum += (double)_weight[i, j] * table[row, j];
            }

            result[i] = (float)sum;
        }

        return result;
    }

    private static void AssertClose(float[] expected, float[] actual)
    {
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.InRange(actual[i], expected[i] - Tolerance, expected[i] + Tolerance);
        }
    }

    private static (int Rows, int Columns) Shape(string path)
    {
        using NpyMatrix matrix = NpyMatrix.OpenFile(path);
        return (matrix.Rows, matrix.Columns);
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

    private float[,] Random(int rows, int cols)
    {
        var matrix = new float[rows, cols];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                matrix[i, j] = (float)((_random.NextDouble() * 2) - 1);
            }
        }

        return matrix;
    }

    private float[,] Write(string name, float[,] matrix)
    {
        NpyWriter.WriteFloat2D(Path.Join(_embeddings, name), matrix);
        return matrix;
    }

    // A 1-D array is written as a (1, n) file with its header rewritten to shape (n,).
    private float[] Write1D(string name, int length)
    {
        float[,] values = Random(1, length);
        string path = Path.Join(_embeddings, name);
        using (var stream = File.Create(path))
        {
            var header = new MemoryStream();
            NpyWriter.WriteFloat2DHeader(header, 1, length);
            string text = System.Text.Encoding.ASCII.GetString(header.ToArray(), 10, (int)header.Length - 10)
                .Replace($"(1, {length})", $"({length},)  ", StringComparison.Ordinal);
            byte[] prefix = header.ToArray()[..10];
            stream.Write(prefix);
            stream.Write(System.Text.Encoding.ASCII.GetBytes(text));
            NpyWriter.WriteFloat2DData(stream, values);
        }

        return Row(values, 0);
    }
}
