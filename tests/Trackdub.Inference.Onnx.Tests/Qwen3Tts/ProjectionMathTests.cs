using Trackdub.Inference.Onnx.Qwen3Tts.Models;

namespace Trackdub.Inference.Onnx.Tests.Qwen3Tts;

public sealed class ProjectionMathTests
{
    // SIMD dot products add terms in a different order than a sequential loop, so results are
    // compared with a tolerance against a double-precision reference rather than bit for bit.
    private const double Tolerance = 1e-3;

    private static float[,] RandomMatrix(Random random, int rows, int cols)
    {
        var matrix = new float[rows, cols];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                matrix[i, j] = (float)((random.NextDouble() * 2) - 1);
            }
        }

        return matrix;
    }

    private static float[] RandomVector(Random random, int length)
    {
        var vector = new float[length];
        for (int i = 0; i < length; i++)
        {
            vector[i] = (float)((random.NextDouble() * 2) - 1);
        }

        return vector;
    }

    private static double Reference(float[,] weight, int row, float[,]? table, int tableRow, float[]? vector, float bias)
    {
        double sum = 0;
        for (int j = 0; j < weight.GetLength(1); j++)
        {
            double x = vector is not null
                ? vector[j]
                : j < table!.GetLength(1) ? table[tableRow, j] : 0.0;
            sum += weight[row, j] * x;
        }

        return sum + bias;
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(3, 5)]
    [InlineData(17, 33)]
    [InlineData(64, 128)]
    [InlineData(1024, 2048)]
    public void MatVec_matches_a_double_precision_reference(int rows, int cols)
    {
        var random = new Random(1234);
        float[,] weight = RandomMatrix(random, rows, cols);
        float[] input = RandomVector(random, cols);
        var output = new float[rows];

        ProjectionMath.MatVec(weight, input, output);

        for (int i = 0; i < rows; i++)
        {
            Assert.Equal(Reference(weight, i, null, 0, input, 0f), output[i], Tolerance);
        }
    }

    [Fact]
    public void MatVec_ignores_input_elements_beyond_the_weight_width()
    {
        var random = new Random(99);
        float[,] weight = RandomMatrix(random, 6, 10);
        float[] exact = RandomVector(random, 10);
        float[] longer = [.. exact, 123f, -456f, 789f];
        var fromExact = new float[6];
        var fromLonger = new float[6];

        ProjectionMath.MatVec(weight, exact, fromExact);
        ProjectionMath.MatVec(weight, longer, fromLonger);

        Assert.Equal(fromExact, fromLonger);
    }

    [Theory]
    [InlineData(1, 4, 5, 4)]       // single token
    [InlineData(32, 13, 9, 13)]    // exactly one block
    [InlineData(65, 33, 17, 33)]   // two full blocks plus a partial one
    [InlineData(70, 10, 7, 16)]    // table narrower than the weight: rows are zero-padded
    public void ProjectRows_matches_the_per_row_reference_with_bias(int vocab, int inDim, int rows, int cols)
    {
        var random = new Random(4321);
        float[,] table = RandomMatrix(random, vocab, inDim);
        float[,] weight = RandomMatrix(random, rows, cols);
        float[] bias = RandomVector(random, rows);

        float[,] result = ProjectionMath.ProjectRows(table, weight, bias);

        Assert.Equal(vocab, result.GetLength(0));
        Assert.Equal(rows, result.GetLength(1));
        for (int t = 0; t < vocab; t++)
        {
            for (int i = 0; i < rows; i++)
            {
                Assert.Equal(Reference(weight, i, table, t, null, bias[i]), result[t, i], Tolerance);
            }
        }
    }

    [Fact]
    public void ProjectRows_agrees_with_MatVec_at_the_real_projection_size()
    {
        // 1,024x2,048 is the 1.7B code-predictor projection; 40 rows spans two blocks.
        var random = new Random(7);
        float[,] table = RandomMatrix(random, 40, 2048);
        float[,] weight = RandomMatrix(random, 1024, 2048);
        float[] bias = RandomVector(random, 1024);

        float[,] result = ProjectionMath.ProjectRows(table, weight, bias);

        var input = new float[2048];
        var expected = new float[1024];
        for (int t = 0; t < 40; t++)
        {
            for (int j = 0; j < 2048; j++)
            {
                input[j] = table[t, j];
            }

            ProjectionMath.MatVec(weight, input, expected);
            for (int i = 0; i < 1024; i++)
            {
                Assert.Equal(expected[i] + bias[i], result[t, i], 1e-4);
            }
        }
    }

    [Fact]
    public void ProjectRows_returns_an_empty_table_for_an_empty_vocabulary()
    {
        float[,] result = ProjectionMath.ProjectRows(new float[0, 4], new float[3, 4], new float[3]);

        Assert.Equal(0, result.GetLength(0));
        Assert.Equal(3, result.GetLength(1));
    }

    [Fact]
    public void ProjectRows_rejects_a_table_wider_than_the_weight()
    {
        Assert.Throws<ArgumentException>(() =>
            ProjectionMath.ProjectRows(new float[2, 9], new float[3, 8], new float[3]));
    }

    [Fact]
    public void ProjectRows_rejects_a_bias_that_does_not_match_the_weight_rows()
    {
        Assert.Throws<ArgumentException>(() =>
            ProjectionMath.ProjectRows(new float[2, 4], new float[3, 4], new float[5]));
    }
}
