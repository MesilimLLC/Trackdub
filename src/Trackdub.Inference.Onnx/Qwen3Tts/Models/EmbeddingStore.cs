using System.Text.Json;
using Trackdub.Contracts.Benchmarking;

namespace Trackdub.Inference.Onnx.Qwen3Tts.Models;

/// <summary>
/// Loads bundled Qwen3-TTS embedding tables and runs CPU-side projection math used by <see cref="LanguageModel"/>.
/// </summary>
/// <remarks>
/// <para>
/// This type is the in-repo implementation behind external review summaries that refer to a
/// "codec embedding manager": it centralizes lookup tables and small MLPs that are not part of
/// the exported ONNX talker or code-predictor graphs.
/// </para>
/// <para>
/// <b>Tables (.npy):</b> text token embeddings, two-layer text→talker projection weights,
/// talker codec embeddings (RVQ group 0), and 15 code-predictor codec embedding tables (RVQ groups 1–15).
/// Speaker preset names map to codec token IDs via <c>speaker_ids.json</c>.
/// </para>
/// <para>
/// <b>1.7B CP projection:</b> when <c>cp_projection_weight.npy</c> is present, talker hidden states
/// are linearly mapped into the code-predictor input space. Projected codec rows are precomputed at
/// construction time, or loaded from <see cref="ProjectedCodecTableCache"/>, so autoregressive steps
/// use table lookups instead of repeated matmuls.
/// </para>
/// <para>
/// Dimensions are derived from loaded arrays and <see cref="ModelConfig"/>; see also
/// <see cref="Pipeline.QwenModelVariant"/> for variant-level expectations.
/// </para>
/// </remarks>
internal sealed class EmbeddingStore : IDisposable
{
    // The lookup tables are read from their files one row at a time: a job touches a few hundred
    // rows, and reading the 1.7B text embedding whole took most of the load time.
    private readonly NpyMatrix _textEmbedding;          // (vocab_size, text_hidden_size)
    private readonly float[,] _fc1Weight;               // (fc1_out, text_hidden_size)
    private readonly float[] _fc1Bias;                  // (fc1_out,)
    private readonly float[,] _fc2Weight;               // (hidden_size, fc1_out)
    private readonly float[] _fc2Bias;                  // (hidden_size,)
    private readonly NpyMatrix _talkerCodecEmbedding;   // (vocab, hidden_size)
    private readonly NpyMatrix[] _cpCodecEmbeddings;    // 15 × (cp_vocab, cp_hidden)
    private readonly Dictionary<string, int> _speakerIds;

    // Optional CP projection weights (only present for 1.7B with re-exported code_predictor)
    private readonly float[,]? _cpProjectionWeight;  // (cp_hidden, talker_hidden) = (1024, 2048) for 1.7B
    private readonly float[]? _cpProjectionBias;      // (cp_hidden,) = (1024,) for 1.7B

    // Pre-computed projected embedding tables (avoids per-step matrix-vector multiplies during inference),
    // loaded from ProjectedCodecTableCache when present.
    private readonly NpyMatrix[]? _projectedCpCodecEmbeddings;     // 15 × (cp_vocab, cpModelHiddenSize)
    private readonly NpyMatrix? _projectedTalkerCodecEmbedding;    // (talker_vocab, cpModelHiddenSize)

    // Dimensions derived from loaded arrays — no hardcoding
    private readonly int _textHiddenSize;   // text embedding dim (2048 for both 0.6B and 1.7B)
    private readonly int _fc1OutSize;       // intermediate MLP size
    private readonly int _hiddenSize;       // talker hidden_size (1024 for 0.6B, 2048 for 1.7B)
    private readonly int _cpHiddenSize;     // CP embedding dim (1024 for both variants)
    private readonly int _cpModelHiddenSize; // authoritative CP hidden_size from config.json (for ONNX input dim)

    public ModelConfig Config { get; }

    /// <summary>Talker hidden_size derived from loaded embedding dimensions.</summary>
    public int HiddenSize => _hiddenSize;

    /// <summary>Text embedding dimension derived from loaded data.</summary>
    public int TextHiddenSize => _textHiddenSize;

    /// <summary>Code Predictor embedding dimension derived from loaded data.</summary>
    public int CpHiddenSize => _cpHiddenSize;

    /// <summary>Whether CP projection weights are loaded (true for 1.7B with re-exported code_predictor).</summary>
    public bool HasCpProjection => _cpProjectionWeight != null;

    /// <summary>Authoritative Code Predictor model hidden_size from config.json (for ONNX input dim).</summary>
    public int CpModelHiddenSize => _cpModelHiddenSize;

    /// <summary>
    /// Loads embedding matrices from <paramref name="embeddingsDir"/> and hyperparameters from <paramref name="configPath"/>.
    /// </summary>
    /// <param name="embeddingsDir">Directory containing <c>*.npy</c> tables and <c>speaker_ids.json</c>.</param>
    /// <param name="configPath">Path to bundle <c>config.json</c> (talker / code_predictor / tts sections).</param>
    /// <exception cref="InvalidDataException">Config or projection weight shapes fail validation.</exception>
    public EmbeddingStore(string embeddingsDir, string configPath, string? projectionCacheDirectory = null)
    {
        // Load config
        var configJson = File.ReadAllText(configPath);
        Config = JsonSerializer.Deserialize<ModelConfig>(configJson)
            ?? throw new InvalidDataException("Failed to parse config.json");

        var opened = new List<IDisposable>();
        try
        {
            using (BenchmarkPhaseCapture.Start("qwen-embedding-load"))
            {
                // Large lookup tables stay in their files; the MLP weights are read whole.
                _textEmbedding = Track(opened, NpyMatrix.OpenFile(Path.Join(embeddingsDir, "text_embedding.npy")));
                _fc1Weight = NpyReader.ReadFloat2D(Path.Join(embeddingsDir, "text_projection_fc1_weight.npy"));
                _fc1Bias = NpyReader.ReadFloat1D(Path.Join(embeddingsDir, "text_projection_fc1_bias.npy"));
                _fc2Weight = NpyReader.ReadFloat2D(Path.Join(embeddingsDir, "text_projection_fc2_weight.npy"));
                _fc2Bias = NpyReader.ReadFloat1D(Path.Join(embeddingsDir, "text_projection_fc2_bias.npy"));

                _talkerCodecEmbedding = Track(opened, NpyMatrix.OpenFile(Path.Join(embeddingsDir, "talker_codec_embedding.npy")));

                // CP codec embeddings (15 groups)
                _cpCodecEmbeddings = new NpyMatrix[15];
                for (int i = 0; i < 15; i++)
                {
                    _cpCodecEmbeddings[i] = Track(opened, NpyMatrix.OpenFile(CpCodecEmbeddingPath(embeddingsDir, i)));
                }
            }

            // Load speaker IDs
            var speakerIdsPath = Path.Join(embeddingsDir, "speaker_ids.json");
            var speakerJson = File.ReadAllText(speakerIdsPath);
            _speakerIds = JsonSerializer.Deserialize<Dictionary<string, int>>(speakerJson)
                ?? throw new InvalidDataException("Failed to parse speaker_ids.json");

            // Derive dimensions from loaded arrays
            _textHiddenSize = _textEmbedding.Columns;
            _fc1OutSize = _fc1Weight.GetLength(0);
            _hiddenSize = _fc2Weight.GetLength(0);
            _cpHiddenSize = _cpCodecEmbeddings[0].Columns;
            ValidateCodecTableWidths();

            // Authoritative CP hidden_size: prefer config.json, fall back to array-derived value
            _cpModelHiddenSize = Config.code_predictor.hidden_size > 0
                ? Config.code_predictor.hidden_size
                : _cpHiddenSize;

            // Optional: load CP projection weights (only present for 1.7B with re-exported code_predictor)
            var projWeightPath = Path.Join(embeddingsDir, "cp_projection_weight.npy");
            var projBiasPath = Path.Join(embeddingsDir, "cp_projection_bias.npy");
            if (File.Exists(projWeightPath) && File.Exists(projBiasPath))
            {
                _cpProjectionWeight = NpyReader.ReadFloat2D(projWeightPath);
                _cpProjectionBias = NpyReader.ReadFloat1D(projBiasPath);

                // Validate projection weight output dim matches bias length
                if (_cpProjectionWeight.GetLength(0) != _cpProjectionBias.Length)
                    throw new InvalidDataException(
                        $"CP projection dimension mismatch: weight rows ({_cpProjectionWeight.GetLength(0)}) != bias length ({_cpProjectionBias.Length})");

                // Validate projection input dim matches talker hidden_size
                if (_cpProjectionWeight.GetLength(1) != _hiddenSize)
                    throw new InvalidDataException(
                        $"CP projection input mismatch: weight columns ({_cpProjectionWeight.GetLength(1)}) != hidden_size ({_hiddenSize})");

                // Section 0 is the talker table, sections 1-15 the code-predictor groups.
                NpyMatrix[] projected = LoadOrBuildProjectedTables(
                    embeddingsDir, projWeightPath, projBiasPath, projectionCacheDirectory);
                foreach (NpyMatrix table in projected)
                    Track(opened, table);
                _projectedTalkerCodecEmbedding = projected[0];
                _projectedCpCodecEmbeddings = projected[1..];
            }
        }
        catch
        {
            foreach (IDisposable resource in opened)
                resource.Dispose();
            throw;
        }
    }

    private void ValidateCodecTableWidths()
    {
        if (_talkerCodecEmbedding.Columns != _hiddenSize)
            throw new InvalidDataException(
                $"talker_codec_embedding.npy has {_talkerCodecEmbedding.Columns} columns; expected {_hiddenSize}.");

        for (int group = 1; group < _cpCodecEmbeddings.Length; group++)
        {
            int columns = _cpCodecEmbeddings[group].Columns;
            if (columns != _cpHiddenSize)
                throw new InvalidDataException(
                    $"cp_codec_embedding_{group}.npy has {columns} columns; expected {_cpHiddenSize}.");
        }
    }

    private NpyMatrix[] LoadOrBuildProjectedTables(
        string embeddingsDir, string projWeightPath, string projBiasPath, string? cacheDirectory)
    {
        float[,] weight = _cpProjectionWeight!;
        float[] bias = _cpProjectionBias!;
        int columns = weight.GetLength(0);
        int[] sectionRows = [_talkerCodecEmbedding.Rows, .. _cpCodecEmbeddings.Select(static table => table.Rows)];

        cacheDirectory ??= ProjectedCodecTableCache.DefaultDirectory();
        string? cachePath = cacheDirectory is null
            ? null
            : ProjectedCodecTableCache.CacheFilePath(
                cacheDirectory,
                embeddingsDir,
                [
                    projWeightPath,
                    projBiasPath,
                    Path.Join(embeddingsDir, "talker_codec_embedding.npy"),
                    .. Enumerable.Range(0, 15).Select(group => CpCodecEmbeddingPath(embeddingsDir, group)),
                ]);

        if (cachePath is not null && File.Exists(cachePath))
        {
            using (BenchmarkPhaseCapture.Start("qwen-embedding-projection-cache-load"))
            {
                if (ProjectedCodecTableCache.TryOpen(cachePath, sectionRows, columns) is { } cached)
                    return cached;
            }
        }

        var built = new float[sectionRows.Length][,];
        using (BenchmarkPhaseCapture.Start("qwen-embedding-preproject"))
        {
            // About 34,000 rows through a 1024x2048 matrix. Done blockwise with SIMD across
            // all cores; the former per-row scalar loop took over two minutes.
            built[0] = ProjectionMath.ProjectRows(_talkerCodecEmbedding.ToArray(), weight, bias);
            for (int g = 0; g < _cpCodecEmbeddings.Length; g++)
            {
                built[g + 1] = ProjectionMath.ProjectRows(_cpCodecEmbeddings[g].ToArray(), weight, bias);
            }
        }

        if (cachePath is not null)
        {
            using (BenchmarkPhaseCapture.Start("qwen-embedding-projection-cache-write"))
            {
                ProjectedCodecTableCache.TryWrite(cachePath, built);
            }
        }

        return [.. built.Select(NpyMatrix.FromArray)];
    }

    private static string CpCodecEmbeddingPath(string embeddingsDir, int group) =>
        Path.Join(embeddingsDir, $"cp_codec_embedding_{group}.npy");

    private static T Track<T>(List<IDisposable> opened, T resource)
        where T : IDisposable
    {
        opened.Add(resource);
        return resource;
    }

    /// <summary>
    /// Looks up text embedding for a token ID and writes to output.
    /// </summary>
    public void TextEmbedding(int tokenId, Span<float> output)
    {
        if (output.Length != _textHiddenSize)
            throw new ArgumentException($"Output must be length {_textHiddenSize}");

        _textEmbedding.CopyRow(tokenId, output);
    }

    /// <summary>
    /// Applies text projection MLP: output = fc2(silu(fc1(input)))
    /// Maps from text_hidden_size → talker hidden_size.
    /// </summary>
    public void TextProjection(ReadOnlySpan<float> input, Span<float> output)
    {
        if (input.Length != _textHiddenSize)
            throw new ArgumentException($"Input must be length {_textHiddenSize}");
        if (output.Length != _hiddenSize)
            throw new ArgumentException($"Output must be length {_hiddenSize}");

        // fc1: (fc1_out, text_hidden_size) @ input + bias → hidden
        var hidden = new float[_fc1OutSize];
        MatMul(_fc1Weight, input, hidden);
        for (int i = 0; i < _fc1OutSize; i++)
            hidden[i] = SiLU(hidden[i] + _fc1Bias[i]);

        // fc2: (hidden_size, fc1_out) @ hidden + bias → output
        MatMul(_fc2Weight, hidden, output);
        for (int i = 0; i < _hiddenSize; i++)
            output[i] += _fc2Bias[i];
    }

    /// <summary>
    /// Looks up talker codec embedding for a token ID.
    /// </summary>
    public void TalkerCodecEmbedding(int tokenId, Span<float> output)
    {
        if (output.Length != _hiddenSize)
            throw new ArgumentException($"Output must be length {_hiddenSize}");

        _talkerCodecEmbedding.CopyRow(tokenId, output);
    }

    /// <summary>
    /// Looks up CP codec embedding for a residual-quantization group and token ID.
    /// </summary>
    /// <param name="groupIndex">RVQ group 1–15 (maps to <c>cp_codec_embedding_0..14.npy</c>).</param>
    /// <param name="tokenId">Codebook index for that group.</param>
    /// <param name="output">Buffer of length <see cref="CpHiddenSize"/>.</param>
    public void CpCodecEmbedding(int groupIndex, int tokenId, Span<float> output)
    {
        if (groupIndex < 0 || groupIndex >= 15)
            throw new ArgumentException($"groupIndex must be 0-14, got {groupIndex}");
        if (output.Length != _cpHiddenSize)
            throw new ArgumentException($"Output must be length {_cpHiddenSize}");

        _cpCodecEmbeddings[groupIndex].CopyRow(tokenId, output);
    }

    /// <summary>
    /// Applies the CP projection: output = weight @ input + bias.
    /// Maps from talker hidden_size (2048 for 1.7B) → cp_hidden_size (1024).
    /// Only available when <see cref="HasCpProjection"/> is true.
    /// </summary>
    public void CpProjection(ReadOnlySpan<float> input, Span<float> output)
    {
        if (_cpProjectionWeight == null || _cpProjectionBias == null)
            throw new InvalidOperationException("CP projection weights not loaded");

        if (input.Length < _cpProjectionWeight.GetLength(1))
            throw new ArgumentException(
                $"CP projection input too short: got {input.Length}, need {_cpProjectionWeight.GetLength(1)}");
        if (output.Length < _cpProjectionWeight.GetLength(0))
            throw new ArgumentException(
                $"CP projection output too short: got {output.Length}, need {_cpProjectionWeight.GetLength(0)}");

        MatMul(_cpProjectionWeight, input, output);
        int outDim = _cpProjectionWeight.GetLength(0);
        for (int i = 0; i < outDim; i++)
            output[i] += _cpProjectionBias[i];
    }

    /// <summary>
    /// Looks up pre-projected CP codec embedding (projected from talker space to CP input space at init).
    /// Avoids per-step matrix-vector multiplies during inference.
    /// Only available when <see cref="HasCpProjection"/> is true.
    /// </summary>
    public void ProjectedCpCodecEmbedding(int groupIndex, int tokenId, Span<float> output)
    {
        if (_projectedCpCodecEmbeddings == null)
            throw new InvalidOperationException("Projected CP codec embeddings not available");
        if (groupIndex < 0 || groupIndex >= 15)
            throw new ArgumentException($"groupIndex must be 0-14, got {groupIndex}");

        _projectedCpCodecEmbeddings[groupIndex].CopyRow(tokenId, output);
    }

    /// <summary>
    /// Looks up pre-projected talker codec embedding (projected from talker space to CP input space at init).
    /// Avoids per-step matrix-vector multiplies during inference.
    /// Only available when <see cref="HasCpProjection"/> is true.
    /// </summary>
    public void ProjectedTalkerCodecEmbedding(int tokenId, Span<float> output)
    {
        if (_projectedTalkerCodecEmbedding == null)
            throw new InvalidOperationException("Projected talker codec embedding not available");

        _projectedTalkerCodecEmbedding.CopyRow(tokenId, output);
    }

    /// <summary>
    /// Gets the speaker codec token ID for a preset name (CustomVoice bundles).
    /// </summary>
    /// <exception cref="ArgumentException">Unknown speaker name.</exception>
    public int GetSpeakerId(string speaker)
    {
        if (!_speakerIds.TryGetValue(speaker, out var id))
            throw new ArgumentException($"Unknown speaker: {speaker}");
        return id;
    }

    /// <summary>
    /// Gets the list of available speaker names.
    /// </summary>
    public IReadOnlyCollection<string> GetAvailableSpeakers() => _speakerIds.Keys;

    /// <summary>
    /// Gets the talker codec embedding for a speaker as a float array.
    /// Used for similarity search and speaker matching.
    /// </summary>
    /// <param name="speakerId">Speaker token ID (codec embedding token).</param>
    /// <returns>Embedding vector (<see cref="HiddenSize"/> dimensions).</returns>
    public float[] GetSpeakerEmbedding(int speakerId)
    {
        var embedding = new float[_hiddenSize];
        _talkerCodecEmbedding.CopyRow(speakerId, embedding);
        return embedding;
    }

    /// <summary>
    /// Gets all speaker embeddings as a collection for similarity search.
    /// </summary>
    /// <returns>Tuples of (speakerName, embedding) for all available speakers.</returns>
    public IEnumerable<(string name, float[] embedding)> GetAllSpeakerEmbeddings()
    {
        foreach (var (name, id) in _speakerIds)
        {
            yield return (name, GetSpeakerEmbedding(id));
        }
    }

    /// <summary>Closes the table files.</summary>
    public void Dispose()
    {
        _textEmbedding.Dispose();
        _talkerCodecEmbedding.Dispose();
        foreach (NpyMatrix table in _cpCodecEmbeddings)
            table.Dispose();

        _projectedTalkerCodecEmbedding?.Dispose();
        if (_projectedCpCodecEmbeddings is not null)
        {
            foreach (NpyMatrix table in _projectedCpCodecEmbeddings)
                table.Dispose();
        }
    }

    private static float SiLU(float x) => x / (1.0f + MathF.Exp(-x));

    /// <summary>
    /// Matrix-vector multiply: output = weight @ input
    /// weight is (M, N), input is (N,), output is (M,)
    /// </summary>
    private static void MatMul(float[,] weight, ReadOnlySpan<float> input, Span<float> output) =>
        ProjectionMath.MatVec(weight, input, output);
}

/// <summary>
/// Root configuration deserialized from the bundle <c>embeddings/config.json</c>.
/// </summary>
internal sealed class ModelConfig
{
    /// <summary>Talker LM codec token IDs, hidden sizes, and RVQ group count.</summary>
    public TalkerConfig talker { get; set; } = new();

    /// <summary>Code-predictor ONNX input width and attention head layout.</summary>
    public CodePredictorConfig code_predictor { get; set; } = new();

    /// <summary>Text-side BOS/EOS/PAD token IDs for the TTS prompt template.</summary>
    public TtsConfig tts { get; set; } = new();

    /// <summary>Maps language labels to tokenizer IDs.</summary>
    public Dictionary<string, int> language_ids { get; set; } = new();

    /// <summary>Optional dialect metadata keyed by speaker (bundle-specific).</summary>
    public Dictionary<string, object> speaker_dialect { get; set; } = new();
}

/// <summary>Talker transformer and RVQ codec special-token configuration.</summary>
internal sealed class TalkerConfig
{
    public int codec_eos_token_id { get; set; }
    public int codec_pad_id { get; set; }
    public int codec_bos_id { get; set; }
    public int codec_think_id { get; set; }
    public int codec_nothink_id { get; set; }
    public int codec_think_bos_id { get; set; }
    public int codec_think_eos_id { get; set; }
    public int num_code_groups { get; set; }
    public int hidden_size { get; set; }
    public int text_hidden_size { get; set; }
    public int num_hidden_layers { get; set; }
    public int num_key_value_heads { get; set; }
    public int head_dim { get; set; }
    public int vocab_size { get; set; }
}

/// <summary>Code-predictor (groups 1–15) model dimensions from the bundle config.</summary>
internal sealed class CodePredictorConfig
{
    public int num_hidden_layers { get; set; }
    public int num_key_value_heads { get; set; }
    public int head_dim { get; set; }
    public int vocab_size { get; set; }
    public int hidden_size { get; set; }
}

/// <summary>Text prompt boundary tokens used when building the talker input sequence.</summary>
internal sealed class TtsConfig
{
    public int tts_bos_token_id { get; set; }
    public int tts_eos_token_id { get; set; }
    public int tts_pad_token_id { get; set; }
}
