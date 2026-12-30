using System.Diagnostics;
using System.Diagnostics.Metrics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Contracts.SemanticPrompts;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain;
using Trackdub.Domain.SemanticPrompts;
using Trackdub.Domain.VisualTracking;
using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Onnx.Florence;

/// <summary>Explicit pinned FP32 Florence-2 Base CPU inference. Optional semantic evidence only;
/// no stage auto-selection, installation, speaker identification, activity or project edit.</summary>
public sealed class FlorenceVisualAnalyzer : IVisualSemanticAnalyzer
{
    private readonly BenchmarkModelPathResolver resolver;
    private readonly BundledModelManifestRegistry registry;

    public FlorenceVisualAnalyzer(BenchmarkModelPathResolver resolver, BundledModelManifestRegistry registry)
    {
        ArgumentNullException.ThrowIfNull(resolver);
        ArgumentNullException.ThrowIfNull(registry);
        this.resolver = resolver;
        this.registry = registry;
    }

    public const string ModelId = "onnx-community/Florence-2-base";
    public const string EngineFamily = "florence-2";
    internal const string Revision = "d59e079711c57174f29265539fb4cc9f0f335916";
    private const string Vision = "onnx/vision_encoder.onnx";
    private const string Embedding = "onnx/embed_tokens.onnx";
    private const string Encoder = "onnx/encoder_model.onnx";
    private const string Decoder = "onnx/decoder_model_merged.onnx";
    private const int HiddenSize = 768;
    private const int ImageTokens = 577;
    private const int VocabularySize = 51289;
    private const int MaxSteps = 128;
    private static readonly SemaphoreSlim Admission = new(1, 1);
    private static readonly Meter TimingMeter = new("Trackdub.Florence");
    private static readonly Histogram<double> BundleVerification = TimingMeter.CreateHistogram<double>("florence.bundle_verification", "ms");
    private static readonly Histogram<double> SessionAcquire = TimingMeter.CreateHistogram<double>("florence.session_acquire", "ms");
    private static readonly Histogram<double> Inference = TimingMeter.CreateHistogram<double>("florence.inference", "ms");
    // Only fixed reference-verified task prompts (transformers processor expands task tokens to these).
    private static readonly long[] ObjectPrompt = [0, 574, 22486, 5, 8720, 19, 4120, 766, 11, 5, 2274, 4, 2];
    private static readonly long[] CaptionPrompt = [0, 47066, 21700, 19, 10, 17818, 99, 16, 2343, 11, 5, 2274, 4, 2];

    public async Task<VisualSemanticEvidence> DetectObjectsAsync(VisualSourceKey source, SourceRgbaFrame frame,
        string frameSha256, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        byte[] snapshot = FlorenceImageEvidence.Snapshot(source, frame, frameSha256);
        string raw = await AnalyzeAsync(snapshot, frame.Width, frame.Height, ObjectPrompt, cancellationToken).ConfigureAwait(false);
        return FlorenceImageEvidence.Objects(raw, source, frame, Convert.ToHexString(SHA256.HashData(snapshot)), ModelId, Revision);
    }

    public async Task<SemanticTargetCaption> CaptionTargetAsync(SemanticPersonSeed seed, SourceRgbaFrame frame,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ArgumentNullException.ThrowIfNull(seed);
        byte[] snapshot = FlorenceImageEvidence.Snapshot(seed.Source, frame, seed.FrameSha256);
        var (crop, width, height) = FlorenceImageEvidence.Crop(seed, frame, snapshot);
        string raw = await AnalyzeAsync(crop, width, height, CaptionPrompt, cancellationToken).ConfigureAwait(false);
        return FlorenceImageEvidence.Caption(raw, seed, Convert.ToHexString(SHA256.HashData(crop)), ModelId, Revision);
    }

    private async Task<string> AnalyzeAsync(byte[] rgba, int width, int height, long[] prompt, CancellationToken ct)
    {
        if (!registry.TryResolve(ModelId, out var resolution) || resolution is null)
            throw new InvalidOperationException("Florence is not registered in the model catalog.");
        var entry = resolution.Entry;
        ValidateEntry(entry);
        var discovery = resolver.Discover(ModelId);
        if (!string.IsNullOrWhiteSpace(discovery.Error) || discovery.Candidates.Count == 0)
            throw new InvalidOperationException("The pinned Florence model is not installed.");
        var candidate = discovery.Candidates.FirstOrDefault(c => c.VariantAlias == "fp32") ?? discovery.Candidates[0];
        string? root = candidate.RootDirectory;
        if (string.IsNullOrEmpty(root) || !string.Equals(Path.GetFullPath(candidate.ModelPath),
            Path.GetFullPath(Path.Join(root, Vision)), OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
            throw new InvalidOperationException("The pinned Florence FP32 graph directory is unavailable.");

        var handles = new List<FileStream>();
        await Admission.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            // Verify catalog pins and hold read handles while actual sessions consume these files.
            // CPU is the only manifest-qualified FP32 provider; this is an explicit opt-in semantic model
            // (no RuntimeStage exists for captioning). Use the normal session pool/admission mechanism.
            long verificationStarted = Stopwatch.GetTimestamp();
            foreach (string name in entry.DownloadFileHashes.Keys.Order(StringComparer.Ordinal))
            {
                ct.ThrowIfCancellationRequested();
                string path = Path.GetFullPath(Path.Join(root, name));
                if (!path.StartsWith(Path.GetFullPath(root).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar,
                    OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
                    throw new InvalidDataException("Florence catalog path escapes the model directory.");
                var handle = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 4096,
                    FileOptions.Asynchronous | FileOptions.SequentialScan);
                handles.Add(handle);
                if (!string.Equals(Convert.ToHexString(await SHA256.HashDataAsync(handle, ct).ConfigureAwait(false)),
                    entry.DownloadFileHashes[name], StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException($"Florence artifact differs from its approved hash: {name}.");
            }
            BundleVerification.Record(Stopwatch.GetElapsedTime(verificationStarted).TotalMilliseconds);
            var vocab = await ReadVocabularyAsync(root, ct).ConfigureAwait(false);
            float[] pixels = FlorenceImageEvidence.Preprocess(rgba, width, height, ct);
            var timing = new InferenceTiming();
            string result = await InferAsync(root, pixels, prompt, vocab, timing, ct).ConfigureAwait(false);
            Inference.Record(Stopwatch.GetElapsedTime(timing.Started).TotalMilliseconds - timing.SessionMilliseconds);
            return result;
        }
        finally
        {
            try
            {
                foreach (FileStream handle in handles) await handle.DisposeAsync().ConfigureAwait(false);
            }
            finally { Admission.Release(); }
        }
    }

    internal static void ValidateEntry(BundledModelManifestEntry entry)
    {
        if (entry.ModelId != ModelId || entry.Revision != Revision || entry.EngineFamily != EngineFamily ||
            entry.Task != "visual-captioning" || !entry.CommercialAllowed || !entry.CommercialSafeMode ||
            !entry.ExplicitSelectionOnly || !entry.Capabilities.Contains("object-detection") ||
            !entry.Capabilities.Contains("image-captioning") ||
            !entry.Variants.Any(v => v.Alias == "fp32" && string.Equals(v.EntryPath, Path.GetFullPath(Path.Join(entry.RootDirectory, Vision)),
                OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal) &&
                v.SupportedProviders?.SequenceEqual(["cpu"]) == true))
            throw new InvalidOperationException("Florence does not satisfy the explicit pinned FP32 catalog governance.");
        string[] required = [Vision, Embedding, Encoder, Decoder, "vocab.json", "added_tokens.json",
            "config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json", "LICENSE.microsoft"];
        if (required.Any(name => !entry.DownloadFileHashes.TryGetValue(name, out string? hash) ||
            hash.Length != 64 || !hash.All(char.IsAsciiHexDigit)))
            throw new InvalidDataException("Florence catalog is missing required SHA-256 pins.");
    }

    private static async Task<Dictionary<int, string>> ReadVocabularyAsync(string root, CancellationToken ct)
    {
        var tokens = new Dictionary<int, string>();
        foreach (string path in new[] { "vocab.json", "added_tokens.json" }.Select(name => Path.Join(root, name)))
        {
            if (new FileInfo(path).Length > 1024 * 1024) throw new InvalidDataException("Florence vocabulary exceeds byte budget.");
            var map = JsonSerializer.Deserialize<Dictionary<string, int>>(await File.ReadAllBytesAsync(path, ct).ConfigureAwait(false))
                ?? throw new InvalidDataException("Missing Florence vocabulary.");
            foreach (var (token, id) in map)
            {
                if (id is < 0 or >= VocabularySize || token.Length > 256 ||
                    (tokens.TryGetValue(id, out string? original) && original != token))
                    throw new InvalidDataException("Invalid Florence vocabulary mapping.");
                tokens[id] = token;
            }
        }
        if (tokens.Count != VocabularySize || tokens[0] != "<s>" || tokens[2] != "</s>")
            throw new InvalidDataException("Florence vocabulary does not match its pinned decoder.");
        return tokens;
    }

    private sealed class InferenceTiming
    {
        public long Started { get; } = Stopwatch.GetTimestamp();
        public double SessionMilliseconds { get; set; }
    }

    private static async Task<OnnxExecutionSessionFactory.SingleSessionLease> OpenAsync(
        string root, string path, InferenceTiming timing, CancellationToken ct)
    {
        long started = Stopwatch.GetTimestamp();
        var lease = await OnnxExecutionSessionFactory.CreatePooledSingleAsync(new OnnxExecutionSessionFactory.PooledSessionRequest
        {
            EngineFamily = EngineFamily,
            ModelId = ModelId,
            Provider = ExecutionProviderKind.Cpu,
            HasExplicitProviderPreference = true,
            RequirePreferredExecutionProvider = true,
            CancellationToken = ct
        }, Path.Join(root, path)).ConfigureAwait(false);
        double elapsed = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        timing.SessionMilliseconds += elapsed;
        SessionAcquire.Record(elapsed, new KeyValuePair<string, object?>("graph", path));
        if (!string.Equals(lease.SelectedProvider, "cpu", StringComparison.OrdinalIgnoreCase))
        {
            lease.Dispose();
            throw new InvalidOperationException("Florence requires the explicit CPU provider.");
        }
        return lease;
    }

    private static async Task<string> InferAsync(string root, float[] pixels, long[] prompt,
        Dictionary<int, string> vocabulary, InferenceTiming timing, CancellationToken ct)
    {
        float[] visual;
        using (var vision = await OpenAsync(root, Vision, timing, ct).ConfigureAwait(false))
        using (var result = await vision.Session.RunWithRetryAsync(
            [NamedOnnxValue.CreateFromTensor("pixel_values", new DenseTensor<float>(pixels, [1, 3, 768, 768]))],
            provider: ExecutionProviderKind.Cpu, cancellationToken: ct).ConfigureAwait(false))
            visual = Read(result, "image_features", [1, ImageTokens, HiddenSize]).ToArray();

        using var embedding = await OpenAsync(root, Embedding, timing, ct).ConfigureAwait(false);
        async Task<DenseTensor<float>> Embed(long[] ids)
        {
            using var result = await embedding.Session.RunWithRetryAsync(
                [NamedOnnxValue.CreateFromTensor("input_ids", new DenseTensor<long>(ids, [1, ids.Length]))],
                provider: ExecutionProviderKind.Cpu, cancellationToken: ct).ConfigureAwait(false);
            return Read(result, "inputs_embeds", [1, ids.Length, HiddenSize]);
        }

        float[] combined = visual.Concat((await Embed(prompt).ConfigureAwait(false)).ToArray()).ToArray();
        int length = ImageTokens + prompt.Length;
        var attention = new DenseTensor<long>(Enumerable.Repeat(1L, length).ToArray(), [1, length]);
        DenseTensor<float> hidden;
        using (var encoder = await OpenAsync(root, Encoder, timing, ct).ConfigureAwait(false))
        using (var result = await encoder.Session.RunWithRetryAsync(
            [NamedOnnxValue.CreateFromTensor("attention_mask", attention),
             NamedOnnxValue.CreateFromTensor("inputs_embeds", new DenseTensor<float>(combined, [1, length, HiddenSize]))],
            provider: ExecutionProviderKind.Cpu, cancellationToken: ct).ConfigureAwait(false))
            hidden = Read(result, "last_hidden_state", [1, length, HiddenSize]);

        using var decoder = await OpenAsync(root, Decoder, timing, ct).ConfigureAwait(false);
        var ids = new List<long> { 2 };
        var cache = new Dictionary<string, DenseTensor<float>>(StringComparer.Ordinal);
        for (int layer = 0; layer < 6; layer++)
            foreach (string side in new[] { "decoder", "encoder" })
                foreach (string kind in new[] { "key", "value" })
                    cache[$"past_key_values.{layer}.{side}.{kind}"] = new DenseTensor<float>([1, 12, 0, 64]);
        for (int step = 0; step < MaxSteps; step++)
        {
            ct.ThrowIfCancellationRequested();
            var embed = await Embed([ids[^1]]).ConfigureAwait(false);
            var feed = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("encoder_attention_mask", attention),
                NamedOnnxValue.CreateFromTensor("encoder_hidden_states", hidden),
                NamedOnnxValue.CreateFromTensor("inputs_embeds", embed),
                NamedOnnxValue.CreateFromTensor("use_cache_branch", new DenseTensor<bool>(new[] { step > 0 }, new[] { 1 }))
            };
            feed.AddRange(cache.Select(kv => NamedOnnxValue.CreateFromTensor(kv.Key, kv.Value)));
            using var result = await decoder.Session.RunWithRetryAsync(feed, provider: ExecutionProviderKind.Cpu,
                cancellationToken: ct).ConfigureAwait(false);
            foreach (string key in cache.Keys.ToArray())
            {
                string name = "present." + key["past_key_values.".Length..];
                var tensor = result.FirstOrDefault(r => r.Name == name)?.AsTensor<float>()
                    ?? throw new InvalidDataException("Florence omitted a cache output.");
                bool enc = key.Contains(".encoder.", StringComparison.Ordinal);
                if (enc && step > 0 && tensor.Length == 0) continue;
                int tokens = enc ? length : step + 1;
                cache[key] = Read(result, name, [1, 12, tokens, 64]);
            }
            var logits = Read(result, "logits", [1, 1, VocabularySize]);
            long next = SelectToken(logits.ToArray(), ids, step);
            ids.Add(next);
            if (next == 2) break;
        }
        ct.ThrowIfCancellationRequested();
        return Decode(ids, vocabulary);
    }

    private static DenseTensor<float> Read(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results,
        string name, int[] shape)
    {
        var tensor = results.FirstOrDefault(r => r.Name == name)?.AsTensor<float>()
            ?? throw new InvalidDataException($"Florence omitted output {name}.");
        if (!tensor.Dimensions.SequenceEqual(shape))
            throw new InvalidDataException($"Unexpected Florence tensor shape: {name}.");
        float[] values = tensor.ToArray();
        if (values.Any(x => !float.IsFinite(x))) throw new InvalidDataException("Florence returned nonfinite values.");
        return new DenseTensor<float>(values, shape);
    }

    internal static long SelectToken(float[] logits, IReadOnlyList<long> ids, int step)
    {
        if (logits.Length != VocabularySize || logits.Any(x => !float.IsFinite(x)))
            throw new InvalidDataException("Invalid Florence decoder logits.");
        // Reference Florence-2 decoding starts each task output with BOS (<s> = token 0) after the prompt's </s>.
        if (step == 0) return 0;
        if (step == MaxSteps - 1) return 2;
        var banned = new HashSet<long>();
        for (int i = 0; i + 2 < ids.Count; i++)
            if (ids[i] == ids[^2] && ids[i + 1] == ids[^1]) banned.Add(ids[i + 2]);
        int best = -1; float value = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
            if (!banned.Contains(i) && logits[i] > value) { value = logits[i]; best = i; }
        return best >= 0 ? best : throw new InvalidDataException("Florence decoder had no valid token.");
    }

    internal static string Decode(IEnumerable<long> ids, IReadOnlyDictionary<int, string> vocabulary)
    {
        var direct = Enumerable.Range(33, 94).Concat(Enumerable.Range(161, 12)).Concat(Enumerable.Range(174, 82)).ToHashSet();
        var bytes = new Dictionary<char, byte>(); int extra = 0;
        for (int i = 0; i < 256; i++) bytes[(char)(direct.Contains(i) ? i : 256 + extra++)] = (byte)i;
        var text = new StringBuilder();
        var pending = new List<byte>();
        void Flush()
        {
            if (pending.Count > 0) { text.Append(Encoding.UTF8.GetString(pending.ToArray())); pending.Clear(); }
        }
        foreach (long id in ids)
        {
            if (id is < 0 or >= VocabularySize || !vocabulary.TryGetValue((int)id, out string? token))
                throw new InvalidDataException("Unknown Florence decoder token.");
            if (token.StartsWith('<') && token.EndsWith('>')) { Flush(); text.Append(token); }
            else foreach (char ch in token)
            {
                if (bytes.TryGetValue(ch, out byte b)) pending.Add(b);
                else { Flush(); text.Append(ch); }
            }
        }
        Flush();
        return text.ToString();
    }
}
