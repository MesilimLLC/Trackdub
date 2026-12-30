using System.Buffers.Binary;
using System.Collections.Immutable;
using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Domain;
using Trackdub.Domain.SemanticPrompts;
using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Onnx.Ced;

/// <summary>CPU-only explicit audio event tagging with the manifest-pinned CED graph.
/// This neither downloads a model nor automatically routes a pipeline stage.</summary>
public sealed class CedAudioTagger(
    BenchmarkModelPathResolver resolver, BundledModelManifestRegistry registry) : Trackdub.Contracts.SemanticPrompts.IAudioEventTagger
{
    public const string ModelId = "mispeech/ced-small";
    public const string EngineFamily = "ced-audio-tagging";
    private const int LabelCount = 527;
    private const string Graph = "model.onnx";
    private const string Config = "config.json";

    /// <summary>Input is exactly 16 kHz mono normalized PCM, with caller-supplied original source fingerprint.
    /// The returned clock is derivative-relative, not a claimed media PTS mapping.</summary>
    public async Task<AudioEventTaggingEvidence> TagAsync(string sourceSha256, ReadOnlyMemory<float> pcm,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (!registry.TryResolve(ModelId, out var resolved) || resolved is null)
            throw new InvalidOperationException("CED is not registered in the model catalog.");

        BenchmarkModelResolutionResult discovery = resolver.Discover(ModelId);
        if (!string.IsNullOrWhiteSpace(discovery.Error) || discovery.Candidates.Count == 0)
            throw new InvalidOperationException("The pinned CED model is not installed.");

        string? root = discovery.Candidates[0].RootDirectory
            ?? Path.GetDirectoryName(discovery.Candidates[0].ModelPath);
        if (string.IsNullOrEmpty(root))
            throw new InvalidOperationException("The CED model directory is unavailable.");
        return await TagResolvedAsync(root, resolved.Entry, sourceSha256, pcm, cancellationToken).ConfigureAwait(false);
    }

    internal async Task<AudioEventTaggingEvidence> TagResolvedAsync(string root, BundledModelManifestEntry entry,
        string sourceSha256, ReadOnlyMemory<float> pcm, CancellationToken cancellationToken)
    {
        if (entry.ModelId != ModelId || entry.EngineFamily != EngineFamily || entry.Task != "audio-tagging" ||
            !entry.CommercialAllowed || !entry.CommercialSafeMode || !entry.ExplicitSelectionOnly)
            throw new InvalidOperationException("CED does not satisfy catalog governance.");
        cancellationToken.ThrowIfCancellationRequested();

        string modelPath = Path.Join(root, Graph);
        using var graphStream = new FileStream(modelPath, FileMode.Open, FileAccess.Read, FileShare.Read);
        await VerifyAsync(graphStream, entry, Graph, cancellationToken).ConfigureAwait(false);

        string configPath = Path.Join(root, Config);
        using var configStream = new FileStream(configPath, FileMode.Open, FileAccess.Read, FileShare.Read);
        if (configStream.Length > 256 * 1024)
            throw new InvalidDataException("CED configuration exceeds its byte limit.");
        byte[] config = new byte[checked((int)configStream.Length)];
        await configStream.ReadExactlyAsync(config, cancellationToken).ConfigureAwait(false);
        VerifyDigest(Convert.ToHexString(SHA256.HashData(config)), entry, Config);
        string[] labels = ReadLabels(config);

        using OnnxExecutionSessionFactory.SingleSessionLease lease =
            await OnnxExecutionSessionFactory.CreatePooledSingleAsync(
                new OnnxExecutionSessionFactory.PooledSessionRequest
                {
                    EngineFamily = EngineFamily,
                    ModelId = entry.ModelId,
                    Provider = ExecutionProviderKind.Cpu,
                    HasExplicitProviderPreference = true,
                    RequirePreferredExecutionProvider = true,
                    CancellationToken = cancellationToken
                }, modelPath).ConfigureAwait(false);
        if (!string.Equals(lease.SelectedProvider, "cpu", StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException("CED requires the explicit CPU provider.");

        if (!lease.Session.InputMetadata.TryGetValue("waveform", out var input) ||
            input.Dimensions.Length != 2 || input.ElementType != typeof(float) ||
            !lease.Session.OutputMetadata.TryGetValue("logits", out var output) ||
            output.Dimensions.Length != 2 || output.ElementType != typeof(float) ||
            output.Dimensions[1] != LabelCount)
            throw new InvalidDataException("CED graph input/output contract does not match the pinned recipe.");

        return await BuildEvidenceAsync(pcm, sourceSha256, entry.ModelId, entry.Revision, labels,
            async (window, ct) =>
            {
                var tensor = new DenseTensor<float>(window, [1, window.Length]);
                using var results = await lease.Session.RunWithRetryAsync(
                    [NamedOnnxValue.CreateFromTensor("waveform", tensor)],
                    provider: ExecutionProviderKind.Cpu, cancellationToken: ct).ConfigureAwait(false);
                var scores = results[0].AsTensor<float>();
                if (scores.Dimensions.Length != 2 || scores.Dimensions[0] != 1 ||
                    scores.Dimensions[1] != LabelCount)
                    throw new InvalidDataException("Invalid CED batch or class dimensions.");
                return scores.ToArray();
            }, cancellationToken).ConfigureAwait(false);
    }

    internal static async Task<AudioEventTaggingEvidence> BuildEvidenceAsync(ReadOnlyMemory<float> pcm,
        string sourceSha256, string modelId, string revision, IReadOnlyList<string> labels,
        Func<float[], CancellationToken, Task<float[]>> run, CancellationToken cancellationToken)
    {
        if (sourceSha256 is not { Length: 64 } || !sourceSha256.All(char.IsAsciiHexDigit) ||
            string.IsNullOrWhiteSpace(modelId) || modelId.Length > 256 ||
            string.IsNullOrWhiteSpace(revision) || revision.Length > 256 ||
            pcm.Length > AudioEventCandidatePlanner.MaximumSamples)
            throw new ArgumentException("Invalid CED source provenance or input size.");
        ArgumentNullException.ThrowIfNull(run);
        string[] frozenLabels = labels.ToArray();
        if (frozenLabels.Length != LabelCount ||
            frozenLabels.Any(l => string.IsNullOrWhiteSpace(l) || l.Length > 128) ||
            frozenLabels[0] != "Speech" || frozenLabels[137] != "Music")
            throw new ArgumentException("Invalid CED class taxonomy.", nameof(labels));

        // The exact upstream config contains duplicate display names (Inside/Outside).
        // Preserve every class score; never collapse distinct IDs to an arbitrary maximum.
        var repeated = frozenLabels.GroupBy(x => x, StringComparer.Ordinal)
            .Where(group => group.Count() > 1).Select(group => group.Key).ToHashSet(StringComparer.Ordinal);
        if (repeated.Contains("Speech") || repeated.Contains("Music"))
            throw new ArgumentException("CED core label names must be unambiguous.", nameof(labels));
        string[] scoreKeys = [.. frozenLabels.Select((label, index) => repeated.Contains(label)
            ? FormattableString.Invariant($"{label}#{index}") : label)];
        if (scoreKeys.Distinct(StringComparer.Ordinal).Count() != LabelCount)
            throw new ArgumentException("CED class identifiers collide.", nameof(labels));

        // Snapshot before hashing or inference so caller buffer updates cannot alter the evidence.
        float[] samples = pcm.ToArray();
        using var inputHash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = new byte[4096];
        for (int start = 0; start < samples.Length; start += buffer.Length / sizeof(float))
        {
            cancellationToken.ThrowIfCancellationRequested();
            int count = Math.Min(buffer.Length / sizeof(float), samples.Length - start);
            for (int i = 0; i < count; i++)
            {
                float f = samples[start + i];
                // Bandlimited resampling of full-scale PCM can overshoot slightly; preserve exact samples.
                if (!float.IsFinite(f) || f is < -1.1f or > 1.1f)
                    throw new ArgumentException("CED input must be finite normalized PCM with bounded resampling overshoot.", nameof(pcm));
                BinaryPrimitives.WriteSingleLittleEndian(buffer.AsSpan(i * sizeof(float)), f);
            }
            inputHash.AppendData(buffer, 0, count * sizeof(float));
        }

        var windows = ImmutableArray.CreateBuilder<AudioEventScoreWindow>();
        for (int start = 0; start + AudioEventCandidatePlanner.WindowSamples <= samples.Length;
            start += AudioEventCandidatePlanner.HopSamples)
        {
            cancellationToken.ThrowIfCancellationRequested();
            float[] chunk = samples.AsSpan(start, AudioEventCandidatePlanner.WindowSamples).ToArray();
            float[] values = await run(chunk, cancellationToken).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            if (values.Length != LabelCount || values.Any(x => !float.IsFinite(x) || x is < 0f or > 1f))
                throw new InvalidDataException("CED must return 527 finite multilabel scores in [0,1].");

            // The exported graph already returns bounded scores. Do not apply sigmoid or softmax again.
            var scores = scoreKeys.Select((label, i) => KeyValuePair.Create(label, values[i]))
                .ToImmutableDictionary(StringComparer.Ordinal);
            windows.Add(new(start, start + AudioEventCandidatePlanner.WindowSamples, scores));
        }

        return new(sourceSha256, Convert.ToHexString(inputHash.GetHashAndReset()), modelId, revision,
            samples.Length, windows.ToImmutable());
    }

    private static string[] ReadLabels(byte[] config)
    {
        using var document = JsonDocument.Parse(config, new JsonDocumentOptions { MaxDepth = 16 });
        JsonElement mapping = document.RootElement.GetProperty("id2label");
        if (mapping.ValueKind != JsonValueKind.Object || mapping.EnumerateObject().Count() != LabelCount)
            throw new InvalidDataException("Unexpected CED class taxonomy.");
        return [.. Enumerable.Range(0, LabelCount).Select(i =>
            mapping.GetProperty(i.ToString(System.Globalization.CultureInfo.InvariantCulture)).GetString()
                ?? throw new InvalidDataException("Missing CED label."))];
    }

    private static async Task VerifyAsync(Stream stream, BundledModelManifestEntry entry,
        string name, CancellationToken cancellationToken) =>
        VerifyDigest(Convert.ToHexString(await SHA256.HashDataAsync(stream, cancellationToken).ConfigureAwait(false)), entry, name);

    private static void VerifyDigest(string digest, BundledModelManifestEntry entry, string name)
    {
        if (!entry.DownloadFileHashes.TryGetValue(name, out string? expected) ||
            !string.Equals(digest, expected, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"CED file SHA-256 differs from its approved manifest: {name}.");
    }
}
