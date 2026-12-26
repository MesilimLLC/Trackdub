using System.Text.Json;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Runtime.ModelManifest;

/// <summary>Measured speed, accuracy and provider results for the bundled Whisper models.</summary>
public static class BundledModelEvidence
{
    private const string ResourceName = "Trackdub.Inference.Runtime.ModelManifest.asr-model-evidence.json";

    private static readonly Lazy<IReadOnlyDictionary<string, ModelEvidence>> Measured = new(Load);

    /// <returns>Null for a model that is not a Whisper model; empty lists where nothing has been measured.</returns>
    public static ModelEvidence? Find(string modelId, string engineFamily) =>
        Find(modelId, engineFamily, RuntimePolicyRegistry.Default);

    /// <returns>Null for a model that is not a Whisper model; empty lists where nothing has been measured.</returns>
    public static ModelEvidence? Find(
        string modelId,
        string engineFamily,
        RuntimePolicyRegistry policyRegistry)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelId);
        ArgumentNullException.ThrowIfNull(policyRegistry);
        if (engineFamily is not ("whisper-genai" or "whisper-onnx"))
        {
            return null;
        }

        ModelEvidence measured = Measured.Value.TryGetValue(modelId, out ModelEvidence? found)
            ? found
            : new ModelEvidence([], []);

        IReadOnlyList<ExecutionProviderKind> listed =
            policyRegistry.StageRequirements[RuntimeStage.Asr].AllowedProvidersByEngineFamily![engineFamily];
        ExecutionProviderKind[] allowed =
        [
            .. listed.Where(provider =>
                !policyRegistry.IsHostFatalPairing(engineFamily, provider, OperatingSystem.IsWindows()))
        ];
        ModelProviderEvidence[] blocked =
        [
            .. policyRegistry.SupportedProviders
                .Where(provider => !allowed.Contains(provider))
                .Select(provider => Block(provider, listed.Contains(provider), measured.Providers))
        ];

        return measured with
        {
            Providers = [.. measured.Providers.Where(provider => allowed.Contains(provider.Provider)), .. blocked]
        };
    }

    private static ModelProviderEvidence Block(
        ExecutionProviderKind provider, bool isListed, IReadOnlyList<ModelProviderEvidence> recorded)
    {
        if (!isListed)
        {
            return new ModelProviderEvidence(
                provider, ModelProviderStatus.Blocked, "Not offered for this export.", Source: null, Hardware: null);
        }

        const string refusal = "Refused on Windows: loading it crashes the app.";
        ModelProviderEvidence? observed = recorded.FirstOrDefault(result => result.Provider == provider);
        return observed is null
            ? new ModelProviderEvidence(provider, ModelProviderStatus.Blocked, refusal, Source: null, Hardware: null)
            : observed with { Status = ModelProviderStatus.Blocked, Detail = $"{refusal} {observed.Detail}" };
    }

    private static IReadOnlyDictionary<string, ModelEvidence> Load()
    {
        using Stream stream = typeof(BundledModelEvidence).Assembly.GetManifestResourceStream(ResourceName)
            ?? throw new InvalidOperationException($"Embedded resource '{ResourceName}' is missing.");
        using JsonDocument document = JsonDocument.Parse(stream);
        JsonElement root = document.RootElement;

        Dictionary<string, string> currentDecoding = root.GetProperty("currentDecoding")
            .EnumerateObject()
            .ToDictionary(static p => p.Name, static p => p.Value.GetString()!, StringComparer.Ordinal);
        ILookup<string, ModelBenchmarkRun> runs = root.GetProperty("runs")
            .EnumerateArray()
            .ToLookup(
                static element => element.GetProperty("modelId").GetString()!,
                element => ReadRun(element, currentDecoding),
                StringComparer.OrdinalIgnoreCase);
        ILookup<string, ModelProviderEvidence> providers = root.GetProperty("providers")
            .EnumerateArray()
            .ToLookup(
                static element => element.GetProperty("modelId").GetString()!,
                ReadProvider,
                StringComparer.OrdinalIgnoreCase);

        return runs.Select(static group => group.Key)
            .Union(providers.Select(static group => group.Key), StringComparer.OrdinalIgnoreCase)
            .ToDictionary(
                static modelId => modelId,
                modelId => new ModelEvidence([.. runs[modelId]], [.. providers[modelId]]),
                StringComparer.OrdinalIgnoreCase);
    }

    private static ModelBenchmarkRun ReadRun(JsonElement element, IReadOnlyDictionary<string, string> currentDecoding)
    {
        string? profile = element.GetProperty("decodingProfile").GetString();
        return new ModelBenchmarkRun(
            Clip: element.GetProperty("clip").GetString()!,
            Language: element.GetProperty("language").GetString()!,
            AudioSeconds: element.GetProperty("audioSeconds").GetDouble(),
            Provider: ReadProviderKind(element),
            Hardware: element.GetProperty("hardware").GetString()!,
            DecodingProfile: profile,
            IsCurrentDecoding: profile is null || profile == currentDecoding[element.GetProperty("modelId").GetString()!],
            WordErrorRate: ReadNullableDouble(element, "wordErrorRate"),
            CharacterErrorRate: ReadNullableDouble(element, "characterErrorRate"),
            ColdMilliseconds: element.GetProperty("coldMilliseconds").GetDouble(),
            WarmMedianMilliseconds: ReadNullableDouble(element, "warmMedianMilliseconds"),
            WarmRunCount: element.GetProperty("warmRunCount").GetInt32(),
            WarmMinMilliseconds: ReadNullableDouble(element, "warmMinMilliseconds"),
            WarmMaxMilliseconds: ReadNullableDouble(element, "warmMaxMilliseconds"),
            PeakWorkingSetBytes: element.GetProperty("peakWorkingSetBytes").GetInt64(),
            Source: element.GetProperty("source").GetString()!);
    }

    private static ModelProviderEvidence ReadProvider(JsonElement element) =>
        new(
            ReadProviderKind(element),
            Enum.Parse<ModelProviderStatus>(element.GetProperty("status").GetString()!),
            element.GetProperty("detail").GetString()!,
            element.GetProperty("source").GetString(),
            element.GetProperty("hardware").GetString());

    private static ExecutionProviderKind ReadProviderKind(JsonElement element) =>
        Enum.Parse<ExecutionProviderKind>(element.GetProperty("provider").GetString()!);

    private static double? ReadNullableDouble(JsonElement element, string name) =>
        element.GetProperty(name) is { ValueKind: JsonValueKind.Number } value ? value.GetDouble() : null;
}
