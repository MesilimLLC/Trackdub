using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.OpenVino;

public sealed class OpenVinoRuntimePlanContributor(
    IOpenVinoWorker worker,
    string modelCache,
    string? device,
    Func<long?>? availableMemoryBytes = null) : IRuntimeBackendPlanContributor
{
    public const string Id = "openvino-native";
    public const string WhisperFamily = "openvino-whisper";
    public const string WhisperAlias = "openvino-native/whisper-base-int8";
    internal const string RuntimeVersion = "2026.5.1-23908-ab249a03430-releases/2026/5.1";

    // Conservative initial admission floor. This is not a measured model footprint.
    private const long MinimumHostMemoryBytes = 2L * 1024 * 1024 * 1024;
    private readonly string modelDirectory = Path.GetFullPath(Path.Join(
        modelCache, Id, "v1", "whisper-base-int8", OpenVinoWhisperModel.Pinned.Revision));

    internal string ModelDirectory => modelDirectory;

    public string BackendId => Id;
    public int Priority => 300;

    public async Task<StageRuntimePlan?> TryPlanAsync(
        StageRuntimePlanningRequest request, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        string? alias = request.NormalizedPreferredModelAlias;
        if (alias?.StartsWith(Id + "/", StringComparison.OrdinalIgnoreCase) != true &&
            !string.Equals(request.PreferredEngineFamily, WhisperFamily, StringComparison.OrdinalIgnoreCase) &&
            !CandidateIds.Contains(alias ?? string.Empty))
        {
            return null;
        }

        var plan = new StageRuntimePlan
        {
            BackendId = Id,
            Stage = request.Stage,
            Status = StageRuntimePlanStatus.Blocked,
            ModelAlias = alias,
            EngineFamily = WhisperFamily,
        };
        var pin = OpenVinoWhisperModel.Pinned;
        if (request.Stage != RuntimeStage.Asr ||
            (!string.Equals(alias, WhisperAlias, StringComparison.OrdinalIgnoreCase) &&
             !string.Equals(alias, pin.ModelId, StringComparison.OrdinalIgnoreCase)) ||
            request.NormalizedPreferredModelVariantAlias is not null ||
            (request.PreferredEngineFamily is { } family && !family.Equals(WhisperFamily, StringComparison.OrdinalIgnoreCase)))
        {
            return Block(plan, RuntimePlanFallbackCode.NoCompatibleVariant, "Select an explicitly supported native OpenVINO model and stage.");
        }

        plan = plan with { ModelId = pin.ModelId };
        if (pin.UpstreamLicense != "apache-2.0")
        {
            return Block(plan, RuntimePlanFallbackCode.CommercialSafeExcluded, "The native OpenVINO model license is not approved.");
        }

        if (request.PreferredExecutionProvider is not null || request.RequirePreferredExecutionProvider)
        {
            return Block(plan, RuntimePlanFallbackCode.ProviderUnavailable, "Select the native worker device independently of the ONNX provider.");
        }

        if (device != "CPU")
        {
            return Block(plan, RuntimePlanFallbackCode.NoDeviceAvailable,
                "Whisper Base INT8 currently requires the explicit native device CPU. GPU and NPU are unqualified.");
        }

        if (!IsSupportedLanguage(NormalizeLanguage(request.SourceLanguage)))
        {
            return Block(plan, RuntimePlanFallbackCode.UnsupportedLanguagePair, "Native Whisper requires auto or a two- or three-letter source language.");
        }

        try
        {
            OpenVinoProbe probe = await worker.ProbeAsync(cancellationToken).ConfigureAwait(false);
            OpenVinoDevice selected = ValidateProbe(probe, device);
            plan = plan with
            {
                BackendVersion = probe.RuntimeVersion,
                DeviceAdapterDescription = selected.Name,
                RequestedAcceleration = RuntimeAccelerationKind.Cpu,
                PlannedAcceleration = RuntimeAccelerationKind.Cpu,
                ExecutionVerificationLevel = RuntimeExecutionVerificationLevels.Unverified,
            };
            EnsureMemory();
            await pin.VerifyAsync(modelDirectory, cancellationToken).ConfigureAwait(false);
        }
        catch (IOException ex) when (ex is FileNotFoundException or DirectoryNotFoundException)
        {
            return Block(plan, RuntimePlanFallbackCode.ModelNotCached, ex.Message);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            return Block(plan, RuntimePlanFallbackCode.ModelIntegrityMismatch, ex.Message);
        }
        catch (Exception ex) when (ex is InvalidOperationException or TimeoutException)
        {
            return Block(plan, RuntimePlanFallbackCode.ProviderUnavailable, ex.Message);
        }

        return plan with
        {
            Status = StageRuntimePlanStatus.Ready,
            ModelRootPath = modelDirectory,
            ModelRevisionHash = pin.Revision,
            ModelIntegrityStatus = RuntimeModelIntegrityStatus.Verified,
        };
    }

    public void InvalidatePlanCache()
    {
        // Probes and integrity checks are performed on every plan.
    }

    internal void EnsureMemory()
    {
        var memory = GC.GetGCMemoryInfo();
        long available = availableMemoryBytes?.Invoke() ??
            Math.Min(memory.TotalAvailableMemoryBytes, memory.HighMemoryLoadThresholdBytes - memory.MemoryLoadBytes);
        if (available < MinimumHostMemoryBytes)
        {
            throw new InvalidOperationException("Native OpenVINO Whisper requires at least 2 GiB of host memory headroom.");
        }
    }

    internal static OpenVinoDevice ValidateProbe(OpenVinoProbe probe, string device)
    {
        if (probe.RuntimeVersion != RuntimeVersion)
        {
            throw new InvalidOperationException("The native OpenVINO worker does not report the pinned runtime build.");
        }

        OpenVinoDevice[] matches = (probe.Devices ?? []).Where(item => item?.Id == device).ToArray();
        if (matches.Length != 1 || string.IsNullOrWhiteSpace(matches[0].Name))
        {
            throw new InvalidOperationException($"Direct native OpenVINO device '{device}' is unavailable.");
        }

        return matches[0];
    }

    internal static string NormalizeLanguage(string? language)
    {
        if (string.IsNullOrWhiteSpace(language)) return "auto";
        string trimmed = language.Trim().ToLowerInvariant();
        int separator = trimmed.IndexOfAny(['-', '_']);
        return separator > 0 ? trimmed[..separator] : trimmed;
    }

    internal static bool IsSupportedLanguage(string language) =>
        language == "auto" || (language.Length is 2 or 3 && language.All(static value => value is >= 'a' and <= 'z'));

    private static StageRuntimePlan Block(StageRuntimePlan plan, RuntimePlanFallbackCode code, string detail) =>
        plan with { Fallback = new RuntimePlanFallback(code, detail) };

    // These export IDs are reserved for explicit requests only. Each future adapter must define its own contract and pins.
    private static readonly HashSet<string> CandidateIds = new(StringComparer.OrdinalIgnoreCase)
    {
        "OpenVINO/whisper-base-int8-ov",
        "OpenVINO/whisper-small-fp16-ov",
        "OpenVINO/whisper-small-int8-ov",
        "OpenVINO/whisper-medium-fp16-ov",
        "OpenVINO/whisper-medium-int8-ov",
        "OpenVINO/whisper-large-v3-turbo-int4-ov",
        "OpenVINO/Qwen3-ASR-0.6B-int8-ov",
        "OpenVINO/Qwen3-ASR-1.7B-int8-ov",
        "OpenVINO/Qwen3-4B-int4-ov",
        "OpenVINO/Kokoro-82M-int8-ov",
    };
}
