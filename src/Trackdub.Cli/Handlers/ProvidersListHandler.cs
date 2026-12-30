using System.Text.Json;
using System.Text.Json.Serialization;

using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Sdk;

namespace Trackdub.Cli.Handlers;

/// <summary>
/// Enumerates execution-provider kinds with canonical tags, aliases, availability, and remediation.
/// Does not install anything except documenting the existing TRT-RTX installer path.
/// </summary>
internal static class ProvidersListHandler
{
    public static async Task<int> ListAsync(
        TrackdubSessionFactory factory,
        TextWriter output,
        CancellationToken cancellationToken)
    {
        IHardwareProfileProvider hardwareProfileProvider =
            factory.GetRequiredService<IHardwareProfileProvider>();
        IExecutionProviderDiscovery discovery =
            factory.GetRequiredService<IExecutionProviderDiscovery>();

        HardwareProfile hardwareProfile = await hardwareProfileProvider
            .GetCurrentAsync(cancellationToken)
            .ConfigureAwait(false);
        IReadOnlyList<ExecutionProviderAvailability> availabilities = await discovery
            .DiscoverAsync(hardwareProfile, cancellationToken)
            .ConfigureAwait(false);

        Dictionary<ExecutionProviderKind, string> remediations = await BuildRemediationsAsync(
                factory,
                cancellationToken)
            .ConfigureAwait(false);

        var providers = new List<ProviderListRow>();
        foreach (ExecutionProviderKind kind in Enum.GetValues<ExecutionProviderKind>())
        {
            if (kind == default)
            {
                continue;
            }

            ExecutionProviderAvailability? availability = availabilities
                .FirstOrDefault(candidate => candidate.Provider == kind);

            bool isAvailable = kind is ExecutionProviderKind.Cpu
                || (availability?.IsAvailable ?? false);

            providers.Add(new ProviderListRow
            {
                Kind = kind.ToString(),
                CanonicalTag = ExecutionProviderTokens.ToCanonicalTag(kind),
                Aliases = ExecutionProviderTokens.GetAliases(kind).ToArray(),
                Available = isAvailable,
                Detail = availability?.Detail,
                Remediation = remediations.GetValueOrDefault(kind)
                    ?? DefaultRemediation(kind, isAvailable),
                Installer = kind is ExecutionProviderKind.TensorRTRtx
                    ? "trackdub providers trt-rtx install --accept-license"
                    : null,
            });
        }

        var payload = new ProvidersListOutput
        {
            Providers = providers
                .OrderBy(row => row.CanonicalTag, StringComparer.Ordinal)
                .ToArray(),
        };

        string json = JsonSerializer.Serialize(payload, CliJsonOptions.Default);
        await output.WriteLineAsync(json).ConfigureAwait(false);
        return Program.ExitSuccess;
    }

    private static async Task<Dictionary<ExecutionProviderKind, string>> BuildRemediationsAsync(
        TrackdubSessionFactory factory,
        CancellationToken cancellationToken)
    {
        Task<TensorRtRtxRuntimeReadinessSnapshot> trtTask = factory
            .GetRequiredService<ITensorRtRtxRuntimeReadinessService>()
            .ProbeAsync(allowProviderDownloads: false, cancellationToken);
        Task<MigraphxRuntimeReadinessSnapshot> migraphxTask = factory
            .GetRequiredService<IMigraphxRuntimeReadinessService>()
            .ProbeAsync(allowProviderDownloads: false, cancellationToken);
        Task<WinMlCatalogRuntimeReadinessSnapshot> openVinoTask = factory
            .GetRequiredService<IOpenVinoCatalogRuntimeReadinessService>()
            .ProbeAsync(allowProviderDownloads: false, cancellationToken);
        Task<WinMlCatalogRuntimeReadinessSnapshot> qnnTask = factory
            .GetRequiredService<IQnnCatalogRuntimeReadinessService>()
            .ProbeAsync(allowProviderDownloads: false, cancellationToken);
        Task<WinMlCatalogRuntimeReadinessSnapshot> vitisTask = factory
            .GetRequiredService<IVitisAiCatalogRuntimeReadinessService>()
            .ProbeAsync(allowProviderDownloads: false, cancellationToken);

        await Task.WhenAll(trtTask, migraphxTask, openVinoTask, qnnTask, vitisTask).ConfigureAwait(false);

        var remediations = new Dictionary<ExecutionProviderKind, string>();

        // Local helper to reduce duplication for IsReady/InstallHint projection blocks,
        // gated on the provider's supported platform.
        void AddRemediationIfNotReady(
            ExecutionProviderKind providerKind,
            bool isSupportedPlatform,
            bool isReady,
            string? installHint,
            string fallbackText)
        {
            if (isSupportedPlatform && !isReady)
            {
                remediations[providerKind] = installHint ?? fallbackText;
            }
        }

        TensorRtRtxRuntimeReadinessSnapshot trtSnapshot = await trtTask.ConfigureAwait(false);
        AddRemediationIfNotReady(ExecutionProviderKind.TensorRTRtx, trtSnapshot.IsSupportedPlatform, trtSnapshot.IsReady, trtSnapshot.InstallHint,
            "Run trackdub providers trt-rtx status, then trackdub providers trt-rtx install --accept-license, then trackdub providers trt-rtx smoke.");

        MigraphxRuntimeReadinessSnapshot migraphxSnapshot = await migraphxTask.ConfigureAwait(false);
        AddRemediationIfNotReady(ExecutionProviderKind.Migraphx, migraphxSnapshot.IsSupportedPlatform, migraphxSnapshot.IsReady, migraphxSnapshot.InstallHint,
            "Install the Windows ML MIGraphX catalog package or a ROCm ONNX Runtime build on Linux.");

        WinMlCatalogRuntimeReadinessSnapshot openVinoSnapshot = await openVinoTask.ConfigureAwait(false);
        AddRemediationIfNotReady(ExecutionProviderKind.OpenVinoCatalog, openVinoSnapshot.IsSupportedPlatform, openVinoSnapshot.IsReady, openVinoSnapshot.InstallHint,
            "Accept the Intel OpenVINO license in settings and install the Windows ML OpenVINO catalog EP.");

        WinMlCatalogRuntimeReadinessSnapshot qnnSnapshot = await qnnTask.ConfigureAwait(false);
        AddRemediationIfNotReady(ExecutionProviderKind.Qnn, qnnSnapshot.IsSupportedPlatform, qnnSnapshot.IsReady, qnnSnapshot.InstallHint,
            "Accept the Qualcomm QNN license in settings and install the Windows ML QNN catalog EP.");

        WinMlCatalogRuntimeReadinessSnapshot vitisSnapshot = await vitisTask.ConfigureAwait(false);
        AddRemediationIfNotReady(ExecutionProviderKind.VitisAi, vitisSnapshot.IsSupportedPlatform, vitisSnapshot.IsReady, vitisSnapshot.InstallHint,
            "Accept the AMD Ryzen AI license in settings and install the Windows ML VitisAI catalog EP.");

        return remediations;
    }

    private static string DefaultRemediation(ExecutionProviderKind kind, bool isAvailable)
    {
        if (isAvailable)
        {
            return $"Ready. Pin with --execution-provider {ExecutionProviderTokens.ToCanonicalTag(kind)}.";
        }

        return kind switch
        {
            ExecutionProviderKind.CoreMl => "CoreML requires macOS.",
            ExecutionProviderKind.DirectMl => "DirectML requires Windows with a compatible GPU and Windows ML.",
            ExecutionProviderKind.Cuda => "Native CUDA requires a compatible NVIDIA ORT build (Linux; advanced Windows).",
            ExecutionProviderKind.TensorRt => "Native TensorRT requires libnvinfer and a TensorRT-capable ORT build.",
            ExecutionProviderKind.OpenVino => "Standalone OpenVINO requires the OpenVINO runtime component.",
            ExecutionProviderKind.Vulkan => "Vulkan runs SAM-Audio through audio.cpp and explicit Whisper ASR through whisper.cpp: needs a Vulkan GPU driver and the matching native library (docs/reference/gpu-execution-providers.md).",
            ExecutionProviderKind.Dnnl => "oneDNN / DNNL requires the onnxruntime-dnnl package on this host.",
            _ => $"Provider {ExecutionProviderTokens.ToCanonicalTag(kind)} is not available on this machine.",
        };
    }

    private sealed class ProvidersListOutput
    {
        [JsonPropertyName("providers")]
        public required ProviderListRow[] Providers { get; init; }
    }

    private sealed class ProviderListRow
    {
        [JsonPropertyName("kind")]
        public required string Kind { get; init; }

        [JsonPropertyName("canonicalTag")]
        public required string CanonicalTag { get; init; }

        [JsonPropertyName("aliases")]
        public required string[] Aliases { get; init; }

        [JsonPropertyName("available")]
        public required bool Available { get; init; }

        [JsonPropertyName("detail")]
        public string? Detail { get; init; }

        [JsonPropertyName("remediation")]
        public required string Remediation { get; init; }

        [JsonPropertyName("installer")]
        public string? Installer { get; init; }
    }
}
