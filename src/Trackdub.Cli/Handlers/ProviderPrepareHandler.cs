using System.Text.Json;
using System.Text.Json.Serialization;

using Trackdub.Application.Runtime;
using Trackdub.Composition.Headless;
using Trackdub.Contracts;
using Trackdub.Contracts.StarterPacks;
using Trackdub.Domain;
using Trackdub.Sdk;

namespace Trackdub.Cli.Handlers;

/// <summary>
/// Headless provider preparation: explicit license persistence followed by the existing
/// GPU runtime install orchestrator. Drivers, OS updates, Store policy, and reboots remain manual.
/// </summary>
internal static class ProviderPrepareHandler
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        Converters = { new JsonStringEnumConverter(JsonNamingPolicy.CamelCase) },
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
    };

    public static async Task<int> PrepareAsync(
        TrackdubSessionFactory factory,
        ExecutionProviderKind provider,
        bool acceptLicense,
        TextWriter output,
        TextWriter progressOutput,
        CancellationToken cancellationToken)
    {
        string providerTag = ExecutionProviderTokens.ToCanonicalTag(provider);

        if (provider is ExecutionProviderKind.Cpu or ExecutionProviderKind.DirectMl)
        {
            var included = new PrepareOutput
            {
                Succeeded = true,
                Provider = providerTag,
                LicenseAccepted = true,
                Detail = "Included runtime; no separate execution-provider install is required.",
            };
            await output.WriteLineAsync(JsonSerializer.Serialize(included, JsonOptions)).ConfigureAwait(false);
            return Program.ExitSuccess;
        }

        StarterPackGpuRuntimeKind? runtimeKind = MapRuntimeKind(provider);
        if (runtimeKind is null)
        {
            var unsupported = new PrepareOutput
            {
                Succeeded = false,
                Provider = providerTag,
                FailureDetail = $"No headless prepare route exists for '{providerTag}'. Use the vendor-specific installer or Model Manager.",
            };
            await output.WriteLineAsync(JsonSerializer.Serialize(unsupported, JsonOptions)).ConfigureAwait(false);
            return Program.ExitPipelineFailure;
        }

        if (!acceptLicense)
        {
            var licenseRequired = new PrepareOutput
            {
                Succeeded = false,
                Provider = providerTag,
                RuntimeKind = runtimeKind.ToString(),
                LicenseAccepted = false,
                FailureDetail = "--accept-license is required. Read and accept the vendor license before installing this execution provider.",
            };
            await output.WriteLineAsync(JsonSerializer.Serialize(licenseRequired, JsonOptions)).ConfigureAwait(false);
            return Program.ExitPipelineFailure;
        }

        IAppStoragePaths storagePaths = factory.GetRequiredService<IAppStoragePaths>();
        await PersistLicenseAsync(storagePaths, provider, cancellationToken).ConfigureAwait(false);

        IGpuRuntimeInstallOrchestrator orchestrator =
            factory.GetRequiredService<IGpuRuntimeInstallOrchestrator>();

        var progress = new ConsoleProgress(progressOutput);
        GpuRuntimeInstallResult result = await orchestrator
            .InstallAsync(runtimeKind.Value, progress, cancellationToken)
            .ConfigureAwait(false);

        var payload = new PrepareOutput
        {
            Succeeded = result.Succeeded,
            Provider = providerTag,
            RuntimeKind = runtimeKind.ToString(),
            LicenseAccepted = true,
            Detail = result.Detail,
            FailureDetail = result.FailureDetail,
        };

        await output.WriteLineAsync(JsonSerializer.Serialize(payload, JsonOptions)).ConfigureAwait(false);
        return result.Succeeded ? Program.ExitSuccess : Program.ExitPipelineFailure;
    }

    private static StarterPackGpuRuntimeKind? MapRuntimeKind(ExecutionProviderKind provider) => provider switch
    {
        ExecutionProviderKind.TensorRTRtx => StarterPackGpuRuntimeKind.NvidiaTensorRtRtx,
        ExecutionProviderKind.Qnn => StarterPackGpuRuntimeKind.QualcommQnn,
        ExecutionProviderKind.OpenVinoCatalog => StarterPackGpuRuntimeKind.IntelOpenVino,
        ExecutionProviderKind.VitisAi => StarterPackGpuRuntimeKind.AmdVitisAi,
        ExecutionProviderKind.Migraphx => StarterPackGpuRuntimeKind.AmdMigraphx,
        _ => null,
    };

    private static Task PersistLicenseAsync(
        IAppStoragePaths storagePaths,
        ExecutionProviderKind provider,
        CancellationToken cancellationToken) => provider switch
        {
            ExecutionProviderKind.TensorRTRtx =>
                HeadlessPersistedEpLicenses.PersistNvidiaTensorRtRtxAcceptanceAsync(storagePaths, cancellationToken),
            ExecutionProviderKind.Qnn =>
                HeadlessPersistedEpLicenses.PersistQualcommQnnAcceptanceAsync(storagePaths, cancellationToken),
            ExecutionProviderKind.OpenVinoCatalog =>
                HeadlessPersistedEpLicenses.PersistIntelOpenVinoAcceptanceAsync(storagePaths, cancellationToken),
            ExecutionProviderKind.VitisAi or ExecutionProviderKind.Migraphx =>
                HeadlessPersistedEpLicenses.PersistAmdRyzenAiAcceptanceAsync(storagePaths, cancellationToken),
            _ => Task.CompletedTask,
        };

    private sealed class ConsoleProgress(TextWriter writer) : IProgress<string>
    {
        public void Report(string value)
        {
            writer.WriteLine(value);
            writer.Flush();
        }
    }

    private sealed class PrepareOutput
    {
        public bool Succeeded { get; init; }
        public string Provider { get; init; } = string.Empty;
        public string? RuntimeKind { get; init; }
        public bool LicenseAccepted { get; init; }
        public string? Detail { get; init; }
        public string? FailureDetail { get; init; }
    }
}
