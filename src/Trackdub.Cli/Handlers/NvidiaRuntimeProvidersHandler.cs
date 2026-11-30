using System.Text.Json;

using Trackdub.Application.Runtime;
using Trackdub.Composition.Headless;
using Trackdub.Contracts;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Sdk;

namespace Trackdub.Cli.Handlers;

internal sealed record NvidiaRuntimeInstallOptions(
    bool AcceptLicense,
    TextWriter Output,
    TextWriter ProgressOutput);

/// <summary>
/// Headless status and install for the per-user NVIDIA runtime stack (CUDA runtime, cuDNN, TensorRT).
/// </summary>
internal static class NvidiaRuntimeProvidersHandler
{
    private const string LicenseReference = "https://docs.nvidia.com/cuda/eula/index.html";

    public static async Task<int> StatusAsync(
        TrackdubSessionFactory factory,
        TextWriter output,
        CancellationToken cancellationToken)
    {
        StudioSettings settings = await factory.GetRequiredService<IStudioSettingsService>()
            .LoadAsync(cancellationToken)
            .ConfigureAwait(false);
        NvidiaRuntimeStatus status = factory.GetRequiredService<INvidiaRuntimeInstaller>().GetStatus();

        var payload = new NvidiaRuntimeStatusOutput
        {
            IsSupported = status.IsSupported,
            LicenseAccepted = settings.NvidiaRuntimeLicenseAccepted,
            CudaRuntimeInstalled = status.CudaRuntimeInstalled,
            CuDnnInstalled = status.CuDnnInstalled,
            TensorRtInstalled = status.TensorRtInstalled,
            InstallRoot = status.InstallRoot,
            Detail = status.Detail,
        };

        await output.WriteLineAsync(JsonSerializer.Serialize(payload, CliJsonOptions.Default)).ConfigureAwait(false);
        return status.CudaRuntimeInstalled && status.CuDnnInstalled && status.TensorRtInstalled
            ? Program.ExitSuccess
            : Program.ExitPipelineFailure;
    }

    public static async Task<int> InstallAsync(
        TrackdubSessionFactory factory,
        NvidiaRuntimeInstallOptions options,
        CancellationToken cancellationToken)
    {
        (bool acceptLicense, TextWriter output, TextWriter progressOutput) = options;
        IStudioSettingsService settingsService = factory.GetRequiredService<IStudioSettingsService>();
        StudioSettings settings = await settingsService.LoadAsync(cancellationToken).ConfigureAwait(false);
        bool licenseAccepted = settings.NvidiaRuntimeLicenseAccepted;
        if (acceptLicense && !licenseAccepted)
        {
            await HeadlessPersistedEpLicenses
                .AcceptNvidiaRuntimeLicenseAsync(
                    settingsService,
                    factory.GetRequiredService<IAppStoragePaths>(),
                    cancellationToken)
                .ConfigureAwait(false);
            licenseAccepted = true;
            await progressOutput.WriteLineAsync(
                    $"Accepted NVIDIA runtime license flag in studio settings. Reference: {LicenseReference}")
                .ConfigureAwait(false);
        }

        if (!licenseAccepted)
        {
            var blocked = new NvidiaRuntimeInstallOutput
            {
                Succeeded = false,
                FailureDetail =
                    "NVIDIA runtime license not accepted. Pass --accept-license after reviewing the NVIDIA license terms.",
                LicenseReference = LicenseReference,
            };

            await output.WriteLineAsync(JsonSerializer.Serialize(blocked, CliJsonOptions.Default))
                .ConfigureAwait(false);
            return Program.ExitPipelineFailure;
        }

        var progress = new Progress<string>(message =>
        {
            if (!string.IsNullOrWhiteSpace(message))
            {
                progressOutput.WriteLine(message);
            }
        });

        NvidiaRuntimeInstallResult result = await factory.GetRequiredService<INvidiaRuntimeInstaller>()
            .EnsureInstalledAsync(progress, cancellationToken)
            .ConfigureAwait(false);

        var payload = new NvidiaRuntimeInstallOutput
        {
            Succeeded = result.Succeeded,
            InstallRoot = result.InstallRoot,
            FailureDetail = result.FailureDetail,
            LicenseReference = LicenseReference,
        };

        await output.WriteLineAsync(JsonSerializer.Serialize(payload, CliJsonOptions.Default))
            .ConfigureAwait(false);
        return result.Succeeded ? Program.ExitSuccess : Program.ExitPipelineFailure;
    }

    private sealed class NvidiaRuntimeStatusOutput
    {
        public bool IsSupported { get; init; }
        public bool LicenseAccepted { get; init; }
        public bool CudaRuntimeInstalled { get; init; }
        public bool CuDnnInstalled { get; init; }
        public bool TensorRtInstalled { get; init; }
        public string? InstallRoot { get; init; }
        public string? Detail { get; init; }
    }

    private sealed class NvidiaRuntimeInstallOutput
    {
        public bool Succeeded { get; init; }
        public string? InstallRoot { get; init; }
        public string? FailureDetail { get; init; }
        public string? LicenseReference { get; init; }
    }
}
