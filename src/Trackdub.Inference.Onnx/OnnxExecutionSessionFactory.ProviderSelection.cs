using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Runtime.InteropServices;
using Microsoft.Extensions.Logging;
using Trackdub.Contracts;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Contracts.Benchmarking;
using Trackdub.Contracts.Diagnostics;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Dnnl;
using Trackdub.Inference.Onnx.EpContext;
using Trackdub.Inference.Onnx.ExecutionProviders;
using Trackdub.Inference.Onnx.Pool;
#if WINDOWS
using Trackdub.Inference.Onnx.WindowsMl;
#endif
using Trackdub.Inference.Onnx.Migraphx;
using Trackdub.Inference.Onnx.TensorRtRtx;
using Trackdub.Inference.Runtime.Migraphx;
using Trackdub.Inference.Runtime.TensorRtRtx;
using Trackdub.Inference.Runtime.WinMlCatalog;
using Trackdub.Inference.Runtime.Planning;
using Microsoft.ML.OnnxRuntime;

namespace Trackdub.Inference.Onnx;

internal static partial class OnnxExecutionSessionFactory
{
    private sealed class SessionOptionsDisposeHolder : IDisposable
    {
        public SessionOptionsDisposeHolder(SessionOptions current)
        {
            Current = current;
        }

        public SessionOptions Current { get; set; }

        public void Dispose()
        {
            Current.Dispose();
        }
    }

    internal sealed record SessionOptionsFactoryBundle(
        Func<SessionOptions> CreateOptions,
        ExecutionProviderKind RequestedProvider,
        ExecutionProviderKind SelectedProvider,
        string BootstrapDetail);

    internal static async Task<SessionOptionsFactoryBundle> CreateSessionOptionsFactoryAsync(
        ExecutionProviderKind requestedProvider,
        CancellationToken cancellationToken,
        IReadOnlyDictionary<string, string>? additionalTrtOptions = null,
        bool hasExplicitProviderPreference = false)
    {
        var bootstrapResult = await BootstrapTrackedAsync(requestedProvider, allowDownloads: true, cancellationToken)
            .ConfigureAwait(false);
        WindowsMlExecutionDevicePolicy devicePolicy = await ResolveDevicePolicyAsync(cancellationToken, hasExplicitProviderPreference)
            .ConfigureAwait(false);
        ExecutionProviderKind sessionProvider = ResolveSessionOptionsProvider(
            requestedProvider,
            bootstrapResult.SelectedProvider);
        SessionOptionsSelection probeSelection = CreateSessionOptions(new SessionOptionsRequest(
            sessionProvider,
            devicePolicy,
            additionalTrtOptions));
        ExecutionProviderKind selectedProvider = probeSelection.SelectedProvider;
        probeSelection.Options.Dispose();

        return new SessionOptionsFactoryBundle(
            () => CreateSessionOptions(new SessionOptionsRequest(sessionProvider, devicePolicy, additionalTrtOptions)).Options,
            requestedProvider,
            selectedProvider,
            FormatBootstrapDetail(bootstrapResult.Detail, probeSelection.FallbackReason) ?? string.Empty);
    }

    /// <summary>
    /// Packaged DirectML is included with Windows ML. Catalog RegisterCertifiedAsync is not a
    /// prerequisite for GetEpDevices/append, so a bootstrap CPU select must not skip the DML path.
    /// Native CUDA on Windows still wins when bootstrap selected CUDA.
    /// </summary>
    internal static ExecutionProviderKind ResolveSessionOptionsProvider(
        ExecutionProviderKind requestedProvider,
        ExecutionProviderKind bootstrapSelectedProvider)
    {
        if (requestedProvider is ExecutionProviderKind.DirectMl)
        {
            return OperatingSystem.IsWindows()
                ? ExecutionProviderKind.DirectMl
                : bootstrapSelectedProvider;
        }

        if (requestedProvider is ExecutionProviderKind.Cuda)
        {
#if TRACKDUB_ORT_STOCK
            // The stock CUDA worker carries no Windows ML payload, so there is no DirectML
            // fallback here: a bootstrap CPU select means CPU, and bootstrap CUDA means CUDA.
            return bootstrapSelectedProvider;
#else
            return bootstrapSelectedProvider is ExecutionProviderKind.Cpu && OperatingSystem.IsWindows()
                ? ExecutionProviderKind.DirectMl
                : bootstrapSelectedProvider;
#endif
        }

        return bootstrapSelectedProvider;
    }

    private static SessionPoolKey WithOpenVinoResidency(SessionPoolKey key) =>
        key.Provider is ExecutionProviderKind.OpenVino
            ? key with { UseOpenVinoCpuProxy = _openVinoAvailability.UseOpenVinoCpuProxy }
            : key;

    private static ExecutionProviderKind ResolveSharedSelectedProvider(
        ExecutionProviderKind requestedProvider,
        ExecutionProviderKind firstSessionProvider,
        ExecutionProviderKind secondSessionProvider)
    {
        if (firstSessionProvider == secondSessionProvider)
        {
            return firstSessionProvider;
        }

        return requestedProvider is ExecutionProviderKind.TensorRTRtx
            ? ExecutionProviderKind.Cpu
            : requestedProvider;
    }

    internal sealed record SessionOptionsSelection(
        SessionOptions Options,
        ExecutionProviderKind SelectedProvider,
        string? FallbackReason = null)
    {
        public SessionOptionsRequest? Request { get; init; }
    }

    private static string BuildSessionOptionsFingerprint(SessionOptionsSelection selection)
    {
        SessionOptionsRequest request = selection.Request
            ?? throw new InvalidOperationException("Session options selection is missing its request snapshot.");
        ExecutionProviderKind selectedProviderKind = selection.SelectedProvider;
        InferenceTuningValues snapshot = request.Tuning ?? InferenceTuning.Current;
        if (selectedProviderKind is ExecutionProviderKind.TensorRTRtx)
        {
            var combinedOptions = new Dictionary<string, string>(
                BuildTensorRtRtxOptions(request.AdditionalTrtOptions, request.EnableCudaGraph, snapshot), StringComparer.Ordinal);
            return AddCpuArenaFingerprint(SessionPoolKey.HashOptions(combinedOptions), snapshot);
        }

        if (selectedProviderKind is ExecutionProviderKind.TensorRt)
        {
            var combinedOptions = new Dictionary<string, string>(
                BuildTensorRtOptions(request.AdditionalTrtOptions), StringComparer.Ordinal);
            return AddCpuArenaFingerprint(SessionPoolKey.HashOptions(combinedOptions), snapshot);
        }

        if (ShouldIncludePolicyInFingerprint(request.DevicePolicy, selectedProviderKind))
        {
            return AddCpuArenaFingerprint(SessionPoolKey.HashOptions(new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["windows_ml_device_policy"] = WindowsMlExecutionDevicePolicySettings.ToKey(request.DevicePolicy)
            }), snapshot);
        }

        return AddCpuArenaFingerprint(SessionPoolKey.HashOptions(null), snapshot);
    }

    private static string AddCpuArenaFingerprint(string fingerprint, InferenceTuningValues tuning) =>
        $"{fingerprint}|cpu-arena-disabled:{Common.SessionEfficiencyEnvironment.DisableCpuMemArenaFor(tuning)}";

    private static bool ShouldIncludePolicyInFingerprint(
        WindowsMlExecutionDevicePolicy devicePolicy,
        ExecutionProviderKind selectedProviderKind) =>
        ProviderNames.ShouldUseCatalogDevicePolicy(devicePolicy, selectedProviderKind);

    private static string? MergeFallbackReasons(string? encoder, string? decoder) =>
        (encoder, decoder) switch
        {
            (null, null) => null,
            ({ } e, null) => e,
            (null, { } d) => d,
            ({ } e, { } d) when e == d => e,
            ({ } e, { } d) => $"Encoder: {e} Decoder: {d}"
        };

    private static string? FormatBootstrapDetail(
        string? bootstrapDetail,
        string? sessionOptionsFallbackReason)
    {
        if (string.IsNullOrWhiteSpace(sessionOptionsFallbackReason))
        {
            return bootstrapDetail;
        }

        return string.IsNullOrWhiteSpace(bootstrapDetail)
            ? $"Session options fallback reason: {sessionOptionsFallbackReason}"
            : $"{bootstrapDetail} Session options fallback reason: {sessionOptionsFallbackReason}";
    }

    private static SessionOptions CreateBaseSessionOptions(
        WindowsMlExecutionDevicePolicy devicePolicy,
        out bool devicePolicyApplied,
        SessionOptionsRequest? request = null)
    {
        bool tensorRtRtx = request?.Provider is ExecutionProviderKind.TensorRTRtx;
        InferenceTuningValues tuning = request?.Tuning ?? InferenceTuning.Current;
        SessionOptions options = new()
        {
            GraphOptimizationLevel = tensorRtRtx
                ? GraphOptimizationLevel.ORT_ENABLE_BASIC
                : GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            LogId = request?.LogId ?? string.Empty,
            EnableCpuMemArena = !Common.SessionEfficiencyEnvironment.DisableCpuMemArenaFor(tuning)
        };

        devicePolicyApplied = false;
#if WINDOWS
        devicePolicyApplied = WindowsMlExecutionDevicePolicyMapper.ApplyIfNeeded(options, devicePolicy);
#endif
        return options;
    }

    /// <summary>
    /// Reports when the runtime did not apply a requested Windows ML device policy, so
    /// diagnostics and fingerprints do not claim behavior that never took effect.
    /// </summary>
    private static string? BuildDevicePolicyFallbackReason(
        WindowsMlExecutionDevicePolicy devicePolicy,
        bool devicePolicyApplied) =>
        !devicePolicyApplied && devicePolicy != WindowsMlExecutionDevicePolicy.Explicit
            ? $"Requested Windows ML device policy '{WindowsMlExecutionDevicePolicySettings.ToKey(devicePolicy)}' " +
              "was not applied by the loaded runtime; the session falls back to explicit provider selection."
            : null;

    internal sealed record SessionOptionsRequest(
        ExecutionProviderKind Provider,
        WindowsMlExecutionDevicePolicy DevicePolicy,
        IReadOnlyDictionary<string, string>? AdditionalTrtOptions = null,
        bool EnableCudaGraph = DefaultEnableCudaGraph,
        string? LogId = null,
        string? TrtModelPath = null,
        InferenceTuningValues? Tuning = null);

    private static SessionOptionsSelection CreateSessionOptions(SessionOptionsRequest request)
    {
        InferenceTuningValues tuning = request.Tuning ?? InferenceTuning.Current;
        SessionOptionsRequest snapshotRequest = request with { Tuning = tuning };
        return CreateSessionOptionsCore(snapshotRequest) with { Request = snapshotRequest };
    }

    private static SessionOptionsSelection CreateSessionOptionsCore(SessionOptionsRequest request)
    {
        ExecutionProviderKind provider = request.Provider;
        bool useCatalogDevicePolicy = ProviderNames.ShouldUseCatalogDevicePolicy(request.DevicePolicy, provider);
        SessionOptions options = CreateBaseSessionOptions(
            useCatalogDevicePolicy ? request.DevicePolicy : WindowsMlExecutionDevicePolicy.Explicit,
            out bool devicePolicyApplied,
            request);

        if (provider is ExecutionProviderKind.Cpu)
        {
            return new SessionOptionsSelection(options, ExecutionProviderKind.Cpu,
                ProviderNames.BuildIneligiblePolicyReason(request.DevicePolicy, provider));
        }

        if (useCatalogDevicePolicy && devicePolicyApplied)
        {
            return new SessionOptionsSelection(options, provider);
        }

        SessionOptionsSelection selection = AppendProviderSpecificSelection(options, request)
            ?? throw new ArgumentOutOfRangeException(nameof(request), provider, "Unsupported execution provider kind.");
        string? policyReason = useCatalogDevicePolicy
            ? BuildDevicePolicyFallbackReason(request.DevicePolicy, devicePolicyApplied)
            : ProviderNames.BuildIneligiblePolicyReason(request.DevicePolicy, provider);
        return selection with { FallbackReason = MergeFallbackReasons(selection.FallbackReason, policyReason) };
    }

    private static readonly IReadOnlyDictionary<ExecutionProviderKind,
        Func<SessionOptions, SessionOptionsRequest, SessionOptionsSelection?>> ProviderSelectionFactories =
        new Dictionary<ExecutionProviderKind, Func<SessionOptions, SessionOptionsRequest, SessionOptionsSelection?>>
        {
            [ExecutionProviderKind.DirectMl] = static (options, _) => CreateDirectMlSelection(options),
            [ExecutionProviderKind.Dnnl] = static (options, _) => CreateDnnlSelection(options),
            [ExecutionProviderKind.TensorRTRtx] = static (options, request) => CreateTensorRtSelection(options, request),
            [ExecutionProviderKind.TensorRt] = static (options, request) => OperatingSystem.IsMacOS()
                ? null
                : CreateTensorRtSelection(options, request),
            [ExecutionProviderKind.Migraphx] = static (options, _) => CreateMigraphxSelection(options),
            [ExecutionProviderKind.CoreMl] = static (options, _) => CreateCoreMlSelection(options),
            [ExecutionProviderKind.OpenVinoCatalog] = static (options, _) => CreateOpenVinoCatalogSelection(options),
            [ExecutionProviderKind.Qnn] = static (options, _) => CreateQnnSelection(options),
            [ExecutionProviderKind.AmdGpu] = static (options, _) => CreateAmdGpuSelection(options),
            [ExecutionProviderKind.VitisAi] = static (options, _) => CreateVitisAiSelection(options),
            [ExecutionProviderKind.Cuda] = static (options, _) => OperatingSystem.IsMacOS()
                ? null
                : CreateCudaSelection(options),
#if LINML
            [ExecutionProviderKind.OpenVino] = static (options, _) => OperatingSystem.IsLinux()
                ? CreateLinuxOpenVinoSelection(options)
                : null,
#endif
        };

    private static SessionOptionsSelection? AppendProviderSpecificSelection(
        SessionOptions options,
        SessionOptionsRequest request) =>
        ProviderSelectionFactories.TryGetValue(request.Provider, out var factory)
            ? factory(options, request)
            : null;

    private static SessionOptionsSelection CreateDirectMlSelection(SessionOptions options)
    {
        if (!TryAppendDirectMlProvider(options, out string? catalogFailure) &&
            !TryAppendDirectMlProviderDirect(options, out string? directFailure))
        {
            return new SessionOptionsSelection(
                options,
                ExecutionProviderKind.Cpu,
                "Requested dml but DirectML append failed; CPU fallback activated. "
                + $"catalog: {catalogFailure ?? "n/a"}; direct: {directFailure ?? "n/a"}");
        }

        return new SessionOptionsSelection(options, ExecutionProviderKind.DirectMl);
    }

    private static SessionOptionsSelection CreateDnnlSelection(SessionOptions options)
    {
        ExecutionProviderKind selectedProvider = DnnlSessionOptionsExtensions.AppendDnnlOrFallback(
            options,
            out string? failureReason);
        return selectedProvider is ExecutionProviderKind.Dnnl
            ? new SessionOptionsSelection(options, selectedProvider)
            : new SessionOptionsSelection(
                options,
                ExecutionProviderKind.Cpu,
                $"Requested dnnl but AppendExecutionProvider_Dnnl failed: {failureReason ?? "unknown failure"}");
    }

    internal static SessionOptionsSelection BuildTensorRtFallbackSelection(
        SessionOptions options,
        ExecutionProviderKind requestedProvider,
        ExecutionProviderKind selectedProvider)
    {
        if (selectedProvider == requestedProvider)
        {
            return new SessionOptionsSelection(options, selectedProvider);
        }

        (string requestedLabel, string deviceLabel) = requestedProvider switch
        {
            ExecutionProviderKind.TensorRTRtx => ("tensorrt-rtx", "TensorRT RTX EP device"),
            ExecutionProviderKind.TensorRt => ("tensorrt", "classic TensorRT EP device"),
            _ => throw new ArgumentOutOfRangeException(nameof(requestedProvider), requestedProvider, "Not a TensorRT provider."),
        };

        return new SessionOptionsSelection(
            options,
            selectedProvider,
            $"Requested {requestedLabel} but {deviceLabel} was unavailable; fell back to {ProviderNames.FormatProviderLabel(selectedProvider)}.");
    }

    private static SessionOptionsSelection CreateMigraphxSelection(SessionOptions options)
    {
        ExecutionProviderKind selectedProvider = MigraphxSessionOptionsExtensions.AppendMigraphxOrFallback(options);
        return new SessionOptionsSelection(options, selectedProvider);
    }

    private static SessionOptionsSelection CreateCoreMlSelection(SessionOptions options)
    {
        if (!OperatingSystem.IsMacOS())
            throw new InvalidOperationException("CoreML EP is only available on macOS.");
        options.AppendExecutionProvider_CoreML(GetCoreMlFlags());
        return new SessionOptionsSelection(options, ExecutionProviderKind.CoreMl);
    }

    private static SessionOptionsSelection CreateCudaSelection(SessionOptions options)
    {
        options.AppendExecutionProvider_CUDA(deviceId: 0);
        return new SessionOptionsSelection(options, ExecutionProviderKind.Cuda);
    }

    private static SessionOptionsSelection CreateTensorRtSelection(
        SessionOptions options,
        SessionOptionsRequest request)
    {
        ExecutionProviderKind selectedProvider = request.Provider switch
        {
            ExecutionProviderKind.TensorRTRtx => AppendTensorRtRtxOrFallbackProvider(
                options,
                request.AdditionalTrtOptions,
                request.EnableCudaGraph,
                request.Tuning),
            ExecutionProviderKind.TensorRt => AppendTensorRtOrFallbackProvider(
                options,
                request.AdditionalTrtOptions,
                request.TrtModelPath),
            _ => throw new ArgumentOutOfRangeException(nameof(request), request.Provider, "Not a TensorRT provider."),
        };
        return BuildTensorRtFallbackSelection(options, request.Provider, selectedProvider);
    }

#if LINML
    [System.Runtime.Versioning.SupportedOSPlatform("linux")]
    private static SessionOptionsSelection CreateLinuxOpenVinoSelection(SessionOptions options)
    {
        if (!ExecutionProviders.LinMl.LinMlOpenVinoCatalog.Default.TryAppend(
                options, cpuOnly: _openVinoAvailability.UseOpenVinoCpuProxy, out string? failureReason))
        {
            return new SessionOptionsSelection(
                options,
                ExecutionProviderKind.Cpu,
                $"Requested openvino but the OpenVINO plugin EP append failed; CPU fallback activated. {failureReason}");
        }

        return new SessionOptionsSelection(options, ExecutionProviderKind.OpenVino);
    }
#endif

    private static SessionOptionsSelection CreateOpenVinoCatalogSelection(SessionOptions options)
    {
        ExecutionProviderKind selectedProvider =
            WinMlCatalog.WinMlCatalogSessionOptionsExtensions.AppendOpenVinoCatalogOrFallback(options);
        return new SessionOptionsSelection(options, selectedProvider);
    }

    private static SessionOptionsSelection CreateQnnSelection(SessionOptions options)
    {
        ExecutionProviderKind selectedProvider =
            WinMlCatalog.WinMlCatalogSessionOptionsExtensions.AppendQnnOrFallback(options);
        return new SessionOptionsSelection(options, selectedProvider);
    }

    private static SessionOptionsSelection CreateAmdGpuSelection(SessionOptions options)
    {
        try
        {
            return WinMlCatalog.AmdGpuOrtDevice.TryAppend(options, out string? failure)
                ? new(options, ExecutionProviderKind.AmdGpu)
                : new(options, ExecutionProviderKind.Cpu, failure);
        }
        catch
        {
            options.Dispose();
            throw;
        }
    }

    private static SessionOptionsSelection CreateVitisAiSelection(SessionOptions options)
    {
        ExecutionProviderKind selectedProvider =
            WinMlCatalog.WinMlCatalogSessionOptionsExtensions.AppendVitisAiOrFallback(options);
        return new SessionOptionsSelection(options, selectedProvider);
    }

    private static CoreMLFlags GetCoreMlFlags()
    {
        const CoreMLFlags appleSiliconFlags =
            CoreMLFlags.COREML_FLAG_ONLY_ENABLE_DEVICE_WITH_ANE |
            CoreMLFlags.COREML_FLAG_CREATE_MLPROGRAM;

        bool isAppleSilicon = RuntimeInformation.ProcessArchitecture == Architecture.Arm64
            && OperatingSystem.IsMacOS();

        return isAppleSilicon
            ? appleSiliconFlags
            : CoreMLFlags.COREML_FLAG_USE_NONE;
    }

    internal static bool TryAppendDirectMlProvider(SessionOptions options, out string? failureReason) =>
        TryAppendProvider(options, AppendDirectMlProvider, out failureReason);

    // Direct DML path — no WinML catalog/WinAppSDK bootstrap required.
    // Used when the catalog path is unavailable (e.g., test processes, headless runners).
    internal static bool TryAppendDirectMlProviderDirect(SessionOptions options, out string? failureReason) =>
        TryAppendProvider(options, static target => target.AppendExecutionProvider_DML(deviceId: 0), out failureReason);

    private static bool TryAppendProvider(
        SessionOptions options,
        Action<SessionOptions> appendProvider,
        out string? failureReason)
    {
        try
        {
            appendProvider(options);
            failureReason = null;
            return true;
        }
        catch (Exception ex) when (ex is OnnxRuntimeException or InvalidOperationException or DllNotFoundException or EntryPointNotFoundException)
        {
            failureReason = ex.Message;
            return false;
        }
    }
}
