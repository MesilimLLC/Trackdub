using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using Microsoft.Extensions.Logging;
using Trackdub.Contracts;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Contracts.Diagnostics;
using Trackdub.Contracts.Benchmarking;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Dnnl;
using Trackdub.Inference.Onnx.EpContext;
using Trackdub.Inference.Onnx.ExecutionProviders;
using Trackdub.Inference.Onnx.ExecutionProviders.Mac;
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

        return requestedProvider is ExecutionProviderKind.TensorRTRtx or ExecutionProviderKind.CoreMl
            ? ExecutionProviderKind.Cpu
            : requestedProvider;
    }

    internal sealed record SessionOptionsSelection(
        SessionOptions Options,
        ExecutionProviderKind SelectedProvider,
        string? FallbackReason = null)
    {
        /// <summary>
        /// The saved tuning snapshot the options were built from; null when the selection was not
        /// produced by <see cref="CreateSessionOptions"/>. Pool keys derive from this snapshot.
        /// </summary>
        public InferenceTuningValues? Tuning { get; init; }

        /// <summary>True when this session's options disable CPU EP fallback.</summary>
        public bool CpuFallbackDisabled { get; init; }
    }

    private static void EnsureRequiredProviderSelection(
        ExecutionProviderKind requiredProvider,
        bool isRequired,
        SessionOptionsSelection selection)
    {
        if (isRequired && selection.SelectedProvider != requiredProvider)
        {
            string detail = string.IsNullOrWhiteSpace(selection.FallbackReason)
                ? string.Empty
                : $" {selection.FallbackReason}";
            throw new InvalidOperationException(
                $"Required execution provider '{requiredProvider}' could not be honored; runtime selected '{selection.SelectedProvider}'.{detail}");
        }
    }

    /// <summary>
    /// Pool-key fingerprint of the session options. Includes the effective CPU memory arena flag so a
    /// saved arena change cannot reuse a resident session built with the old setting. Pass the
    /// snapshot the options were created from so the key describes the session that was built.
    /// </summary>
    private static string BuildSessionOptionsFingerprint(
        ExecutionProviderKind selectedProviderKind,
        WindowsMlExecutionDevicePolicy devicePolicy,
        IReadOnlyDictionary<string, string>? additionalTrtOptions,
        bool enableCudaGraph = DefaultEnableCudaGraph) =>
        BuildProviderOptionsFingerprint(
            selectedProviderKind, devicePolicy, additionalTrtOptions, enableCudaGraph, InferenceTuning.Current);

    internal static string BuildSessionOptionsFingerprintForTuning(
        ExecutionProviderKind selectedProviderKind,
        WindowsMlExecutionDevicePolicy devicePolicy,
        IReadOnlyDictionary<string, string>? additionalTrtOptions,
        bool enableCudaGraph = DefaultEnableCudaGraph,
        InferenceTuningValues? tuning = null)
    {
        InferenceTuningValues snapshot = tuning ?? InferenceTuning.Current;
        bool arenaDisabled = Common.SessionEfficiencyEnvironment.DisableCpuMemArenaFor(snapshot);
        return $"{BuildProviderOptionsFingerprint(selectedProviderKind, devicePolicy, additionalTrtOptions, enableCudaGraph, snapshot)}|cpu-arena-disabled:{arenaDisabled}";
    }

    private static string BuildProviderOptionsFingerprint(
        ExecutionProviderKind selectedProviderKind,
        WindowsMlExecutionDevicePolicy devicePolicy,
        IReadOnlyDictionary<string, string>? additionalTrtOptions,
        bool enableCudaGraph,
        InferenceTuningValues tuning)
    {
        if (selectedProviderKind is ExecutionProviderKind.TensorRTRtx)
        {
            var combinedOptions = new Dictionary<string, string>(
                BuildTensorRtRtxOptionsForTuning(additionalTrtOptions, enableCudaGraph, tuning), StringComparer.Ordinal);
            return SessionPoolKey.HashOptions(combinedOptions);
        }

        if (selectedProviderKind is ExecutionProviderKind.TensorRt)
        {
            var combinedOptions = new Dictionary<string, string>(
                BuildTensorRtOptions(additionalTrtOptions), StringComparer.Ordinal);
            return SessionPoolKey.HashOptions(combinedOptions);
        }

        if (selectedProviderKind is ExecutionProviderKind.Cuda)
        {
            return SessionPoolKey.HashOptions(
                new Dictionary<string, string>(BuildCudaOptions(null), StringComparer.Ordinal));
        }

        if (selectedProviderKind is ExecutionProviderKind.CoreMl)
        {
            return SessionPoolKey.HashOptions(new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["coreml_flags"] = ((int)GetCoreMlFlags()).ToString(CultureInfo.InvariantCulture),
            });
        }

        if (ShouldIncludePolicyInFingerprint(devicePolicy, selectedProviderKind))
        {
            return SessionPoolKey.HashOptions(new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["windows_ml_device_policy"] = WindowsMlExecutionDevicePolicySettings.ToKey(devicePolicy)
            });
        }

        return SessionPoolKey.HashOptions(null);
    }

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
        bool tensorRtRtx = false,
        string? logId = null,
        InferenceTuningValues? tuning = null)
    {
        SessionOptions options = new()
        {
            GraphOptimizationLevel = tensorRtRtx
                ? GraphOptimizationLevel.ORT_ENABLE_BASIC
                : GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            LogId = logId ?? string.Empty,
            EnableCpuMemArena = !Common.SessionEfficiencyEnvironment.DisableCpuMemArenaFor(tuning ?? InferenceTuning.Current)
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
        InferenceTuningValues? Tuning = null,
        int? DeviceIndex = null,
        DeviceKind? PlannedDeviceKind = null,
        uint? HardwareVendorId = null,
        uint? HardwareDeviceId = null,
        string? HardwareBindingKey = null,
        long? AdapterLuid = null,
        bool AllowProviderInitFallback = true);

    internal static SessionOptions CreateSessionOptionsForTesting(ExecutionProviderKind provider, string modelPath) =>
        CreateSessionOptions(new SessionOptionsRequest(
            provider,
            WindowsMlExecutionDevicePolicy.Explicit,
            TrtModelPath: modelPath)).Options;

    internal static SessionOptionsSelection CreateSessionOptions(SessionOptionsRequest request)
    {
        // One snapshot builds the options and is carried on the selection for the pool key.
        InferenceTuningValues tuning = request.Tuning ?? InferenceTuning.Current;
        return CreateSessionOptionsCore(request with { Tuning = tuning }) with { Tuning = tuning };
    }

    private static SessionOptionsSelection CreateSessionOptionsCore(SessionOptionsRequest request)
    {
        ExecutionProviderKind provider = request.Provider;
        bool hasPhysicalDeviceTarget = request.HardwareVendorId.HasValue && request.HardwareDeviceId.HasValue;
        bool useCatalogDevicePolicy = !hasPhysicalDeviceTarget
            && ProviderNames.ShouldUseCatalogDevicePolicy(request.DevicePolicy, provider);
        SessionOptions options = CreateBaseSessionOptions(
            useCatalogDevicePolicy ? request.DevicePolicy : WindowsMlExecutionDevicePolicy.Explicit,
            out bool devicePolicyApplied,
            tensorRtRtx: provider is ExecutionProviderKind.TensorRTRtx, logId: request.LogId,
            tuning: request.Tuning);

        try
        {
            if (provider is ExecutionProviderKind.TensorRTRtx)
            {
                Chatterbox.ChatterboxTrtProfiles.ApplySessionOptions(options, request.TrtModelPath);
            }

            if (provider is ExecutionProviderKind.Cpu)
            {
                return new SessionOptionsSelection(options, ExecutionProviderKind.Cpu,
                    ProviderNames.BuildIneligiblePolicyReason(request.DevicePolicy, provider));
            }

            if (useCatalogDevicePolicy && devicePolicyApplied)
            {
                return new SessionOptionsSelection(options, provider);
            }

            SessionOptionsSelection selection;
            try
            {
                selection = AppendProviderSpecificSelection(options, request)
                    ?? throw new ArgumentOutOfRangeException(nameof(request), provider, "Unsupported execution provider kind.");
            }
            catch (Exception ex) when (provider is ExecutionProviderKind.CoreMl
                && request.AllowProviderInitFallback
                && ex is not OutOfMemoryException
                && ex is not OperationCanceledException)
            {
                // A failed append may have partially mutated options. Rebuild from clean CPU
                // options so the fallback cannot accidentally execute on an unlabelled EP.
                options.Dispose();
                SessionOptionsSelection cpuSelection = CreateSessionOptionsCore(request with
                {
                    Provider = ExecutionProviderKind.Cpu,
                    AllowProviderInitFallback = false,
                });
                return cpuSelection with
                {
                    FallbackReason = MergeFallbackReasons(
                        $"Core ML provider append failed ({ex.Message}); CPU fallback activated.",
                        cpuSelection.FallbackReason),
                };
            }

            string? policyReason = useCatalogDevicePolicy
                ? BuildDevicePolicyFallbackReason(request.DevicePolicy, devicePolicyApplied)
                : ProviderNames.BuildIneligiblePolicyReason(request.DevicePolicy, provider);
            return selection with { FallbackReason = MergeFallbackReasons(selection.FallbackReason, policyReason) };
        }
        catch
        {
            options.Dispose();
            throw;
        }
    }

    private static SessionOptionsSelection? AppendProviderSpecificSelection(
        SessionOptions options,
        SessionOptionsRequest request) =>
        AppendComputeProviderSelection(options, request)
        ?? AppendCatalogProviderSelection(options, request)
        ?? AppendPlatformProviderSelection(options, request);

    private static SessionOptionsSelection? AppendComputeProviderSelection(
        SessionOptions options,
        SessionOptionsRequest request) =>
        request.Provider switch
        {
            ExecutionProviderKind.DirectMl => CreateDirectMlSelection(options, request),
            ExecutionProviderKind.Dnnl => CreateDnnlSelection(options),
            ExecutionProviderKind.TensorRTRtx => CreateTensorRtRtxSelection(options, request.AdditionalTrtOptions, request.EnableCudaGraph, request.Tuning, request),
            ExecutionProviderKind.Migraphx => CreateMigraphxSelection(options, request),
            _ => null,
        };

    private static SessionOptionsSelection? AppendCatalogProviderSelection(
        SessionOptions options,
        SessionOptionsRequest request) =>
        request.Provider switch
        {
            ExecutionProviderKind.CoreMl => CreateCoreMlSelection(options, request.AllowProviderInitFallback),
            ExecutionProviderKind.OpenVinoCatalog => CreateOpenVinoCatalogSelection(options, request),
            ExecutionProviderKind.Qnn => CreateQnnSelection(options, request),
            ExecutionProviderKind.AmdGpu => CreateAmdGpuSelection(options, request),
            ExecutionProviderKind.VitisAi => CreateVitisAiSelection(options, request),
            _ => null,
        };

    private static SessionOptionsSelection? AppendPlatformProviderSelection(
        SessionOptions options,
        SessionOptionsRequest request) =>
        request.Provider switch
        {
            // AdditionalTrtOptions is a TensorRT-scoped contract (ResidentModelSpec.ProviderOptions
            // promises non-TensorRT providers ignore it); CUDA sessions take only BuildCudaOptions
            // defaults plus the explicit graph opt-in.
            ExecutionProviderKind.Cuda when !OperatingSystem.IsMacOS() => CreateCudaSelection(options),
            ExecutionProviderKind.TensorRt when !OperatingSystem.IsMacOS() => CreateTensorRtSelection(options, request.AdditionalTrtOptions, request.TrtModelPath),
#if LINML
            ExecutionProviderKind.OpenVino when OperatingSystem.IsLinux() => CreateLinuxOpenVinoSelection(options, request),
#endif
            _ => null,
        };

    private static SessionOptionsSelection CreateDirectMlSelection(SessionOptions options, SessionOptionsRequest request)
    {
        if (request.HardwareVendorId.HasValue && request.HardwareDeviceId.HasValue)
        {
            // WindowsDeviceEnumerator assigns GPU DeviceIndex values in DXGI adapter order.
            // Use DirectML's indexed append directly here: the Windows ML runtime can be older
            // than the EP-device catalog API exposed by the managed ORT package.
            if (OperatingSystem.IsWindows())
            {
                string? targetBindingFailure = null;
                bool adapterStillMatches = request.DeviceIndex is int plannedIndex &&
                    request.AdapterLuid is long plannedLuid &&
                    QueryCurrentWindowsAdapterLuid(plannedIndex) == plannedLuid;
                if (adapterStillMatches && request.DeviceIndex is int deviceIndex && deviceIndex >= 0 &&
                    TryAppendDirectMlProviderAtDevice(options, deviceIndex, out targetBindingFailure))
                {
                    return new SessionOptionsSelection(options, ExecutionProviderKind.DirectMl);
                }

                return new SessionOptionsSelection(options, ExecutionProviderKind.Cpu,
                    request.DeviceIndex is null or < 0
                        ? "The planned DirectML adapter has no usable DXGI device index."
                        : request.AdapterLuid is null
                            ? "The planned DirectML adapter has no runtime identity token; refusing an index-only bind."
                            : !adapterStillMatches
                                ? "The planned DirectML adapter no longer matches the current DXGI inventory; refusing to bind a different adapter."
                                : $"Could not bind DirectML to DXGI adapter {request.DeviceIndex}. {targetBindingFailure}");
            }

            if (TryAppendMatchingEpDevice(options, request, ProviderNames.IsDirectMlDeviceCandidate, out string? failure))
                return new SessionOptionsSelection(options, ExecutionProviderKind.DirectMl);

            return new SessionOptionsSelection(options, ExecutionProviderKind.Cpu,
                $"Could not bind DirectML to the planned physical adapter. {failure}");
        }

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
        if (selectedProvider is not ExecutionProviderKind.Dnnl)
        {
            return new SessionOptionsSelection(
                options,
                ExecutionProviderKind.Cpu,
                $"Requested dnnl but AppendExecutionProvider_Dnnl failed: {failureReason ?? "unknown failure"}");
        }

        // Legacy ORT builds do not expose per-session input-device metadata. Disabling CPU
        // fallback makes a successfully-created oneDNN session evidence that unsupported
        // nodes were not silently placed on CPU.
        options.AddSessionConfigEntry("session.disable_cpu_ep_fallback", "1");
        return new SessionOptionsSelection(options, selectedProvider) { CpuFallbackDisabled = true };
    }

    private static SessionOptionsSelection CreateTensorRtRtxSelection(
        SessionOptions options,
        IReadOnlyDictionary<string, string>? additionalTrtOptions,
        bool enableCudaGraph = DefaultEnableCudaGraph,
        InferenceTuningValues? tuning = null,
        SessionOptionsRequest? request = null)
    {
        if (request is { HardwareVendorId: not null, HardwareDeviceId: not null })
        {
            try
            {
                IReadOnlyDictionary<string, string> trtOptions = BuildTensorRtRtxOptionsForTuning(
                    additionalTrtOptions,
                    enableCudaGraph,
                    tuning);
                if (TryAppendMatchingEpDevice(options, request, ProviderNames.IsTensorRtRtxDeviceCandidate, out string? failure, trtOptions))
                {
                    AppendedTensorRtRtxOptions.AddOrUpdate(options, trtOptions);
                    return new SessionOptionsSelection(options, ExecutionProviderKind.TensorRTRtx);
                }

                return new SessionOptionsSelection(options, ExecutionProviderKind.Cpu,
                    $"Could not bind TensorRT RTX to the planned physical adapter. {failure}");
            }
            catch (Exception ex) when (ex is OnnxRuntimeException or InvalidOperationException or DllNotFoundException or EntryPointNotFoundException)
            {
                return new SessionOptionsSelection(options, ExecutionProviderKind.Cpu,
                    $"Could not bind TensorRT RTX to the planned physical adapter. {ex.Message}");
            }
        }

        ExecutionProviderKind selectedProvider =
            AppendTensorRtRtxOrFallbackProvider(options, additionalTrtOptions, enableCudaGraph, tuning);
        return BuildTensorRtFallbackSelection(options, ExecutionProviderKind.TensorRTRtx, selectedProvider);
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

    private static SessionOptionsSelection CreateMigraphxSelection(SessionOptions options, SessionOptionsRequest request)
    {
        if (request.HardwareVendorId.HasValue && request.HardwareDeviceId.HasValue)
        {
            bool appended = TryAppendMatchingEpDevice(
                options,
                request,
                (name, type) => type == ResolveOrtHardwareDeviceType(request.PlannedDeviceKind)
                    && string.Equals(name, "MIGraphXExecutionProvider", StringComparison.OrdinalIgnoreCase),
                out string? failure);
            return appended
                ? new SessionOptionsSelection(options, ExecutionProviderKind.Migraphx)
                : new SessionOptionsSelection(options, ExecutionProviderKind.Cpu,
                    $"Could not bind MIGraphX to the planned physical adapter. {failure}");
        }

        ExecutionProviderKind selectedProvider = MigraphxSessionOptionsExtensions.AppendMigraphxOrFallback(options);
        return new SessionOptionsSelection(options, selectedProvider);
    }

    private static SessionOptionsSelection CreateCoreMlSelection(SessionOptions options, bool allowFallback)
    {
        if (!OperatingSystem.IsMacOS())
            throw new InvalidOperationException("CoreML EP is only available on macOS.");
        options.AppendExecutionProvider_CoreML(GetCoreMlFlags());
        if (!allowFallback)
        {
            options.AddSessionConfigEntry("session.disable_cpu_ep_fallback", "1");
        }

        return new SessionOptionsSelection(options, ExecutionProviderKind.CoreMl)
        {
            CpuFallbackDisabled = !allowFallback,
        };
    }

    // CUDA and classic TensorRT ignore the planned vendor/device pair: ORT lists no EP device for them
    // unless a plugin library is registered (GenAI may register one later), so a lookup would drop to CPU.
    private static SessionOptionsSelection CreateCudaSelection(SessionOptions options)
    {
        using var cudaProviderOptions = new OrtCUDAProviderOptions();
        IReadOnlyDictionary<string, string> resolved = BuildCudaOptions(null);
        cudaProviderOptions.UpdateOptions(new Dictionary<string, string>(resolved, StringComparer.Ordinal));
        options.AppendExecutionProvider_CUDA(cudaProviderOptions);
        return new SessionOptionsSelection(options, ExecutionProviderKind.Cuda);
    }

    internal static int ChooseEpDevice(
        IReadOnlyList<GpuAdapterAddress?> matches,
        GpuAdapterAddress? planned,
        out string? failure)
    {
        failure = null;
        if (matches.Count == 1)
        {
            return 0;
        }

        if (matches.Count == 0)
        {
            failure = "The execution provider did not expose the planned vendor/device pair.";
            return -1;
        }

        // Identical cards report the same vendor and device ids, so only an address may pick one.
        if (planned is null)
        {
            failure = "The execution provider exposes multiple indistinguishable adapters for the planned vendor/device pair.";
            return -1;
        }

        int[] onPlanned = Enumerable.Range(0, matches.Count)
            .Where(index => matches[index] is { } match && planned.IsSameAdapter(match.AdapterLuid, match.PciBusId))
            .ToArray();
        if (onPlanned.Length == 1)
        {
            return onPlanned[0];
        }

        failure = "The execution provider exposes multiple adapters for the planned vendor/device pair, " +
            "and not exactly one of them is at the planned adapter's address.";
        return -1;
    }

    /// <summary>Where the request was planned: the adapter LUID on Windows, the PCI address on Linux.</summary>
    internal static GpuAdapterAddress? PlannedAdapterOf(SessionOptionsRequest request)
    {
        if (request.AdapterLuid is long luid)
        {
            return new GpuAdapterAddress(luid, null);
        }

        return OperatingSystem.IsLinux()
            && Runtime.LinuxPciDeviceScanner.GpuAddressAt(
                new Runtime.PhysicalSysfsReader(),
                request.DeviceIndex,
                request.HardwareVendorId,
                request.HardwareDeviceId) is { } address
                ? new GpuAdapterAddress(null, address)
                : null;
    }

    private static bool TryAppendMatchingEpDevice(
        SessionOptions options,
        SessionOptionsRequest request,
        Func<string, OrtHardwareDeviceType, bool> isCandidate,
        out string? failure,
        IReadOnlyDictionary<string, string>? providerOptions = null)
    {
#if WINDOWS
        WindowsMl.WindowsMlOnnxRuntimeNativeResolver.EnsureInitialized();
#endif
        try
        {
            OrtEpDevice[] matches = OrtEnv.Instance().GetEpDevices()
                .Where(device => isCandidate(device.EpName, device.HardwareDevice.Type)
                    && device.HardwareDevice.VendorId == request.HardwareVendorId
                    && device.HardwareDevice.DeviceId == request.HardwareDeviceId)
                .ToArray();

            int chosen = ChooseEpDevice(
                [.. matches.Select(static device =>
                    GpuAdapterAddress.FromOrtDeviceMetadata(device.HardwareDevice.Metadata.Entries))],
                matches.Length > 1 ? PlannedAdapterOf(request) : null,
                out failure);
            if (chosen < 0)
            {
                return false;
            }

            OrtEpDevice selected = matches[chosen];
            options.AppendExecutionProvider(
                OrtEnv.Instance(),
                [selected],
                providerOptions ?? WinMlCatalog.WinMlCatalogSessionOptionsExtensions.BuildDefaultProviderOptions(
                    selected.EpName, selected.HardwareDevice.Type));
            return true;
        }
        catch (Exception ex) when (ex is OnnxRuntimeException or InvalidOperationException or DllNotFoundException or EntryPointNotFoundException)
        {
            failure = ex.Message;
            return false;
        }
    }

    private static SessionOptionsSelection CreateTensorRtSelection(
        SessionOptions options,
        IReadOnlyDictionary<string, string>? additionalTrtOptions,
        string? trtModelPath = null)
    {
        ExecutionProviderKind selectedProvider = AppendTensorRtOrFallbackProvider(options, additionalTrtOptions, trtModelPath);
        return BuildTensorRtFallbackSelection(options, ExecutionProviderKind.TensorRt, selectedProvider);
    }

#if LINML
    [System.Runtime.Versioning.SupportedOSPlatform("linux")]
    private static SessionOptionsSelection CreateLinuxOpenVinoSelection(SessionOptions options, SessionOptionsRequest request)
    {
        if (request.HardwareVendorId.HasValue && request.HardwareDeviceId.HasValue)
        {
            bool appended = TryAppendMatchingEpDevice(
                options,
                request,
                (name, type) => type == ResolveOrtHardwareDeviceType(request.PlannedDeviceKind)
                    && string.Equals(name, "OpenVINOExecutionProvider", StringComparison.OrdinalIgnoreCase),
                out string? failure);
            return appended
                ? new SessionOptionsSelection(options, ExecutionProviderKind.OpenVino)
                : new SessionOptionsSelection(options, ExecutionProviderKind.Cpu,
                    $"Could not bind OpenVINO to the planned physical adapter. {failure}");
        }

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

    private static SessionOptionsSelection CreateOpenVinoCatalogSelection(SessionOptions options, SessionOptionsRequest request)
    {
        if (request.HardwareVendorId.HasValue && request.HardwareDeviceId.HasValue)
        {
            bool appended = TryAppendMatchingEpDevice(
                options,
                request,
                (name, type) => type == ResolveOrtHardwareDeviceType(request.PlannedDeviceKind)
                    && string.Equals(
                        name,
                        OpenVinoCatalogProviderConstants.OrtExecutionProviderName,
                        StringComparison.OrdinalIgnoreCase),
                out string? failure);
            return appended
                ? new SessionOptionsSelection(options, ExecutionProviderKind.OpenVinoCatalog)
                : new SessionOptionsSelection(options, ExecutionProviderKind.Cpu,
                    $"Could not bind OpenVINO to the planned physical adapter. {failure}");
        }

        ExecutionProviderKind selectedProvider =
            WinMlCatalog.WinMlCatalogSessionOptionsExtensions.AppendOpenVinoCatalogOrFallback(options);
        return new SessionOptionsSelection(options, selectedProvider);
    }

    private static SessionOptionsSelection CreateQnnSelection(SessionOptions options, SessionOptionsRequest request)
    {
        if (request.HardwareVendorId.HasValue && request.HardwareDeviceId.HasValue)
        {
            bool appended = TryAppendMatchingEpDevice(options, request, ProviderNames.IsQnnDeviceCandidate, out string? failure);
            return appended
                ? new SessionOptionsSelection(options, ExecutionProviderKind.Qnn)
                : new SessionOptionsSelection(options, ExecutionProviderKind.Cpu,
                    $"Could not bind QNN to the planned physical adapter. {failure}");
        }

        ExecutionProviderKind selectedProvider =
            WinMlCatalog.WinMlCatalogSessionOptionsExtensions.AppendQnnOrFallback(options);
        return new SessionOptionsSelection(options, selectedProvider);
    }

    private static SessionOptionsSelection CreateAmdGpuSelection(SessionOptions options, SessionOptionsRequest request)
    {
        if (request.HardwareVendorId.HasValue && request.HardwareDeviceId.HasValue)
        {
            bool appended = TryAppendMatchingEpDevice(options, request, ProviderNames.IsAmdGpuDeviceCandidate, out string? failure);
            return appended
                ? new SessionOptionsSelection(options, ExecutionProviderKind.AmdGpu)
                : new SessionOptionsSelection(options, ExecutionProviderKind.Cpu,
                    $"Could not bind AMD GPU provider to the planned physical adapter. {failure}");
        }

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

    private static SessionOptionsSelection CreateVitisAiSelection(SessionOptions options, SessionOptionsRequest request)
    {
        if (request.HardwareVendorId.HasValue && request.HardwareDeviceId.HasValue)
        {
            bool appended = TryAppendMatchingEpDevice(options, request, ProviderNames.IsVitisAiDeviceCandidate, out string? failure);
            return appended
                ? new SessionOptionsSelection(options, ExecutionProviderKind.VitisAi)
                : new SessionOptionsSelection(options, ExecutionProviderKind.Cpu,
                    $"Could not bind Vitis AI to the planned physical adapter. {failure}");
        }

        ExecutionProviderKind selectedProvider =
            WinMlCatalog.WinMlCatalogSessionOptionsExtensions.AppendVitisAiOrFallback(options);
        return new SessionOptionsSelection(options, selectedProvider);
    }

    private static OrtHardwareDeviceType ResolveOrtHardwareDeviceType(DeviceKind? kind) => kind switch
    {
        DeviceKind.Npu => OrtHardwareDeviceType.NPU,
        DeviceKind.Cpu => OrtHardwareDeviceType.CPU,
        _ => OrtHardwareDeviceType.GPU,
    };

    private static CoreMLFlags GetCoreMlFlags() =>
        CoreMlExecutionProviderOptions.ResolveFlags();

    internal static bool TryAppendDirectMlProvider(SessionOptions options, out string? failureReason) =>
        TryAppendProvider(options, AppendDirectMlProvider, out failureReason);

    // Direct DML path — no WinML catalog/WinAppSDK bootstrap required.
    // Used when the catalog path is unavailable (e.g., test processes, headless runners).
    internal static bool TryAppendDirectMlProviderDirect(SessionOptions options, out string? failureReason) =>
        TryAppendProvider(
            options,
            static target =>
            {
                target.AppendExecutionProvider_DML(deviceId: 0);
                RecordDxgiAdapterZero(target);
            },
            out failureReason);

    private static bool TryAppendDirectMlProviderAtDevice(
        SessionOptions options,
        int deviceId,
        out string? failureReason) =>
        TryAppendProvider(options, target => target.AppendExecutionProvider_DML(deviceId), out failureReason);

    private static long? QueryCurrentWindowsAdapterLuid(int deviceIndex)
    {
#if WINDOWS
        return OperatingSystem.IsWindows()
            ? Trackdub.Inference.Onnx.Runtime.WindowsDeviceEnumerator.QueryAdapterLuidByIndex(deviceIndex)
            : null;
#else
        _ = deviceIndex;
        return null;
#endif
    }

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
