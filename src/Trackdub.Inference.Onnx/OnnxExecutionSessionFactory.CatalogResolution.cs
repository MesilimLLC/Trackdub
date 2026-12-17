using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Runtime.InteropServices;
using Microsoft.Extensions.Logging;
using Trackdub.Contracts;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Contracts.Benchmarking;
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
    private static readonly IReadOnlyDictionary<ExecutionProviderKind, int> WildcardCatalogEpRank =
        new Dictionary<ExecutionProviderKind, int>
        {
            [ExecutionProviderKind.TensorRTRtx] = 0,
            [ExecutionProviderKind.Migraphx] = 1,
            [ExecutionProviderKind.VitisAi] = 4,
            [ExecutionProviderKind.DirectMl] = 5,
            [ExecutionProviderKind.Cpu] = 10,
        };

    private static readonly IReadOnlyDictionary<(ExecutionProviderKind Provider, OrtHardwareDeviceType DeviceType), int> DeviceCatalogEpRank =
        new Dictionary<(ExecutionProviderKind Provider, OrtHardwareDeviceType DeviceType), int>
        {
            [(ExecutionProviderKind.AmdGpu, OrtHardwareDeviceType.GPU)] = 1,
            [(ExecutionProviderKind.Qnn, OrtHardwareDeviceType.NPU)] = 2,
            [(ExecutionProviderKind.OpenVinoCatalog, OrtHardwareDeviceType.NPU)] = 3,
            [(ExecutionProviderKind.Qnn, OrtHardwareDeviceType.GPU)] = 6,
            [(ExecutionProviderKind.OpenVinoCatalog, OrtHardwareDeviceType.GPU)] = 7,
            [(ExecutionProviderKind.OpenVinoCatalog, OrtHardwareDeviceType.CPU)] = 8,
            [(ExecutionProviderKind.Dnnl, OrtHardwareDeviceType.CPU)] = 9,
        };

    // Names that map to a provider without inspecting the device type. TensorRT RTX, DNNL, and
    // DirectML are intentionally absent: TryMapDeviceCandidateCatalogEpName maps them with
    // hardware-type awareness (and the DNNL spelling aliases), so adding them here would let a
    // direct reader bypass that check and claim a GPU placement for a non-GPU device.
    private static readonly IReadOnlyDictionary<string, ExecutionProviderKind> ExactCatalogEpNames =
        new Dictionary<string, ExecutionProviderKind>(StringComparer.OrdinalIgnoreCase)
        {
            [MigraphxProviderConstants.OrtExecutionProviderName] = ExecutionProviderKind.Migraphx,
            [OpenVinoCatalogProviderConstants.OrtExecutionProviderName] = ExecutionProviderKind.OpenVinoCatalog,
            [QnnProviderConstants.OrtExecutionProviderName] = ExecutionProviderKind.Qnn,
            [AmdGpuProviderConstants.OrtExecutionProviderName] = ExecutionProviderKind.AmdGpu,
            [VitisAiProviderConstants.OrtExecutionProviderName] = ExecutionProviderKind.VitisAi,
            ["CPUExecutionProvider"] = ExecutionProviderKind.Cpu,
        };

    internal static ExecutionProviderKind ResolveCatalogEffectiveProviderFromSession(InferenceSession session) =>
        ResolveBestCatalogProvider(GetEpDevicesForInputs(session));

    /// <summary>Where ORT placed this graph; a catalog EP that placed no mapped nodes reports CPU.</summary>
    private static ExecutionProviderKind ResolveEffectiveProvider(
        InferenceSession session,
        SessionOptionsSelection selection,
        WindowsMlExecutionDevicePolicy devicePolicy) =>
        ResolveEffectiveProviderSelectionFromSession(
            session,
            selection,
            ProviderNames.ShouldUseCatalogDevicePolicy(devicePolicy, selection.SelectedProvider)).Provider;

    internal static EffectiveProviderResolution ResolveEffectiveProviderSelectionFromSession(
        InferenceSession session,
        SessionOptionsSelection selection,
        bool usedCatalogDevicePolicy,
        bool requireExplicitProvider = false,
        string? modelPath = null)
    {
        if (selection.SelectedProvider is ExecutionProviderKind.Dnnl)
        {
            ExecutionProviderKind effective = ResolveDnnlEffectiveProviderFromSession(
                session,
                selection,
                requireExplicitProvider,
                modelPath);
            return new(effective, effective == ExecutionProviderKind.Cpu
                ? "oneDNN placement was not confirmed by ORT input-device metadata or the oneDNN node-placement smoke; reporting CPU conservatively."
                : null);
        }

        return ResolveEffectiveProviderSelectionFromSession(
            session,
            selection.SelectedProvider,
            usedCatalogDevicePolicy,
            selection.CpuFallbackDisabled);
    }

    internal static ExecutionProviderKind ResolveEffectiveProviderKindFromSession(
        InferenceSession session,
        ExecutionProviderKind optionsSelectedProvider,
        bool usedCatalogDevicePolicy,
        bool cpuFallbackDisabled = false) =>
        ResolveEffectiveProviderSelectionFromSession(
            session,
            optionsSelectedProvider,
            usedCatalogDevicePolicy,
            cpuFallbackDisabled).Provider;

    internal static EffectiveProviderResolution ResolveEffectiveProviderSelectionFromSession(
        InferenceSession session,
        ExecutionProviderKind optionsSelectedProvider,
        bool usedCatalogDevicePolicy,
        bool cpuFallbackDisabled = false,
        bool requireExplicitProvider = false,
        string? modelPath = null)
    {
        // DNNL can append successfully while ORT places unsupported graph nodes on CPU.
        if (optionsSelectedProvider is ExecutionProviderKind.Dnnl)
        {
            ExecutionProviderKind effective = ResolveDnnlEffectiveProviderFromSession(
                session,
                cpuFallbackDisabled,
                requireExplicitProvider,
                modelPath);
            return new(effective, effective == ExecutionProviderKind.Cpu
                ? "oneDNN placement was not confirmed by ORT input-device metadata or the oneDNN node-placement smoke; reporting CPU conservatively."
                : null);
        }

        // Native ORT CUDA / classic TensorRT are not WinML catalog EP names.
        if (optionsSelectedProvider is ExecutionProviderKind.Cuda or ExecutionProviderKind.TensorRt)
        {
            return new EffectiveProviderResolution(optionsSelectedProvider, null);
        }

        // Linux OpenVINO uses the same EP name as the Windows ML catalog registration.
        if (optionsSelectedProvider is ExecutionProviderKind.OpenVino)
        {
            EffectiveProviderResolution openVinoResolution = ResolveCatalogEffectiveProviderSelection(GetEpDevicesForInputs(session));
            return openVinoResolution.Provider is ExecutionProviderKind.OpenVinoCatalog
                ? openVinoResolution with { Provider = ExecutionProviderKind.OpenVino }
                : openVinoResolution with { Provider = ExecutionProviderKind.Cpu };
        }

        if (optionsSelectedProvider is ExecutionProviderKind.AmdGpu)
        {
            bool assignedGpu = GetEpDevicesForInputs(session).Any(IsAmdGpuInputPlacement);
            return assignedGpu
                ? new(ExecutionProviderKind.AmdGpu, null)
                : new(ExecutionProviderKind.Cpu, "No AMDGPU graph input placement was reported.");
        }

        // Probe catalog placement so CPU-only and unreported placement are labeled conservatively.
        if (usedCatalogDevicePolicy)
        {
            return ResolveCatalogEffectiveProviderSelection(GetEpDevicesForInputs(session));
        }

        if (ShouldProbeEffectiveEpDevices(optionsSelectedProvider))
        {
            return new EffectiveProviderResolution(ResolveCatalogEffectiveProviderFromSession(session), null);
        }

        return new EffectiveProviderResolution(optionsSelectedProvider, null);
    }

    private static bool IsAmdGpuInputPlacement(OrtEpDevice? device) =>
        device is not null && WinMlCatalog.AmdGpuOrtDevice.Matches(device.EpName, device.HardwareDevice.Type);

    internal static EffectiveProviderResolution ResolveCatalogEffectiveProviderSelection(
        IReadOnlyList<OrtEpDevice> devices)
    {
        if (!devices.Any(device => TryMapCatalogEpNameToExecutionProviderKind(device.EpName, out _)))
        {
            return new EffectiveProviderResolution(
                ExecutionProviderKind.Cpu,
                "Session placement could not be established; reporting CPU conservatively.");
        }

        return new EffectiveProviderResolution(ResolveBestCatalogProvider(devices), null);
    }

    internal readonly record struct EffectiveProviderResolution(
        ExecutionProviderKind Provider,
        string? FallbackReason);

    private static bool ShouldProbeEffectiveEpDevices(ExecutionProviderKind optionsSelectedProvider) =>
        optionsSelectedProvider is ExecutionProviderKind.TensorRTRtx
            or ExecutionProviderKind.DirectMl
            or ExecutionProviderKind.Migraphx
            or ExecutionProviderKind.Qnn
            or ExecutionProviderKind.OpenVinoCatalog
            or ExecutionProviderKind.VitisAi;

    private static ExecutionProviderKind ResolveDnnlEffectiveProviderFromSession(
        InferenceSession session,
        bool cpuFallbackDisabled) =>
        ResolveDnnlPlacement(
            ReadDnnlInputDeviceEpNames(session),
            DnnlReadinessProbe.IsNodePlacementVerified,
            cpuFallbackDisabled);

    private static ExecutionProviderKind ResolveDnnlEffectiveProviderFromSession(
        InferenceSession session,
        SessionOptionsSelection selection,
        bool requireExplicitProvider,
        string? modelPath)
    {
        if (requireExplicitProvider && !selection.CpuFallbackDisabled)
        {
            return ResolveRequiredDnnlPlacement(session, modelPath);
        }

        return ResolveDnnlPlacement(
            ReadDnnlInputDeviceEpNames(session),
            DnnlReadinessProbe.IsNodePlacementVerified,
            selection);
    }

    private static ExecutionProviderKind ResolveDnnlEffectiveProviderFromSession(
        InferenceSession session,
        bool cpuFallbackDisabled,
        bool requireExplicitProvider,
        string? modelPath)
    {
        if (requireExplicitProvider && !cpuFallbackDisabled)
        {
            return ResolveRequiredDnnlPlacement(session, modelPath);
        }

        return ResolveDnnlPlacement(
            ReadDnnlInputDeviceEpNames(session),
            DnnlReadinessProbe.IsNodePlacementVerified,
            cpuFallbackDisabled);
    }

    private static ExecutionProviderKind ResolveRequiredDnnlPlacement(
        InferenceSession session,
        string? modelPath)
    {
        IReadOnlyList<string?>? inputDevices = ReadDnnlInputDeviceEpNames(session);
        if (inputDevices is not null
            && inputDevices.Any(static name => name is null)
            && !inputDevices.Any(DnnlOrtProbe.IsDnnlExecutionProviderName))
        {
            // Partially unnamed metadata is not proof of CPU placement; treat it as unavailable
            // so the process probe and per-model check decide instead.
            inputDevices = null;
        }

        if (inputDevices is not null)
        {
            if (inputDevices.Count == 0)
            {
                return ExecutionProviderKind.Cpu;
            }

            return inputDevices.Any(DnnlOrtProbe.IsDnnlExecutionProviderName)
                ? ExecutionProviderKind.Dnnl
                : ExecutionProviderKind.Cpu;
        }

        // Metadata is unavailable for this build/graph. The process-wide probe proves the
        // provider works; the target model must additionally be loadable with CPU fallback
        // disabled before a required DNNL load can claim it.
        return !string.IsNullOrWhiteSpace(modelPath)
            && DnnlReadinessProbe.IsNodePlacementVerified()
            && DnnlReadinessProbe.IsModelNodePlacementVerified(modelPath)
            ? ExecutionProviderKind.Dnnl
            : ExecutionProviderKind.Cpu;
    }

    /// <summary>
    /// EP names ORT reports for the graph inputs. Null means this build exposes no usable input-device
    /// metadata (the call failed or returned nothing; entries that are all null are treated the same by
    /// <see cref="ResolveDnnlPlacement"/>). A graph with no inputs
    /// returns an empty list: it has no per-graph placement evidence, so another graph's process-wide
    /// smoke must not label it oneDNN.
    /// </summary>
    private static IReadOnlyList<string?>? ReadDnnlInputDeviceEpNames(InferenceSession session)
    {
        try
        {
            if (session.InputMetadata.Count == 0)
            {
                return [];
            }

            IReadOnlyList<OrtEpDevice> devices = session.GetEpDeviceForInputs();
            return devices.Count == 0 ? null : devices.Select(static device => device?.EpName).ToList();
        }
        catch (OnnxRuntimeException)
        {
            return null;
        }
    }

    /// <summary>
    /// Reported metadata is authoritative: a graph whose inputs are placed on non-oneDNN devices is
    /// CPU. Legacy oneDNN builds report no input-device metadata at all, so absence is not evidence
    /// of CPU placement; a session with CPU fallback disabled can use the process-wide MatMul smoke
    /// to confirm that oneDNN itself executes nodes before it reports that provider.
    /// </summary>
    internal static ExecutionProviderKind ResolveDnnlPlacement(
        IReadOnlyList<string?>? inputDeviceEpNames,
        Func<bool> isProviderNodePlacementVerified,
        bool cpuFallbackDisabled = false)
    {
        ArgumentNullException.ThrowIfNull(isProviderNodePlacementVerified);
        if (inputDeviceEpNames is null || (inputDeviceEpNames.Count > 0 && inputDeviceEpNames.All(static name => name is null)))
        {
            return cpuFallbackDisabled && isProviderNodePlacementVerified()
                ? ExecutionProviderKind.Dnnl
                : ExecutionProviderKind.Cpu;
        }

        return inputDeviceEpNames.Any(DnnlOrtProbe.IsDnnlExecutionProviderName)
            ? ExecutionProviderKind.Dnnl
            : ExecutionProviderKind.Cpu;
    }

    internal static ExecutionProviderKind ResolveDnnlPlacement(
        IReadOnlyList<string?>? inputDeviceEpNames,
        Func<bool> isProviderNodePlacementVerified,
        SessionOptionsSelection selection) =>
        ResolveDnnlPlacement(inputDeviceEpNames, isProviderNodePlacementVerified, selection.CpuFallbackDisabled);

    private static string? BuildEpFallbackReason(ExecutionProviderKind requestedProvider, ExecutionProviderKind effectiveProvider) =>
        effectiveProvider != requestedProvider
            ? $"Requested {ProviderNames.FormatProviderLabel(requestedProvider)} but effective {ProviderNames.FormatProviderLabel(effectiveProvider)}."
            : null;

    private static string? BuildSessionOptionsFallbackReason(
        ExecutionProviderKind requestedProvider,
        ExecutionProviderKind effectiveProvider,
        SessionOptionsSelection sessionOptionsSelection,
        string? providerResolutionFallbackReason = null) =>
        MergeFallbackReasons(
            MergeFallbackReasons(
                sessionOptionsSelection.FallbackReason,
                BuildEpFallbackReason(requestedProvider, effectiveProvider)),
            providerResolutionFallbackReason);

    private static IReadOnlyList<OrtEpDevice> GetEpDevicesForInputs(InferenceSession session)
    {
        try
        {
            return session.GetEpDeviceForInputs();
        }
        catch (OnnxRuntimeException)
        {
            return [];
        }
    }

    private static ExecutionProviderKind ResolveBestCatalogProvider(IReadOnlyList<OrtEpDevice> devices)
    {
        ExecutionProviderKind? bestProvider = null;
        int bestRank = int.MaxValue;
        foreach (OrtEpDevice device in devices)
        {
            (ExecutionProviderKind provider, int rank) = RankCatalogDevice(device, devices.Count);
            if (rank >= bestRank)
            {
                continue;
            }

            bestRank = rank;
            bestProvider = provider;
        }

        return bestProvider ?? ExecutionProviderKind.Cpu;
    }

    private static (ExecutionProviderKind Provider, int Rank) RankCatalogDevice(OrtEpDevice device, int deviceCount)
    {
        if (!TryMapCatalogEpNameToExecutionProviderKind(device.EpName, out ExecutionProviderKind provider))
        {
            ReportUnmappedCatalogEpName(device.EpName, CatalogEpNameSource.GetEpDeviceForInputs, deviceCount);
            return (ExecutionProviderKind.Cpu, int.MaxValue);
        }

        if (provider is ExecutionProviderKind.AmdGpu &&
            !WinMlCatalog.AmdGpuOrtDevice.Matches(device.EpName, device.HardwareDevice.Type))
        {
            return (ExecutionProviderKind.Cpu, int.MaxValue);
        }

        return (provider, GetCatalogEpHonestyRank(provider, device.HardwareDevice.Type));
    }

    internal static bool TryMapCatalogEpNameToExecutionProviderKind(
        string epName,
        out ExecutionProviderKind executionProviderKind)
    {
        if (TryMapDeviceCandidateCatalogEpName(epName, out executionProviderKind))
        {
            return true;
        }

        return ExactCatalogEpNames.TryGetValue(epName, out executionProviderKind);
    }

    private static bool TryMapDeviceCandidateCatalogEpName(
        string epName,
        out ExecutionProviderKind executionProviderKind)
    {
        if (ProviderNames.IsTensorRtRtxDeviceCandidate(epName, OrtHardwareDeviceType.GPU))
        {
            executionProviderKind = ExecutionProviderKind.TensorRTRtx;
            return true;
        }

        if (ProviderNames.IsDnnlExecutionProviderName(epName))
        {
            executionProviderKind = ExecutionProviderKind.Dnnl;
            return true;
        }

        if (ProviderNames.IsDirectMlDeviceCandidate(epName, OrtHardwareDeviceType.GPU))
        {
            executionProviderKind = ExecutionProviderKind.DirectMl;
            return true;
        }

        executionProviderKind = default;
        return false;
    }

    internal enum CatalogEpNameSource
    {
        GetEpDeviceForInputs,
        GetEpDevices
    }

    internal static void ReportUnmappedCatalogEpName(
        string epName,
        CatalogEpNameSource source,
        int deviceCount)
    {
        if (string.IsNullOrWhiteSpace(epName))
        {
            return;
        }

        if (!WarnedUnmappedCatalogEpNames.TryAdd(epName, 0))
        {
            return;
        }

        _logger?.LogWarning(
            "Unmapped Windows ML catalog EP name '{EpName}' encountered ({Source}, deviceCount={DeviceCount}); treating as CPU only for honesty resolution. Add a mapping in TryMapCatalogEpNameToExecutionProviderKind if this EP is supported. See docs/internal/windows-ml-phase-5-catalog-eps.md.",
            epName,
            source,
            deviceCount);
    }

    private static int GetCatalogEpHonestyRank(ExecutionProviderKind provider, OrtHardwareDeviceType deviceType)
    {
        if (DeviceCatalogEpRank.TryGetValue((provider, deviceType), out int rank))
        {
            return rank;
        }

        return WildcardCatalogEpRank.GetValueOrDefault(provider, 11);
    }
}
