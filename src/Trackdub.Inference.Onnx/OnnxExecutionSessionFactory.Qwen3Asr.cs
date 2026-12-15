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
using Trackdub.Inference.Onnx.Qwen3Asr;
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
    /// <summary>The three Qwen3-ASR graphs, in bundle order.</summary>
    internal sealed record QwenAsrModelPaths(
        string Encoder,
        string DecoderInit,
        string DecoderStep);

    /// <summary>Per-role provider plan and resolved state for one Qwen3-ASR pooled create.</summary>
    private sealed record QwenAsrCreate
    {
        public required PooledSessionRequest Request { get; init; }
        public required QwenAsrModelPaths Paths { get; init; }
        public required ExecutionProviderKind EncoderProvider { get; init; }
        public required ExecutionProviderKind DecoderProvider { get; init; }
        public string? GraphFallbackReason { get; init; }
        public BootstrapContext? Bootstrap { get; init; }
        public QwenAsrOptionsSelections? Selections { get; init; }
        public QwenAsrPoolKeys? Keys { get; init; }
    }

    private sealed record QwenAsrOptionsSelections(
        QwenAsrGraphOptions Encoder,
        QwenAsrGraphOptions DecoderInit,
        QwenAsrGraphOptions DecoderStep);

    private sealed record QwenAsrGraphOptions(SessionOptionsSelection Selection, string Fingerprint);

    /// <summary>The three pool keys for a Qwen3-ASR bundle, in bundle order.</summary>
    private sealed record QwenAsrPoolKeys(
        SessionPoolKey Encoder,
        SessionPoolKey DecoderInit,
        SessionPoolKey DecoderStep);

    /// <summary>Per-graph effective placement for the three Qwen3-ASR sessions.</summary>
    private sealed record QwenAsrEffectives(
        ExecutionProviderKind Encoder,
        ExecutionProviderKind DecoderInit,
        ExecutionProviderKind DecoderStep)
    {
        public string SelectedProvider =>
            Encoder == DecoderInit && Encoder == DecoderStep
                ? ProviderNames.FormatProviderLabel(Encoder)
                : "mixed";

        public string DescribePlacement() =>
            $"Qwen3-ASR placement: encoder={ProviderNames.FormatProviderLabel(Encoder)}, " +
            $"decoder-init={ProviderNames.FormatProviderLabel(DecoderInit)}, " +
            $"decoder-step={ProviderNames.FormatProviderLabel(DecoderStep)}.";
    }

    public static async Task<Qwen3AsrSessionLease> CreatePooledQwen3AsrAsync(
        PooledSessionRequest request,
        QwenAsrModelPaths paths)
    {
        ArgumentNullException.ThrowIfNull(request.EngineFamily);

        if (OperatingSystem.IsWindows() && request.Provider == ExecutionProviderKind.TensorRTRtx)
        {
            paths = paths with { Encoder = Qwen3AsrTrtProfiles.ResolveRtxEncoderPath(paths.Encoder) };
        }

        QwenAsrCreate create = ResolveQwenAsrProviders(request, paths);
        create = await PrepareQwenAsrOptionsAsync(create).ConfigureAwait(false);
        using SessionOptions encoderOptions = create.Selections!.Encoder.Selection.Options;
        using SessionOptions decoderInitOptions = create.Selections.DecoderInit.Selection.Options;
        using SessionOptions decoderStepOptions = create.Selections.DecoderStep.Selection.Options;
        create = create with { Keys = await BuildQwenAsrPoolKeysAsync(create).ConfigureAwait(false) };
        return await AcquireQwenAsrBundleAsync(create).ConfigureAwait(false);
    }

    /// <summary>
    /// Per-role TRT eligibility: a contrib-op decoder must not force the (often much larger)
    /// encoder off TensorRT RTX. Encoder is the cold-load hot path (qwen3-asr encoder ~711MB).
    /// </summary>
    private static QwenAsrCreate ResolveQwenAsrProviders(PooledSessionRequest request, QwenAsrModelPaths paths)
    {
        ExecutionProviderKind encoderProvider = DowngradeTrtRtxForUnsupportedGraphs(
            request.Provider, [paths.Encoder], out string? encoderGraphReason);
        ExecutionProviderKind decoderProvider = DowngradeTrtRtxForUnsupportedGraphs(
            request.Provider, [paths.DecoderInit, paths.DecoderStep], out string? decoderGraphReason);
        if (request.RequirePreferredExecutionProvider &&
            (encoderProvider != request.Provider || decoderProvider != request.Provider))
        {
            throw new InvalidOperationException(
                $"Required execution provider '{request.Provider}' cannot run every Qwen3-ASR graph. " +
                MergeFallbackReasons(encoderGraphReason, decoderGraphReason));
        }

        return new QwenAsrCreate
        {
            Request = request,
            Paths = paths,
            EncoderProvider = encoderProvider,
            DecoderProvider = decoderProvider,
            GraphFallbackReason = MergeFallbackReasons(encoderGraphReason, decoderGraphReason),
        };
    }

    /// <summary>Bootstraps under whichever role still targets TRT-RTX, then builds a selection for each graph.</summary>
    private static async Task<QwenAsrCreate> PrepareQwenAsrOptionsAsync(QwenAsrCreate create)
    {
        ExecutionProviderKind bootstrapProvider =
            create.EncoderProvider is ExecutionProviderKind.TensorRTRtx
                || create.DecoderProvider is ExecutionProviderKind.TensorRTRtx
                    ? ExecutionProviderKind.TensorRTRtx
                    : create.EncoderProvider;
        var bootstrapResult = await BootstrapTrackedAsync(
                bootstrapProvider, allowDownloads: true, create.Request.CancellationToken)
            .ConfigureAwait(false);
        WindowsMlExecutionDevicePolicy devicePolicy = await ResolveDevicePolicyAsync(create.Request.CancellationToken, create.Request.HasExplicitProviderPreference)
            .ConfigureAwait(false);
        ExecutionProviderKind encoderProvider = ResolveQwenRoleOptionsProvider(create.EncoderProvider, bootstrapProvider, bootstrapResult);
        ExecutionProviderKind decoderProvider = ResolveQwenRoleOptionsProvider(create.DecoderProvider, bootstrapProvider, bootstrapResult);
        SessionOptionsSelection encoderSelection = CreateSessionOptions(new SessionOptionsRequest(
            encoderProvider,
            devicePolicy,
            create.Request.AdditionalTrtEncoderOptions,
            TrtModelPath: create.Paths.Encoder,
            DeviceIndex: create.Request.DeviceIndex,
            AdapterLuid: create.Request.AdapterLuid,
            PlannedDeviceKind: create.Request.PlannedDeviceKind,
            HardwareVendorId: create.Request.HardwareVendorId,
            HardwareDeviceId: create.Request.HardwareDeviceId,
            HardwareBindingKey: create.Request.HardwareBindingKey));
        SessionOptionsSelection decoderSelection = CreateSessionOptions(new SessionOptionsRequest(
            decoderProvider,
            devicePolicy,
            create.Request.AdditionalTrtDecoderOptions,
            TrtModelPath: create.Paths.DecoderInit,
            DeviceIndex: create.Request.DeviceIndex,
            AdapterLuid: create.Request.AdapterLuid,
            PlannedDeviceKind: create.Request.PlannedDeviceKind,
            HardwareVendorId: create.Request.HardwareVendorId,
            HardwareDeviceId: create.Request.HardwareDeviceId,
            HardwareBindingKey: create.Request.HardwareBindingKey));
        try
        {
            EnsureRequiredProviderSelection(create.Request.Provider, create.Request.RequirePreferredExecutionProvider, encoderSelection);
            EnsureRequiredProviderSelection(create.Request.Provider, create.Request.RequirePreferredExecutionProvider, decoderSelection);
        }
        catch
        {
            encoderSelection.Options.Dispose();
            decoderSelection.Options.Dispose();
            throw;
        }
        return create with
        {
            encoder = ForPath(encoderProvider, create.Paths.Encoder,
                create.Request.AdditionalTrtEncoderOptions ?? Qwen3AsrTrtProfiles.Encoder);
            decoderInit = ForPath(decoderProvider, create.Paths.DecoderInit, DecoderProfile(create.Paths.DecoderInit));
            decoderStep = ForPath(decoderProvider, create.Paths.DecoderStep, DecoderProfile(create.Paths.DecoderStep));
            return create with
            {
                Bootstrap = new BootstrapContext(
                    bootstrapResult, devicePolicy, ProviderNames.FormatProviderLabel(create.Request.Provider)),
                Selections = new QwenAsrOptionsSelections(encoder, decoderInit, decoderStep),
            };
        }
        catch
        {
            decoderStep?.Selection.Options.Dispose();
            decoderInit?.Selection.Options.Dispose();
            encoder?.Selection.Options.Dispose();
            throw;
        }

        IReadOnlyDictionary<string, string> DecoderProfile(string path) =>
            create.Request.AdditionalTrtDecoderOptions ?? (decoderProvider == ExecutionProviderKind.TensorRTRtx
                ? Qwen3AsrTrtProfiles.ResolveRtxDecoder(path)
                : Qwen3AsrTrtProfiles.Decoder);

        QwenAsrGraphOptions ForPath(
            ExecutionProviderKind provider, string path, IReadOnlyDictionary<string, string> profile)
        {
            SessionOptionsSelection selection = CreateSessionOptions(new SessionOptionsRequest(
                provider, devicePolicy, profile, TrtModelPath: path));
            return new QwenAsrGraphOptions(selection, BuildSessionOptionsFingerprintForTuning(
                selection.SelectedProvider, devicePolicy, profile, tuning: selection.Tuning));
        }
    }

    /// <summary>
    /// A role bootstrapped under TRT-RTX resolves its options provider from the bootstrap result;
    /// a role already downgraded keeps its own provider.
    /// </summary>
    private static ExecutionProviderKind ResolveQwenRoleOptionsProvider(
        ExecutionProviderKind roleProvider,
        ExecutionProviderKind bootstrapProvider,
        ExecutionProviders.ExecutionProviderBootstrapResult bootstrapResult) =>
        roleProvider == bootstrapProvider
            ? ResolveSessionOptionsProvider(roleProvider, bootstrapResult.SelectedProvider)
            : roleProvider;

    private static async Task<QwenAsrPoolKeys> BuildQwenAsrPoolKeysAsync(QwenAsrCreate create)
    {
        QwenAsrOptionsSelections selections = create.Selections!;
        WindowsMlExecutionDevicePolicy devicePolicy = create.Bootstrap!.DevicePolicy;
        string encoderFingerprint = BuildDeviceFingerprint(
            selections.Encoder.Fingerprint,
            create.Request.PlannedDeviceKind,
            create.Request.HardwareVendorId,
            create.Request.HardwareDeviceId,
            create.Request.HardwareBindingKey);
        string decoderInitFingerprint = BuildDeviceFingerprint(
            selections.DecoderInit.Fingerprint,
            create.Request.PlannedDeviceKind,
            create.Request.HardwareVendorId,
            create.Request.HardwareDeviceId,
            create.Request.HardwareBindingKey);
        string decoderStepFingerprint = BuildDeviceFingerprint(
            selections.DecoderStep.Fingerprint,
            create.Request.PlannedDeviceKind,
            create.Request.HardwareVendorId,
            create.Request.HardwareDeviceId,
            create.Request.HardwareBindingKey);
        SessionPoolKey[] keys = await SessionPoolKey.CreateManyAsync(
            [
                new SessionPoolKey.PooledKeyRequest(
                    create.Request.EngineFamily, create.Request.ModelId, create.Request.Variant,
                    selections.Encoder.Selection.SelectedProvider, create.Paths.Encoder, create.Request.DeviceIndex, "encoder", encoderFingerprint, create.Request.HardwareBindingKey),
                new SessionPoolKey.PooledKeyRequest(
                    create.Request.EngineFamily, create.Request.ModelId, create.Request.Variant,
                    selections.DecoderInit.Selection.SelectedProvider, create.Paths.DecoderInit, create.Request.DeviceIndex, "decoder-init", decoderInitFingerprint, create.Request.HardwareBindingKey),
                new SessionPoolKey.PooledKeyRequest(
                    create.Request.EngineFamily, create.Request.ModelId, create.Request.Variant,
                    selections.DecoderStep.Selection.SelectedProvider, create.Paths.DecoderStep, create.Request.DeviceIndex, "decoder-step", decoderStepFingerprint, create.Request.HardwareBindingKey),
            ],
            create.Request.CancellationToken).ConfigureAwait(false);
        return new QwenAsrPoolKeys(
            WithOpenVinoResidency(keys[0]),
            WithOpenVinoResidency(keys[1]),
            WithOpenVinoResidency(keys[2]));
    }

    /// <summary>Atomic bundle (audit §3A): never hold the encoder while waiting on decoders.</summary>
    private static async Task<Qwen3AsrSessionLease> AcquireQwenAsrBundleAsync(QwenAsrCreate create)
    {
        PooledSessionRequest request = create.Request;
        InferenceSessionPool pool = request.Pool ?? InferenceSessionPool.Shared;
        WindowsMlExecutionDevicePolicy devicePolicy = create.Bootstrap!.DevicePolicy;
        QwenAsrOptionsSelections selections = create.Selections!;
        QwenAsrPoolKeys keys = create.Keys!;

        SessionLeaseBundle bundle = await pool.GetLeaseBundleAsync(
            [
                BuildGraphLeaseRequest(
                    new GraphLeaseSpec(keys.Encoder, create.Paths.Encoder, selections.Encoder.Selection),
                    devicePolicy,
                    request.SessionFactory),
                BuildGraphLeaseRequest(
                    new GraphLeaseSpec(keys.DecoderInit, create.Paths.DecoderInit, selections.DecoderInit.Selection),
                    devicePolicy,
                    request.SessionFactory),
                BuildGraphLeaseRequest(
                    new GraphLeaseSpec(keys.DecoderStep, create.Paths.DecoderStep, selections.DecoderStep.Selection),
                    devicePolicy,
                    request.SessionFactory),
            ],
            request.CancellationToken).ConfigureAwait(false);

        try
        {
            return BuildQwenAsrLease(create, bundle);
        }
        catch
        {
            bundle.Dispose();
            throw;
        }
    }

    private static Qwen3AsrSessionLease BuildQwenAsrLease(QwenAsrCreate create, SessionLeaseBundle bundle)
    {
        SessionLease encoderPoolLease = bundle.LeaseAt(0);
        SessionLease decoderInitPoolLease = bundle.LeaseAt(1);
        SessionLease decoderStepPoolLease = bundle.LeaseAt(2);
        WindowsMlExecutionDevicePolicy devicePolicy = create.Bootstrap!.DevicePolicy;
        QwenAsrOptionsSelections selections = create.Selections!;

        QwenAsrEffectives effectives = new(
            ResolveEffectiveProvider(encoderPoolLease.Session, selections.Encoder.Selection, devicePolicy),
            ResolveEffectiveProvider(decoderInitPoolLease.Session, selections.DecoderInit.Selection, devicePolicy),
            ResolveEffectiveProvider(decoderStepPoolLease.Session, selections.DecoderStep.Selection, devicePolicy));
        string? bootstrapDetail = FormatBootstrapDetail(
            create.Bootstrap!.Bootstrap.Detail,
            BuildQwenAsrFallbackReasons(create, selections, effectives));
        if (effectives.SelectedProvider == "mixed")
        {
            bootstrapDetail = $"{bootstrapDetail} {effectives.DescribePlacement()}".TrimStart();
        }

        TrackLeasedSession(encoderPoolLease, effectives.Encoder);
        TrackLeasedSession(decoderInitPoolLease, effectives.DecoderInit);
        TrackLeasedSession(decoderStepPoolLease, effectives.DecoderStep);
        return new Qwen3AsrSessionLease(
            encoderPoolLease.Session,
            decoderInitPoolLease.Session,
            decoderStepPoolLease.Session,
            create.Bootstrap!.RequestedProviderLabel,
            effectives.SelectedProvider,
            bootstrapDetail)
        {
            PoolBundle = bundle,
            EncoderPoolLease = encoderPoolLease,
            DecoderInitPoolLease = decoderInitPoolLease,
            DecoderStepPoolLease = decoderStepPoolLease,
        };
    }

    private static string? BuildQwenAsrFallbackReasons(
        QwenAsrCreate create,
        QwenAsrOptionsSelections selections,
        QwenAsrEffectives effectives)
    {
        string?[] reasons =
        [
            create.GraphFallbackReason,
            ForGraph("Encoder", effectives.Encoder, selections.Encoder),
            ForGraph("Decoder prefill", effectives.DecoderInit, selections.DecoderInit),
            ForGraph("Decoder step", effectives.DecoderStep, selections.DecoderStep),
        ];
        string detail = string.Join(' ', reasons.OfType<string>());
        return detail.Length == 0 ? null : detail;

        string? ForGraph(string role, ExecutionProviderKind provider, QwenAsrGraphOptions graph) =>
            BuildSessionOptionsFallbackReason(create.Request.Provider, provider, graph.Selection) is { } reason
                ? $"{role}: {reason}"
                : null;
    }
}
