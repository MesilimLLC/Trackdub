using Microsoft.ML.OnnxRuntimeGenAI;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Onnx.Runtime;
using Trackdub.Inference.Onnx.ExecutionProviders;
using Trackdub.Inference.Onnx.Qwen3Asr;
using Trackdub.Inference.Onnx.NemotronAsr;
using Trackdub.Inference.Onnx.OpusMt;
using Trackdub.Inference.Onnx.ParakeetTdt;
using Trackdub.Inference.Onnx.CosyVoice;
using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Onnx.SortFormer;
using Trackdub.Inference.Onnx.Spleeter;
using Trackdub.Inference.Onnx.Whisper;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Contracts.Benchmarking;
using Trackdub.Contracts.Diagnostics;
using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Onnx.Runtime.Planning;

public sealed partial class OnnxExecutionProviderSmokeTester : IExecutionProviderSmokeTester
{
    private async Task SmokeTestAsrAsync(
        ExecutionProviderSmokeTestRequest request,
        CancellationToken cancellationToken)
    {
        string engineFamily = request.EngineFamily?.Trim() ?? string.Empty;
        if (engineFamily.Equals("qwen3-asr", StringComparison.OrdinalIgnoreCase))
        {
            // Pool key: production Qwen3 omits modelId/variant; keep smoke identical so the
            // session proven here is the one the ASR stage reuses.
            await SmokeTestQwen3AsrAsync(request, cancellationToken).ConfigureAwait(false);
            return;
        }

        if (engineFamily.Equals("nemotron-asr", StringComparison.OrdinalIgnoreCase))
        {
            await SmokeTestNemotronAsrAsync(request, cancellationToken).ConfigureAwait(false);
            return;
        }

        if (engineFamily.Equals(ParakeetTdtOnnxAudioTranscriptionEngine.EngineFamilyName, StringComparison.OrdinalIgnoreCase))
        {
            await SmokeTestParakeetTdtAsync(request, cancellationToken).ConfigureAwait(false);
            return;
        }

        if (engineFamily.Equals("whisper-onnx", StringComparison.OrdinalIgnoreCase))
        {
            await SmokeTestWhisperAsync(request, cancellationToken).ConfigureAwait(false);
            return;
        }

        if (UsesOrtGenAiModelLoad(engineFamily))
        {
            await SmokeTestGenAiLoadAsync(request, cancellationToken)
                .ConfigureAwait(false);
            return;
        }

        await SmokeTestGenericSessionAsync(request, cancellationToken)
            .ConfigureAwait(false);
    }

    private static async Task SmokeTestQwen3AsrAsync(
        ExecutionProviderSmokeTestRequest request,
        CancellationToken cancellationToken)
    {
        string encoderModelPath = request.EntryPath;
        ExecutionProviderKind provider = request.ExecutionProvider;
        string root = Path.GetDirectoryName(encoderModelPath)
            ?? throw new InvalidOperationException("Qwen3-ASR smoke test could not resolve model root.");
        string decoderInitPath = Path.Join(root, "decoder_init.onnx");
        string decoderStepPath = Path.Join(root, "decoder_step.onnx");
        using OnnxExecutionSessionFactory.Qwen3AsrSessionLease sessionLease = await OnnxExecutionSessionFactory
            .CreatePooledQwen3AsrAsync(new OnnxExecutionSessionFactory.PooledSessionRequest { EngineFamily = "qwen3-asr", Provider = provider, DeviceIndex = request.DeviceIndex, PlannedDeviceKind = request.PlannedDeviceKind, HardwareVendorId = request.HardwareVendorId, HardwareDeviceId = request.HardwareDeviceId, HardwareBindingKey = request.HardwareBindingKey, AdapterLuid = request.AdapterLuid, RequirePreferredExecutionProvider = request.RequirePreferredExecutionProvider, HasExplicitProviderPreference = request.HasExplicitProviderPreference, CancellationToken = cancellationToken, ModelId = request.ModelId, Variant = request.Variant, AdditionalTrtEncoderOptions = Qwen3AsrTrtProfiles.Encoder, AdditionalTrtDecoderOptions = Qwen3AsrTrtProfiles.Decoder }, new OnnxExecutionSessionFactory.QwenAsrModelPaths(encoderModelPath, decoderInitPath, decoderStepPath))
            .ConfigureAwait(false);
        EnsureSelectedProviderMatchesRequested(
            provider, sessionLease.SelectedProvider, request.AllowPolicyProviderSelection, sessionLease.BootstrapDetail);

        using var encoderInputs = new InputSet([
            NamedOnnxValue.CreateFromTensor("mel", new DenseTensor<float>(new float[128], [1, 128, 1]))
        ]);
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> encoderResults =
            sessionLease.EncoderSession.RunWithRetry(encoderInputs.Values, maxAttempts: 1, cancellationToken: cancellationToken, provider: provider);
        Tensor<float> audioFeatures = encoderResults.First().AsTensor<float>();
        Qwen3AsrGreedyDecoder.RunSmokeInitAndStep(sessionLease, audioFeatures, provider, cancellationToken);
    }

    private static async Task SmokeTestNemotronAsrAsync(
        ExecutionProviderSmokeTestRequest request,
        CancellationToken cancellationToken)
    {
        string encoderModelPath = request.EntryPath;
        if (NemotronAsrDinRunner.IsDinExportEntry(encoderModelPath))
        {
            // DIN Deploy bundle (encoder_step + predict_step, no decoder_joint.onnx):
            // the FP32 probe below would throw before creating any session.
            await SmokeTestNemotronDinAsrAsync(request, cancellationToken).ConfigureAwait(false);
            return;
        }

        string decoderJointPath = ResolveNemotronDecoderJointPath(encoderModelPath);
        NemotronAsrEncoderTrtProfiles.SessionOptions sessionOptions =
            NemotronAsrEncoderTrtProfiles.BuildRuntimeOptions(encoderModelPath, decoderJointPath);
        // modelId/variant must match NemotronAsrOnnxAudioTranscriptionEngine or the stage
        // misses this pooled session and pays cold load again.
        using OnnxExecutionSessionFactory.NemotronAsrSessionLease sessionLease = await OnnxExecutionSessionFactory
            .CreatePooledNemotronAsrAsync(new OnnxExecutionSessionFactory.PooledSessionRequest { EngineFamily = "nemotron-asr", Provider = request.ExecutionProvider, DeviceIndex = request.DeviceIndex, PlannedDeviceKind = request.PlannedDeviceKind, HardwareVendorId = request.HardwareVendorId, HardwareDeviceId = request.HardwareDeviceId, HardwareBindingKey = request.HardwareBindingKey, AdapterLuid = request.AdapterLuid, RequirePreferredExecutionProvider = request.RequirePreferredExecutionProvider, HasExplicitProviderPreference = request.HasExplicitProviderPreference, CancellationToken = cancellationToken, ModelId = request.ModelId, Variant = request.Variant, AdditionalTrtEncoderOptions = sessionOptions.Encoder, AdditionalTrtDecoderOptions = sessionOptions.Decoder }, new OnnxExecutionSessionFactory.DualModelPaths { Encoder = encoderModelPath, Decoder = decoderJointPath })
            .ConfigureAwait(false);
        EnsureSelectedProviderMatchesRequested(request.ExecutionProvider, sessionLease.SelectedProvider, request.AllowPolicyProviderSelection);

        using var encoderInputs = CreateNemotronEncoderInputs(sessionLease.EncoderSession.InputMetadata);
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> encoderResults =
            sessionLease.EncoderSession.RunWithRetry(encoderInputs.Values, maxAttempts: 1, cancellationToken: cancellationToken, provider: request.ExecutionProvider);
        Tensor<float> encoded = encoderResults.Single(static result => result.Name == "encoded").AsTensor<float>();
        using var decoderInputs = CreateNemotronDecoderInputs(sessionLease.DecoderJointSession.InputMetadata, encoded);
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> _ = sessionLease.DecoderJointSession.RunWithRetry(decoderInputs.Values, maxAttempts: 1, cancellationToken: cancellationToken, provider: request.ExecutionProvider);
    }

    private static async Task SmokeTestNemotronDinAsrAsync(
        ExecutionProviderSmokeTestRequest request,
        CancellationToken cancellationToken)
    {
        string encoderStepPath = request.EntryPath;
        string root = Path.GetDirectoryName(encoderStepPath)
            ?? throw new InvalidOperationException("Nemotron DIN ASR smoke test could not resolve model root.");
        NemotronAsrDinRunner.DinMetadata meta =
            NemotronAsrDinRunner.LoadMetadata(Path.Join(root, "metadata.json"));

        // Mirror NemotronAsrDinRunner.TranscribeAsync lease keys (preprocessor CPU,
        // encoder_step/predict_step on the requested provider with TRT-RTX profiles)
        // so the sessions proven here are the ones the ASR stage reuses.
        OnnxExecutionSessionFactory.PooledSessionRequest BuildRequest(string? profile) =>
            new()
            {
                EngineFamily = NemotronAsrOnnxAudioTranscriptionEngine.EngineFamilyName,
                ModelId = request.ModelId,
                Variant = request.Variant,
                Provider = profile is null ? ExecutionProviderKind.Cpu : request.ExecutionProvider,
                DeviceIndex = profile is null ? null : request.DeviceIndex,
                AdapterLuid = profile is null ? null : request.AdapterLuid,
                PlannedDeviceKind = profile is null ? null : request.PlannedDeviceKind,
                HardwareVendorId = profile is null ? null : request.HardwareVendorId,
                HardwareDeviceId = profile is null ? null : request.HardwareDeviceId,
                HardwareBindingKey = profile is null ? null : request.HardwareBindingKey,
                RequirePreferredExecutionProvider = profile is not null && request.RequirePreferredExecutionProvider,
                HasExplicitProviderPreference = profile is not null && request.HasExplicitProviderPreference,
                AllowTrtInitFallback = profile is not null && !request.RequirePreferredExecutionProvider && request.ExecutionProvider != ExecutionProviderKind.TensorRTRtx,
                CancellationToken = cancellationToken,
                AdditionalTrtOptions = profile is not null && request.ExecutionProvider == ExecutionProviderKind.TensorRTRtx
                    ? new Dictionary<string, string>
                    {
                        ["enable_cuda_graph"] = "1",
                        ["nv_profile_min_shapes"] = profile,
                        ["nv_profile_opt_shapes"] = profile,
                        ["nv_profile_max_shapes"] = profile,
                    }
                    : null,
            };

        using OnnxExecutionSessionFactory.SingleSessionLease preLease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(BuildRequest(null), Path.Join(root, "preprocessor.onnx"))
            .ConfigureAwait(false);
        EnsureSelectedProviderMatchesRequested(ExecutionProviderKind.Cpu, preLease.SelectedProvider);

        using OnnxExecutionSessionFactory.SingleSessionLease encLease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(BuildRequest(NemotronAsrDinRunner.BuildEncoderProfile(meta)), encoderStepPath)
            .ConfigureAwait(false);
        EnsureSelectedProviderMatchesRequested(request.ExecutionProvider, encLease.SelectedProvider, request.AllowPolicyProviderSelection, encLease.BootstrapDetail);

        using OnnxExecutionSessionFactory.SingleSessionLease predLease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(BuildRequest(NemotronAsrDinRunner.BuildPredictorProfile(meta)), Path.Join(root, "predict_step.onnx"))
            .ConfigureAwait(false);
        EnsureSelectedProviderMatchesRequested(request.ExecutionProvider, predLease.SelectedProvider, request.AllowPolicyProviderSelection, predLease.BootstrapDetail);

        float[] initHidden = NemotronAsrDinRunner.ReadFloat32(Path.Join(root, "decoder_init_hidden.f32"));
        float[] initCell = NemotronAsrDinRunner.ReadFloat32(Path.Join(root, "decoder_init_cell.f32"));
        using var state = new NemotronAsrDinRunner.DinBoundRunner(encLease.Session, predLease.Session, meta, initHidden, initCell);
        long promptId = NemotronAsrDinRunner.ResolvePromptId(meta, sourceLanguage: null);
        state.DecodeRegion(preLease.Session, promptId, new float[meta.SampleRate], cancellationToken);
    }

    private static async Task SmokeTestParakeetTdtAsync(
        ExecutionProviderSmokeTestRequest request,
        CancellationToken cancellationToken)
    {
        string encoderModelPath = request.EntryPath;
        if (ParakeetTdtDinRunner.IsDinExportEntry(encoderModelPath))
        {
            // DIN Deploy bundle (encoder.onnx + predict_step.onnx, preprocessor resolved
            // from the parent root): the legacy FP32 probe below would throw before
            // creating any session.
            await SmokeTestParakeetTdtDinAsync(request, cancellationToken).ConfigureAwait(false);
            return;
        }

        string root = Path.GetDirectoryName(encoderModelPath)
            ?? throw new InvalidOperationException("Parakeet-TDT smoke test could not resolve model root.");
        // Preprocessor is a separate pooled CPU graph in production; warm the same key so the
        // stage does not rebuild nemo128.onnx after a successful smoke.
        using OnnxExecutionSessionFactory.SingleSessionLease preprocessor = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(new OnnxExecutionSessionFactory.PooledSessionRequest { EngineFamily = "parakeet-tdt-preprocessor", Provider = ExecutionProviderKind.Cpu, CancellationToken = cancellationToken, ModelId = request.ModelId, Variant = request.Variant }, Path.Join(root, "nemo128.onnx"))
            .ConfigureAwait(false);
        EnsureSelectedProviderMatchesRequested(ExecutionProviderKind.Cpu, preprocessor.SelectedProvider);

        string decoderJointPath = Path.Join(root, "decoder_joint-model.onnx");
        using OnnxExecutionSessionFactory.NemotronAsrSessionLease sessionLease = await OnnxExecutionSessionFactory
            .CreatePooledNemotronAsrAsync(new OnnxExecutionSessionFactory.PooledSessionRequest
            {
                EngineFamily = ParakeetTdtOnnxAudioTranscriptionEngine.EngineFamilyName,
                Provider = request.ExecutionProvider,
                DeviceIndex = request.DeviceIndex,
                PlannedDeviceKind = request.PlannedDeviceKind,
                HardwareVendorId = request.HardwareVendorId,
                HardwareDeviceId = request.HardwareDeviceId,
                HardwareBindingKey = request.HardwareBindingKey,
                AdapterLuid = request.AdapterLuid,
                RequirePreferredExecutionProvider = request.RequirePreferredExecutionProvider,
                HasExplicitProviderPreference = request.HasExplicitProviderPreference,
                CancellationToken = cancellationToken,
                ModelId = request.ModelId,
                Variant = request.Variant,
                AdditionalTrtEncoderOptions = ParakeetTdtOnnxAudioTranscriptionEngine.TrtEncoderOptions,
                AdditionalTrtDecoderOptions = ParakeetTdtOnnxAudioTranscriptionEngine.BuildTrtDecoderOptionsForProvider(request.ExecutionProvider, decoderJointPath),
            }, new OnnxExecutionSessionFactory.DualModelPaths { Encoder = encoderModelPath, Decoder = decoderJointPath })
            .ConfigureAwait(false);
        EnsureSelectedProviderMatchesRequested(request.ExecutionProvider, sessionLease.SelectedProvider, request.AllowPolicyProviderSelection);

        const int melFrames = 100;
        using var encoderInputs = new InputSet([
            NamedOnnxValue.CreateFromTensor("audio_signal", new DenseTensor<float>(new float[128 * melFrames], [1, 128, melFrames])),
            NamedOnnxValue.CreateFromTensor("length", new DenseTensor<long>(new long[] { melFrames }, [1])),
        ]);
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> encoderResults =
            sessionLease.EncoderSession.RunWithRetry(encoderInputs.Values, maxAttempts: 1, cancellationToken: cancellationToken, provider: request.ExecutionProvider);
        Tensor<float> encoded = encoderResults.Single(static result => result.Name == "outputs").AsTensor<float>();
        using var decoderInputs = CreateNemotronDecoderInputs(sessionLease.DecoderJointSession.InputMetadata, encoded);
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> _ = sessionLease.DecoderJointSession.RunWithRetry(decoderInputs.Values, maxAttempts: 1, cancellationToken: cancellationToken, provider: request.ExecutionProvider);
    }

    private static async Task SmokeTestParakeetTdtDinAsync(
        ExecutionProviderSmokeTestRequest request,
        CancellationToken cancellationToken)
    {
        string encoderPath = request.EntryPath;
        string root = Path.GetDirectoryName(encoderPath)
            ?? throw new InvalidOperationException("Parakeet-TDT DIN smoke test could not resolve model root.");
        ParakeetTdtDinRunner.DinMetadata meta =
            ParakeetTdtDinRunner.LoadMetadata(Path.Join(root, "metadata.json"));
        string preprocessorPath = ParakeetTdtDinRunner.ResolvePreprocessorPath(root)
            ?? throw new FileNotFoundException(
                $"Parakeet-TDT DIN smoke test could not resolve '{ParakeetTdtDinRunner.PreprocessorFileName}' in '{root}' or its parent directory.");

        // Mirror ParakeetTdtDinRunner.TranscribeAsync lease keys (preprocessor CPU,
        // encoder/predict_step on the requested provider with TRT-RTX profiles) so the
        // sessions proven here are the ones the ASR stage reuses.
        using OnnxExecutionSessionFactory.SingleSessionLease preLease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(new OnnxExecutionSessionFactory.PooledSessionRequest { EngineFamily = "parakeet-tdt-preprocessor", Provider = ExecutionProviderKind.Cpu, CancellationToken = cancellationToken, ModelId = request.ModelId, Variant = request.Variant }, preprocessorPath)
            .ConfigureAwait(false);
        EnsureSelectedProviderMatchesRequested(ExecutionProviderKind.Cpu, preLease.SelectedProvider);

        OnnxExecutionSessionFactory.PooledSessionRequest BuildRequest(bool isEncoder) =>
            new()
            {
                EngineFamily = ParakeetTdtOnnxAudioTranscriptionEngine.EngineFamilyName,
                ModelId = request.ModelId,
                Variant = request.Variant,
                Provider = request.ExecutionProvider,
                DeviceIndex = request.DeviceIndex,
                AdapterLuid = request.AdapterLuid,
                PlannedDeviceKind = request.PlannedDeviceKind,
                HardwareVendorId = request.HardwareVendorId,
                HardwareDeviceId = request.HardwareDeviceId,
                HardwareBindingKey = request.HardwareBindingKey,
                RequirePreferredExecutionProvider = request.RequirePreferredExecutionProvider,
                HasExplicitProviderPreference = request.HasExplicitProviderPreference,
                AllowTrtInitFallback = !request.RequirePreferredExecutionProvider && request.ExecutionProvider != ExecutionProviderKind.TensorRTRtx,
                CancellationToken = cancellationToken,
                AdditionalTrtOptions = request.ExecutionProvider == ExecutionProviderKind.TensorRTRtx
                    ? ParakeetTdtDinRunner.BuildTrtOptions(isEncoder, meta)
                    : null,
            };

        using OnnxExecutionSessionFactory.SingleSessionLease encLease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(BuildRequest(isEncoder: true), encoderPath)
            .ConfigureAwait(false);
        EnsureSelectedProviderMatchesRequested(request.ExecutionProvider, encLease.SelectedProvider, request.AllowPolicyProviderSelection, encLease.BootstrapDetail);

        using OnnxExecutionSessionFactory.SingleSessionLease predLease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(BuildRequest(isEncoder: false), Path.Join(root, "predict_step.onnx"))
            .ConfigureAwait(false);
        EnsureSelectedProviderMatchesRequested(request.ExecutionProvider, predLease.SelectedProvider, request.AllowPolicyProviderSelection, predLease.BootstrapDetail);

        ParakeetTdtDinRunner.RunSmokeDecode(
            preLease.Session, encLease.Session, predLease.Session, meta, cancellationToken);
    }

    private static InputSet CreateNemotronEncoderInputs(IReadOnlyDictionary<string, NodeMetadata> inputMetadata)
    {
        int[] channelDims = ResolveMetadataDims(inputMetadata, "cache_last_channel", [24, 1, 56, 1024]);
        int[] timeDims = ResolveMetadataDims(inputMetadata, "cache_last_time", [24, 1, 1024, 8]);
        int channelCount = channelDims.Aggregate(1, static (product, dimension) => checked(product * dimension));
        int timeCount = timeDims.Aggregate(1, static (product, dimension) => checked(product * dimension));
        // Bundled Nemotron export expects mel-major [B,mel,T], same layout the engine feeds.
        var values = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("processed_signal", new DenseTensor<float>(new float[128 * 65], [1, 128, 65])),
            NamedOnnxValue.CreateFromTensor("processed_signal_length", new DenseTensor<long>(new long[] { 65 }, [1])),
            NamedOnnxValue.CreateFromTensor("cache_last_channel", new DenseTensor<float>(new float[channelCount], channelDims)),
            NamedOnnxValue.CreateFromTensor("cache_last_time", new DenseTensor<float>(new float[timeCount], timeDims)),
            NamedOnnxValue.CreateFromTensor("cache_last_channel_len", new DenseTensor<long>(new long[] { 0 }, [1]))
        };

        if (inputMetadata.ContainsKey("prompt_index"))
        {
            values.Add(NamedOnnxValue.CreateFromTensor("prompt_index", new DenseTensor<long>(new long[] { 101 }, [1])));
        }

        return new InputSet(values);
    }

    private static InputSet CreateNemotronDecoderInputs(
        IReadOnlyDictionary<string, NodeMetadata> inputMetadata,
        Tensor<float> encoded)
    {
        // The encoder output may be time-major [B,T,H] or hidden-major [B,H,T] depending on
        // the provider's graph; resolve the layout the same way the engine does. The decoder's
        // encoder_outputs metadata declares hidden at index 1 ([batch, hidden, time]).
        int hiddenDim = inputMetadata.TryGetValue("encoder_outputs", out NodeMetadata? encoderOutputsMetadata)
            && encoderOutputsMetadata.Dimensions.Length == 3
            && encoderOutputsMetadata.Dimensions[1] > 0
                ? encoderOutputsMetadata.Dimensions[1]
                : 1024;
        NemotronAsrEncodedTensorLayout.EncodedLayout layout = NemotronAsrEncodedTensorLayout.Resolve(
            encoded.Dimensions,
            encodedLength: int.MaxValue,
            hiddenDim);
        DenseTensor<float> frame = NemotronAsrEncodedTensorLayout.SliceFrame(encoded, layout, frameIndex: 0);
        int[] stateDims = ResolveMetadataDims(inputMetadata, "input_states_1", [2, 1, 640]);
        int stateCount = stateDims.Aggregate(1, static (product, dimension) => checked(product * dimension));

        return new InputSet(
        [
            NamedOnnxValue.CreateFromTensor("encoder_outputs", frame),
            CreateNemotronDecoderTokenInput(inputMetadata, "targets", 0, [1, 1]),
            CreateNemotronDecoderTokenInput(inputMetadata, "target_length", 1, [1]),
            NamedOnnxValue.CreateFromTensor("input_states_1", new DenseTensor<float>(new float[stateCount], stateDims)),
            NamedOnnxValue.CreateFromTensor("input_states_2", new DenseTensor<float>(new float[stateCount], stateDims))
        ]);
    }

    private static NamedOnnxValue CreateNemotronDecoderTokenInput(
        IReadOnlyDictionary<string, NodeMetadata> inputMetadata,
        string inputName,
        long value,
        int[] dimensions)
    {
        TensorElementType elementType = inputMetadata.TryGetValue(inputName, out NodeMetadata? metadata)
            ? metadata.ElementDataType
            : TensorElementType.Int64;   // Nemotron decoder graph exports targets/target_length as int64 (per export + review P2); smoke must not default to int32 or provider verification fails with type mismatch.

        return elementType switch
        {
            TensorElementType.Int32 => NamedOnnxValue.CreateFromTensor(
                inputName,
                new DenseTensor<int>(new[] { checked((int)value) }, dimensions)),
            TensorElementType.Int64 => NamedOnnxValue.CreateFromTensor(
                inputName,
                new DenseTensor<long>(new[] { value }, dimensions)),
            _ => throw new NotSupportedException(
                $"Nemotron decoder input '{inputName}' uses unsupported token tensor element type '{elementType}'.")
        };
    }

    private static string ResolveNemotronDecoderJointPath(string encoderModelPath)
    {
        string candidatePath = Path.Join(Path.GetDirectoryName(encoderModelPath)!, "decoder_joint.onnx");
        if (File.Exists(candidatePath))
        {
            return Path.GetFullPath(candidatePath);
        }

        throw new FileNotFoundException("Nemotron ASR decoder_joint.onnx was not found next to encoder.onnx.", candidatePath);
    }
}
