using Trackdub.Domain;
using Trackdub.Inference.Onnx;
using Trackdub.Inference.Onnx.Qwen3Tts;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed partial class OnnxExecutionProviderSmokeTesterTests
{
    private static readonly ExecutionProviderSmokeTestRequest Qwen3TtsSmoke = new(
        RuntimeStage.Tts,
        "tonythethompson/Qwen3-TTS-12Hz-1.7B-CustomVoice-ONNX",
        "qwen3-tts-1.7b-customvoice",
        Qwen3TtsEngine.EngineFamilyName,
        "default",
        ExecutionProviderKind.Cuda,
        "/models/qwen3-tts",
        "/models/qwen3-tts/talker_prefill.onnx");

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ResolveTtsPoolRequest_Qwen3Tts_MatchesTheStagePinRequest(bool requirePreferredProvider)
    {
        var plan = new StageRuntimePlan
        {
            Stage = RuntimeStage.Tts,
            ExecutionProvider = ExecutionProviderKind.Cuda,
            RequirePreferredExecutionProvider = requirePreferredProvider,
        };
        OnnxExecutionSessionFactory.PooledSessionRequest stagePin = PooledProviderRequest
            .ForPlan(plan)
            .ToSessionRequest(Qwen3TtsEngine.EngineFamilyName, CancellationToken.None);

        OnnxExecutionProviderSmokeTester.TtsSmokePoolRequest smoke =
            OnnxExecutionProviderSmokeTester.ResolveTtsPoolRequest(
                Qwen3TtsSmoke with { RequirePreferredExecutionProvider = requirePreferredProvider });

        Assert.Equal(stagePin.EngineFamily, smoke.EngineFamily);
        Assert.Equal(stagePin.AllowTrtInitFallback, smoke.AllowTrtInitFallback);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ResolveTtsPoolRequest_OtherFamilies_MatchTheirStagePinRequest(bool requirePreferredProvider)
    {
        var cases = new[]
        {
            (Request: Qwen3TtsSmoke with { ModelId = "onnx-community/Kokoro-82M-v1.0-ONNX", ModelAlias = "kokoro", EngineFamily = "kokoro" }, Family: "kokoro"),
            (Request: Qwen3TtsSmoke with { ModelId = "ResembleAI/chatterbox", ModelAlias = "chatterbox", EngineFamily = "chatterbox" }, Family: "chatterbox"),
            (Request: Qwen3TtsSmoke with { ModelId = "FunAudioLLM/CosyVoice2", ModelAlias = "cosyvoice2", EngineFamily = "cosyvoice" }, Family: "cosyvoice"),
        };
        var plan = new StageRuntimePlan
        {
            Stage = RuntimeStage.Tts,
            ExecutionProvider = ExecutionProviderKind.Cuda,
            RequirePreferredExecutionProvider = requirePreferredProvider,
        };

        foreach ((ExecutionProviderSmokeTestRequest request, string family) in cases)
        {
            OnnxExecutionSessionFactory.PooledSessionRequest stagePin = PooledProviderRequest
                .ForPlan(plan)
                .ToSessionRequest(family, CancellationToken.None);

            OnnxExecutionProviderSmokeTester.TtsSmokePoolRequest smoke =
                OnnxExecutionProviderSmokeTester.ResolveTtsPoolRequest(
                    request with { RequirePreferredExecutionProvider = requirePreferredProvider });

            Assert.Equal(family, smoke.EngineFamily);
            Assert.Equal(stagePin.AllowTrtInitFallback, smoke.AllowTrtInitFallback);
        }
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public void ChatterboxSidecarPoolRequest_MatchesTheStageSidecarPin(bool requirePreferredProvider, bool explicitPreference)
    {
        ExecutionProviderSmokeTestRequest request = Qwen3TtsSmoke with
        {
            ModelId = "ResembleAI/chatterbox",
            ModelAlias = "chatterbox",
            EngineFamily = "chatterbox",
            RequirePreferredExecutionProvider = requirePreferredProvider,
            HasExplicitProviderPreference = explicitPreference,
        };

        OnnxExecutionSessionFactory.PooledSessionRequest sidecar =
            OnnxExecutionProviderSmokeTester.ChatterboxSidecarPoolRequest(request, CancellationToken.None);

        Assert.Equal("chatterbox", sidecar.EngineFamily);
        Assert.Equal(ExecutionProviderKind.Cpu, sidecar.Provider);
        Assert.Equal(!requirePreferredProvider, sidecar.AllowTrtInitFallback);
        Assert.Equal(explicitPreference, sidecar.HasExplicitProviderPreference);
    }

    [Fact]
    public void ResolveTtsPoolRequest_CarriesTheModelIdentityTheStagePinUses()
    {
        var plan = new StageRuntimePlan
        {
            Stage = RuntimeStage.Tts,
            ExecutionProvider = ExecutionProviderKind.Cuda,
            ModelId = Qwen3TtsSmoke.ModelId,
            Variant = Qwen3TtsSmoke.Variant,
        };
        OnnxExecutionSessionFactory.PooledSessionRequest stagePin = PooledProviderRequest
            .ForPlan(plan)
            .ToSessionRequest("kokoro", CancellationToken.None);

        OnnxExecutionProviderSmokeTester.TtsSmokePoolRequest smoke =
            OnnxExecutionProviderSmokeTester.ResolveTtsPoolRequest(
                Qwen3TtsSmoke with { ModelAlias = "kokoro", EngineFamily = "kokoro" });

        Assert.Equal(stagePin.ModelId, smoke.ModelId);
        Assert.Equal(stagePin.Variant, smoke.Variant);
    }

    [Fact]
    public async Task ChatterboxSidecarPoolRequest_IsRetainedByTheUpcomingModelAndOtherModelsAreEvicted()
    {
        ExecutionProviderSmokeTestRequest request = Qwen3TtsSmoke with
        {
            ModelId = "ResembleAI/chatterbox",
            ModelAlias = "chatterbox",
            EngineFamily = "chatterbox",
        };
        OnnxExecutionSessionFactory.PooledSessionRequest sidecar =
            OnnxExecutionProviderSmokeTester.ChatterboxSidecarPoolRequest(request, CancellationToken.None);

        Assert.Equal(request.ModelId, sidecar.ModelId);
        Assert.Equal(request.Variant, sidecar.Variant);

        using var pool = new Trackdub.Inference.Onnx.Pool.InferenceSessionPool(maxSessions: 8);
        var own = new Trackdub.Inference.Onnx.Pool.SessionPoolKey(
            sidecar.EngineFamily, sidecar.ModelId, sidecar.Variant, sidecar.Provider, "own", 0, "speech_encoder");
        var other = new Trackdub.Inference.Onnx.Pool.SessionPoolKey(
            sidecar.EngineFamily, "other/chatterbox", sidecar.Variant, sidecar.Provider, "other", 0, "speech_encoder");
        foreach (Trackdub.Inference.Onnx.Pool.SessionPoolKey key in new[] { own, other })
        {
            using (await pool.GetLeaseAsync(key, _ => Task.FromResult(CreateSession()), CancellationToken.None))
            {
            }
        }

        Assert.Equal(1, await pool.EvictIdleExceptAsync(new(
            "chatterbox", request.ModelId, request.Variant, ExecutionProviderKind.Dnnl)));
    }

    private static Microsoft.ML.OnnxRuntime.InferenceSession CreateSession() =>
        InferenceSessionPoolTests.CreateMinimalSession();
}
