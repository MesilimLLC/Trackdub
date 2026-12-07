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

    [Fact]
    public void ResolveTtsPoolRequest_OtherFamilies_KeepTheirPoolFamilyAndTrtFallback()
    {
        var cases = new[]
        {
            (Request: Qwen3TtsSmoke with { ModelId = "onnx-community/Kokoro-82M-v1.0-ONNX", ModelAlias = "kokoro", EngineFamily = "kokoro" }, Family: "kokoro"),
            (Request: Qwen3TtsSmoke with { ModelId = "ResembleAI/chatterbox", ModelAlias = "chatterbox", EngineFamily = "chatterbox" }, Family: "chatterbox"),
            (Request: Qwen3TtsSmoke with { ModelId = "FunAudioLLM/CosyVoice2", ModelAlias = "cosyvoice2", EngineFamily = "cosyvoice" }, Family: "cosyvoice"),
        };

        foreach ((ExecutionProviderSmokeTestRequest request, string family) in cases)
        {
            OnnxExecutionProviderSmokeTester.TtsSmokePoolRequest smoke =
                OnnxExecutionProviderSmokeTester.ResolveTtsPoolRequest(
                    request with { RequirePreferredExecutionProvider = true });

            Assert.Equal(family, smoke.EngineFamily);
            Assert.True(smoke.AllowTrtInitFallback);
        }
    }
}
