using Microsoft.ML.OnnxRuntime;
using Trackdub.Inference.Onnx.Qwen3Tts.Models;
using Trackdub.Inference.Onnx.Tests.Fixtures;

namespace Trackdub.Inference.Onnx.Tests.Qwen3Tts;

public sealed class CodePredictorStepperTests : IDisposable
{
    private const int Layers = 2;
    private const int KvHeads = 1;
    private const int HeadDim = 2;
    private const int InputDim = 4;

    private readonly InferenceSession _session = new(BuildCodePredictorModel());

    public void Dispose() => _session.Dispose();

    [Fact]
    public void BoundAndHostModes_MatchAcrossMultipleFramesAndSteps()
    {
        using var bound = new CodePredictorStepper(_session, Layers, KvHeads, HeadDim, InputDim, forceHostMode: false);
        using var host = new CodePredictorStepper(_session, Layers, KvHeads, HeadDim, InputDim, forceHostMode: true);

        Assert.True(bound.IsBound);
        Assert.False(host.IsBound);

        var random = new Random(19);
        for (int frame = 0; frame < 2; frame++)
        {
            bound.ResetForFrame();
            host.ResetForFrame();
            Assert.Equal(0, bound.PastLength);
            Assert.Equal(0, host.PastLength);

            for (int group = 1; group <= 4; group++)
            {
                int seqLen = group == 1 ? 2 : 1;
                var embeds = new float[seqLen * InputDim];
                for (int i = 0; i < embeds.Length; i++)
                {
                    embeds[i] = (float)random.NextDouble();
                }

                float[] boundLogits = bound.Step(embeds, seqLen, group - 1).ToArray();
                float[] hostLogits = host.Step(embeds, seqLen, group - 1).ToArray();

                Assert.Equal(hostLogits.Length, boundLogits.Length);
                for (int i = 0; i < hostLogits.Length; i++)
                {
                    Assert.Equal(hostLogits[i], boundLogits[i], 1e-5f);
                }
            }

            Assert.Equal(5, bound.PastLength);
            Assert.Equal(5, host.PastLength);
        }
    }

    [Fact]
    public void Dispose_IsIdempotentAndBlocksFurtherSteps()
    {
        var stepper = new CodePredictorStepper(_session, Layers, KvHeads, HeadDim, InputDim);
        stepper.Dispose();
        stepper.Dispose();

        Assert.Throws<ObjectDisposedException>(() => stepper.ResetForFrame());
        Assert.Throws<ObjectDisposedException>(() => stepper.Step(new float[InputDim * 2], seqLen: 2, generationStep: 0));
    }

    [Fact]
    public void TryWarmFirstShape_RunsOncePerSession()
    {
        using var other = new InferenceSession(BuildCodePredictorModel());

        Assert.True(WarmFirstShape(_session));
        Assert.False(WarmFirstShape(_session));
        Assert.True(WarmFirstShape(other));
    }

    [Fact]
    public void TryWarmFirstShape_DoesNotRetryAFailedWarmUp()
    {
        Assert.Throws<OnnxRuntimeException>(
            () => CodePredictorStepper.TryWarmFirstShape(_session, Layers, KvHeads, HeadDim, InputDim + 1));

        Assert.False(WarmFirstShape(_session));
    }

    [Fact]
    public void TryWarmFirstShape_DoesNotChangeLaterResults()
    {
        using var plainSession = new InferenceSession(BuildCodePredictorModel());
        using var warmedSession = new InferenceSession(BuildCodePredictorModel());
        Assert.True(WarmFirstShape(warmedSession));

        using var plain = new CodePredictorStepper(plainSession, Layers, KvHeads, HeadDim, InputDim, forceHostMode: true);
        using var warmed = new CodePredictorStepper(warmedSession, Layers, KvHeads, HeadDim, InputDim, forceHostMode: true);

        var random = new Random(23);
        for (int group = 1; group <= 4; group++)
        {
            int seqLen = group == 1 ? 2 : 1;
            var embeds = new float[seqLen * InputDim];
            for (int i = 0; i < embeds.Length; i++)
            {
                embeds[i] = (float)random.NextDouble();
            }

            Assert.Equal(
                plain.Step(embeds, seqLen, group - 1).ToArray(),
                warmed.Step(embeds, seqLen, group - 1).ToArray());
        }
    }

    [Fact]
    public void Constructor_LeavesSessionsThatAreNotOnDirectMlUnwarmed()
    {
        using var fresh = new InferenceSession(BuildCodePredictorModel());
        using var stepper = new CodePredictorStepper(fresh, Layers, KvHeads, HeadDim, InputDim, forceHostMode: true);

        Assert.True(WarmFirstShape(fresh));
    }

    private static bool WarmFirstShape(InferenceSession session) =>
        CodePredictorStepper.TryWarmFirstShape(session, Layers, KvHeads, HeadDim, InputDim);

    private static byte[] BuildCodePredictorModel() =>
        MinimalOnnxBuilder.BuildModel("qwen-code-predictor", gb =>
        {
            gb.AddInput("inputs_embeds", MinimalOnnxBuilder.ElemFloat, 1, "S", InputDim);
            gb.AddInput("generation_steps", MinimalOnnxBuilder.ElemInt64, 1);
            gb.AddInput("past_keys", MinimalOnnxBuilder.ElemFloat, Layers, 1, KvHeads, "P", HeadDim);
            gb.AddInput("past_values", MinimalOnnxBuilder.ElemFloat, Layers, 1, KvHeads, "P", HeadDim);
            gb.AddOutput("logits", MinimalOnnxBuilder.ElemFloat, 1, 1, InputDim);
            gb.AddOutput("present_keys", MinimalOnnxBuilder.ElemFloat, Layers, 1, KvHeads, "Q", HeadDim);
            gb.AddOutput("present_values", MinimalOnnxBuilder.ElemFloat, Layers, 1, KvHeads, "Q", HeadDim);

            gb.AddInt64Initializer("kv_shape", [5], [Layers, 1, KvHeads, -1, HeadDim]);
            gb.AddInt64Initializer("sum_axes", [4], [0, 1, 2, 3]);
            gb.AddInt64Initializer("logits_shape", [3], [1, 1, InputDim]);
            gb.AddFloatInitializer("two", [1], [2.0f]);

            gb.AddNode("Reshape", ["inputs_embeds", "kv_shape"], ["new_kv"]);
            gb.AddNode("Concat", ["past_keys", "new_kv"], ["present_keys"], ("axis", 3));
            gb.AddNode("Mul", ["new_kv", "two"], ["doubled"]);
            gb.AddNode("Concat", ["past_values", "doubled"], ["present_values"], ("axis", 3));
            gb.AddNode("ReduceSum", ["present_keys", "sum_axes"], ["key_sum_2"], ("keepdims", 0));
            gb.AddNode("Concat", ["key_sum_2", "key_sum_2"], ["key_sum_4"], ("axis", 0));
            gb.AddNode("Reshape", ["key_sum_4", "logits_shape"], ["logits"]);
        });
}
