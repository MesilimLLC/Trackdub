using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.Qwen3Asr;
using Trackdub.Inference.Onnx.Tests.Fixtures;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class Qwen3AsrKvStepperTests
{
    private const int HiddenSize = 3;

    [Fact]
    public void BoundStepper_AccumulatesKvCacheAcrossInitAndSteps_AndDisposesIdempotently()
    {
        byte[] initModel = BuildInitModel();
        byte[] stepModel = BuildStepModel();

        using var initSession = new InferenceSession(initModel);
        using var stepSession = new InferenceSession(stepModel);
        using var stepper = Qwen3AsrKvStepper.TryCreate(initSession, stepSession, HiddenSize);
        Assert.NotNull(stepper);

        // Prompt embeds [1, 2, 3]: token 0 = [0.1, 0.2, 0.3], token 1 = [1.0, 2.0, 5.0] -> argmax at last row = 2.
        var initEmbeds = new DenseTensor<float>(new float[] { 0.1f, 0.2f, 0.3f, 1.0f, 2.0f, 5.0f }, [1, 2, HiddenSize]);
        var initPos = new DenseTensor<long>(new long[] { 0, 1 }, [1, 2]);
        NamedOnnxValue[] initInputs =
        [
            NamedOnnxValue.CreateFromTensor("input_embeds", initEmbeds),
            NamedOnnxValue.CreateFromTensor("position_ids", initPos),
        ];

        int firstToken = stepper.RunInit(initInputs, CancellationToken.None);
        Assert.Equal(2, firstToken);

        // Accumulated past_key_0 sum = [1.1, 2.2, 5.3].
        // Step 1 input = [5.0, 0.0, 0.0] -> logits = [6.1, 2.2, 5.3] -> argmax = 0.
        int secondToken = stepper.RunStep([5.0f, 0.0f, 0.0f], position: 2, CancellationToken.None);
        Assert.Equal(0, secondToken);

        // Accumulated past_key_0 sum = [6.1, 2.2, 5.3].
        // Step 2 input = [0.0, 10.0, 0.0] -> logits = [6.1, 12.2, 5.3] -> argmax = 1.
        int thirdToken = stepper.RunStep([0.0f, 10.0f, 0.0f], position: 3, CancellationToken.None);
        Assert.Equal(1, thirdToken);

        stepper.Dispose();
        stepper.Dispose();
        Assert.Throws<ObjectDisposedException>(() => stepper.RunStep([0f, 0f, 0f], position: 4, CancellationToken.None));
    }

    [Fact]
    public void RunInit_CopiesNonDenseTensorInputs()
    {
        byte[] initModel = BuildInitModel();
        byte[] stepModel = BuildStepModel();

        using var initSession = new InferenceSession(initModel);
        using var stepSession = new InferenceSession(stepModel);
        using var stepper = Qwen3AsrKvStepper.TryCreate(initSession, stepSession, HiddenSize);
        Assert.NotNull(stepper);

        // Same values as the dense-tensor test, but input_embeds arrives as a non-DenseTensor
        // the way an ORT-backed result tensor can: the stepper must copy it instead of throwing.
        var denseEmbeds = new DenseTensor<float>(new float[] { 0.1f, 0.2f, 0.3f, 1.0f, 2.0f, 5.0f }, [1, 2, HiddenSize]);
        Tensor<float> nonDenseEmbeds = new NonDenseTensor<float>(denseEmbeds, [1, 2, HiddenSize]);
        Assert.False(nonDenseEmbeds is DenseTensor<float>);
        var initPos = new DenseTensor<long>(new long[] { 0, 1 }, [1, 2]);
        NamedOnnxValue[] initInputs =
        [
            NamedOnnxValue.CreateFromTensor("input_embeds", nonDenseEmbeds),
            NamedOnnxValue.CreateFromTensor("position_ids", initPos),
        ];

        int firstToken = stepper.RunInit(initInputs, CancellationToken.None);
        Assert.Equal(2, firstToken);
    }

    [Fact]
    public void RunInit_AcceptsRunResultTensorInput()
    {
        byte[] initModel = BuildInitModel();
        byte[] stepModel = BuildStepModel();

        using var initSession = new InferenceSession(initModel);
        using var stepSession = new InferenceSession(stepModel);

        var initEmbeds = new DenseTensor<float>(new float[] { 0.1f, 0.2f, 0.3f, 1.0f, 2.0f, 5.0f }, [1, 2, HiddenSize]);
        var initPos = new DenseTensor<long>(new long[] { 0, 1 }, [1, 2]);

        // Drive the init inputs from a real run result, the way the decoder consumes the
        // encoder's output tensor: whatever concrete tensor type the runtime hands back,
        // the stepper must accept it.
        Tensor<float> resultTensor;
        using (IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = initSession.Run(
            [
                NamedOnnxValue.CreateFromTensor("input_embeds", initEmbeds),
                NamedOnnxValue.CreateFromTensor("position_ids", initPos),
            ]))
        {
            // logits is the identity of input_embeds in the fixture model, so the tensor is a
            // valid input_embeds payload for the stepper below.
            resultTensor = results.Single(result => result.Name == "logits").AsTensor<float>();
            Assert.NotNull(resultTensor);

            using var stepper = Qwen3AsrKvStepper.TryCreate(initSession, stepSession, HiddenSize);
            Assert.NotNull(stepper);

            NamedOnnxValue[] initInputs =
            [
                NamedOnnxValue.CreateFromTensor("input_embeds", resultTensor),
                NamedOnnxValue.CreateFromTensor("position_ids", initPos),
            ];

            int firstToken = stepper.RunInit(initInputs, CancellationToken.None);
            Assert.Equal(2, firstToken);
        }
    }

    /// <summary>
    /// Minimal non-<see cref="DenseTensor{T}"/> tensor double: delegates storage to an inner
    /// dense tensor but presents a different runtime type, like ORT-backed result tensors do.
    /// </summary>
    private sealed class NonDenseTensor<T> : Tensor<T>
        where T : unmanaged
    {
        private readonly DenseTensor<T> inner;

        public NonDenseTensor(DenseTensor<T> inner, ReadOnlySpan<int> dimensions)
            : base(dimensions, reverseStride: false)
        {
            this.inner = inner;
        }

        public override Tensor<T> Clone() => new NonDenseTensor<T>((DenseTensor<T>)inner.Clone(), Dimensions);

        public override Tensor<TResult> CloneEmpty<TResult>(ReadOnlySpan<int> dimensions) => new DenseTensor<TResult>(dimensions);

        public override Tensor<T> Reshape(ReadOnlySpan<int> dimensions) => new NonDenseTensor<T>(inner, dimensions);

        public override T GetValue(int index) => inner.GetValue(index);

        public override void SetValue(int index, T value) => inner.SetValue(index, value);
    }

    private static byte[] BuildInitModel() =>
        MinimalOnnxBuilder.BuildModel("qwen3-asr-init", gb =>
        {
            gb.AddInput("input_embeds", MinimalOnnxBuilder.ElemFloat, 1, "S", HiddenSize);
            gb.AddInput("position_ids", MinimalOnnxBuilder.ElemInt64, 1, "S");
            gb.AddOutput("logits", MinimalOnnxBuilder.ElemFloat, 1, "S", HiddenSize);
            gb.AddOutput("present_key_0", MinimalOnnxBuilder.ElemFloat, 1, 1, "S", HiddenSize);
            gb.AddOutput("present_value_0", MinimalOnnxBuilder.ElemFloat, 1, 1, "S", HiddenSize);

            gb.AddInt64Initializer("kv_shape", [4], [1, 1, -1, HiddenSize]);
            gb.AddFloatInitializer("two", [1], [2.0f]);

            gb.AddNode("Identity", ["input_embeds"], ["logits"]);
            gb.AddNode("Reshape", ["input_embeds", "kv_shape"], ["present_key_0"]);
            gb.AddNode("Mul", ["present_key_0", "two"], ["present_value_0"]);
        });

    private static byte[] BuildStepModel() =>
        MinimalOnnxBuilder.BuildModel("qwen3-asr-step", gb =>
        {
            gb.AddInput("input_embeds", MinimalOnnxBuilder.ElemFloat, 1, 1, HiddenSize);
            gb.AddInput("position_ids", MinimalOnnxBuilder.ElemInt64, 1, 1);
            gb.AddInput("past_key_0", MinimalOnnxBuilder.ElemFloat, 1, 1, "P", HiddenSize);
            gb.AddInput("past_value_0", MinimalOnnxBuilder.ElemFloat, 1, 1, "P", HiddenSize);
            gb.AddOutput("logits", MinimalOnnxBuilder.ElemFloat, 1, 1, HiddenSize);
            gb.AddOutput("present_key_0", MinimalOnnxBuilder.ElemFloat, 1, 1, "Q", HiddenSize);
            gb.AddOutput("present_value_0", MinimalOnnxBuilder.ElemFloat, 1, 1, "Q", HiddenSize);

            gb.AddInt64Initializer("kv_step_shape", [4], [1, 1, 1, HiddenSize]);
            gb.AddInt64Initializer("sum_axes", [3], [0, 1, 2]);
            gb.AddInt64Initializer("logits_shape", [3], [1, 1, HiddenSize]);
            gb.AddFloatInitializer("two", [1], [2.0f]);

            gb.AddNode("Reshape", ["input_embeds", "kv_step_shape"], ["new_kv"]);
            gb.AddNode("Concat", ["past_key_0", "new_kv"], ["present_key_0"], ("axis", 2));
            gb.AddNode("Mul", ["new_kv", "two"], ["doubled"]);
            gb.AddNode("Concat", ["past_value_0", "doubled"], ["present_value_0"], ("axis", 2));
            gb.AddNode("ReduceSum", ["past_key_0", "sum_axes"], ["key_sum"], ("keepdims", 0));
            gb.AddNode("Reshape", ["key_sum", "logits_shape"], ["key_sum_3d"]);
            gb.AddNode("Add", ["input_embeds", "key_sum_3d"], ["logits"]);
        });
}
