using Microsoft.ML.OnnxRuntime;
using Trackdub.Inference.Onnx.ExecutionProviders.Mac;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class CoreMlExecutionProviderOptionsTests
{
    [Fact]
    public void BuildFlags_DefaultsToAllComputeUnitsWithoutAneOnly() =>
        Assert.Equal(
            CoreMLFlags.COREML_FLAG_CREATE_MLPROGRAM,
            CoreMlExecutionProviderOptions.BuildFlags(
                isAppleSilicon: true,
                supportsMlProgram: true,
                computeUnits: null));

    [Fact]
    public void BuildFlags_UsesNeuralNetworkOnSystemsWithoutMlProgramSupport() =>
        Assert.Equal(
            CoreMLFlags.COREML_FLAG_USE_NONE,
            CoreMlExecutionProviderOptions.BuildFlags(
                isAppleSilicon: true,
                supportsMlProgram: false,
                computeUnits: null));

    [Theory]
    [InlineData("ane")]
    [InlineData("ane-only")]
    [InlineData("cpu_and_neural_engine")]
    public void BuildFlags_AllowsExplicitAneOnlyBenchmarkPolicy(string computeUnits) =>
        Assert.Equal(
            CoreMLFlags.COREML_FLAG_CREATE_MLPROGRAM | CoreMLFlags.COREML_FLAG_ONLY_ENABLE_DEVICE_WITH_ANE,
            CoreMlExecutionProviderOptions.BuildFlags(
                isAppleSilicon: true,
                supportsMlProgram: true,
                computeUnits));

    [Fact]
    public void BuildFlags_IgnoresAnePolicyOnNonAppleSilicon() =>
        Assert.Equal(
            CoreMLFlags.COREML_FLAG_CREATE_MLPROGRAM,
            CoreMlExecutionProviderOptions.BuildFlags(
                isAppleSilicon: false,
                supportsMlProgram: true,
                computeUnits: "ane"));

    [Fact]
    public void IsWhisperDefaultCoreMlUnsafe_BlocksVerifiedFailingCombination() =>
        Assert.True(CoreMlExecutionProviderOptions.IsWhisperDefaultCoreMlUnsafe(
            engineFamily: "whisper-onnx",
            isMacOs: true,
            isAppleSilicon: true,
            osMajorVersion: 27,
            flags: CoreMLFlags.COREML_FLAG_CREATE_MLPROGRAM));

    [Theory]
    [InlineData("whisper-onnx", true, true, 27, CoreMLFlags.COREML_FLAG_CREATE_MLPROGRAM | CoreMLFlags.COREML_FLAG_ONLY_ENABLE_DEVICE_WITH_ANE)]
    [InlineData("whisper-onnx", true, true, 26, CoreMLFlags.COREML_FLAG_CREATE_MLPROGRAM)]
    [InlineData("whisper-onnx", true, false, 27, CoreMLFlags.COREML_FLAG_CREATE_MLPROGRAM)]
    [InlineData("whisper-onnx", false, true, 27, CoreMLFlags.COREML_FLAG_CREATE_MLPROGRAM)]
    [InlineData("deepfilternet3", true, true, 27, CoreMLFlags.COREML_FLAG_CREATE_MLPROGRAM)]
    [InlineData("opus-mt", true, true, 27, CoreMLFlags.COREML_FLAG_CREATE_MLPROGRAM)]
    public void IsWhisperDefaultCoreMlUnsafe_AllowsOtherRoutesAndAneOnly(
        string engineFamily,
        bool isMacOs,
        bool isAppleSilicon,
        int osMajorVersion,
        CoreMLFlags flags) =>
        Assert.False(CoreMlExecutionProviderOptions.IsWhisperDefaultCoreMlUnsafe(
            engineFamily, isMacOs, isAppleSilicon, osMajorVersion, flags));
}
