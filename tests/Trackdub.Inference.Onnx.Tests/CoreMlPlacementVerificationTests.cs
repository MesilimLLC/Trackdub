using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using Microsoft.ML.OnnxRuntime;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.ExecutionProviders.Mac;
using Trackdub.Inference.Onnx.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Tests;

[SupportedOSPlatform("macos10.15")]
public sealed class CoreMlPlacementVerificationTests
{
    // A Core ML NeuralNetwork-format MatMul with two runtime inputs is valid ONNX but is not
    // claimed by the pinned ORT 1.32 Core ML EP, so ORT silently places it on CPU.
    private const string CpuFallbackMatMulBase64 =
        "CAg6bgofCgFhCgFiEgF5GgxBbWRHcHVNYXRNdWwiBk1hdE11bBIMYW1kZ3B1LXByb2JlWhMKAWESDgoMCAESCAoCCEAKAghAWhMKAWISDgoMCAESCAoCCEAKAghAYhMKAXkSDgoMCAESCAoCCEAKAghAQgQKABAN";

    [Fact]
    public async Task LiveAppleSilicon_SmokeVerifiesCoreMlPlacementAndRejectsZeroNodeFallback()
    {
        Assert.SkipUnless(
            OperatingSystem.IsMacOS() && RuntimeInformation.ProcessArchitecture == Architecture.Arm64,
            "Live Core ML placement verification requires Apple Silicon.");
        CoreMlReadinessReport readiness = await new CoreMlReadinessProbe()
            .ProbeAsync(TestContext.Current.CancellationToken);
        Assert.SkipUnless(readiness.IsReady, readiness.Detail);

        byte[] supportedModel = CoreMlReadinessProbe.BuildMatMulOnnxModel();
        using (var options = new SessionOptions())
        {
            options.AppendExecutionProvider_CoreML(CoreMlExecutionProviderOptions.ResolveFlags());
            options.AddSessionConfigEntry("session.disable_cpu_ep_fallback", "1");
            using var session = new InferenceSession(supportedModel, options);

            ExecutionProviderKind effective = OnnxExecutionSessionFactory.ResolveEffectiveProviderKindFromSession(
                session,
                ExecutionProviderKind.CoreMl,
                usedCatalogDevicePolicy: false,
                cpuFallbackDisabled: true);
            Assert.Equal(ExecutionProviderKind.CoreMl, effective);
        }

        byte[] fallbackModel = Convert.FromBase64String(CpuFallbackMatMulBase64);
        using (var options = new SessionOptions())
        {
            options.AppendExecutionProvider_CoreML(CoreMLFlags.COREML_FLAG_USE_NONE);
            using var session = new InferenceSession(fallbackModel, options);

            ExecutionProviderKind effective = OnnxExecutionSessionFactory.ResolveEffectiveProviderKindFromSession(
                session,
                ExecutionProviderKind.CoreMl,
                usedCatalogDevicePolicy: false);
            Assert.Equal(ExecutionProviderKind.Cpu, effective);
            Assert.Throws<InvalidOperationException>(() =>
                OnnxExecutionProviderSmokeTester.EnsureSelectedProviderMatchesRequested(
                    ExecutionProviderKind.CoreMl,
                    "cpu"));
        }

        using (var options = new SessionOptions())
        {
            options.AppendExecutionProvider_CoreML(CoreMLFlags.COREML_FLAG_USE_NONE);
            options.AddSessionConfigEntry("session.disable_cpu_ep_fallback", "1");

            OnnxRuntimeException exception = Assert.Throws<OnnxRuntimeException>(() =>
                new InferenceSession(fallbackModel, options));
            Assert.Contains("fallback to CPU EP has been explicitly disabled", exception.Message);
        }
    }
}
