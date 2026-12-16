using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.WinMlCatalog;
#if WINDOWS
using System.Text.Json;
using Trackdub.Inference.Onnx.WindowsMl;
#endif

namespace Trackdub.Inference.Onnx.Tests.WindowsMl;

public sealed class AmdGpuRouteTests
{
    private const string AmdGpu = "AMDGPUExecutionProvider";
    // One opset-13 float32 MatMul with two 64x64 inputs supplied at runtime.
    private const string MatMulModel = "CAg6bgofCgFhCgFiEgF5GgxBbWRHcHVNYXRNdWwiBk1hdE11bBIMYW1kZ3B1LXByb2JlWhMKAWESDgoMCAESCAoCCEAKAghAWhMKAWISDgoMCAESCAoCCEAKAghAYhMKAXkSDgoMCAESCAoCCEAKAghAQgQKABAN";

    [Fact]
    public void CanonicalProviderAndDeviceSelectionRemainDistinctFromMigraphx()
    {
        Assert.Equal("amdgpu", ExecutionProviderTokens.ToCanonicalTag(ExecutionProviderKind.AmdGpu));
        Assert.Equal("migraphx", ExecutionProviderTokens.ToCanonicalTag(ExecutionProviderKind.Migraphx));
        Assert.False(AmdGpuOrtDevice.Matches(null));
        Assert.True(AmdGpuOrtDevice.Matches(AmdGpu, OrtHardwareDeviceType.GPU));
        Assert.False(AmdGpuOrtDevice.Matches(AmdGpu, OrtHardwareDeviceType.CPU));
        Assert.False(AmdGpuOrtDevice.Matches("MIGraphXExecutionProvider", OrtHardwareDeviceType.GPU));
        Assert.True(OnnxExecutionSessionFactory.TryMapCatalogEpNameToExecutionProviderKind(AmdGpu, out var mapped));
        Assert.Equal(ExecutionProviderKind.AmdGpu, mapped);
    }

    [Fact]
    public void MatMulFixtureProducesExpectedOutputOnCpu()
    {
#if WINDOWS
        WindowsMlOnnxRuntimeNativeResolver.EnsureInitialized();
#endif
        using var session = new InferenceSession(Convert.FromBase64String(MatMulModel));
        RunMatMul(session);
    }

#if WINDOWS
    [Fact]
    public async Task MatMulExecutesOnHardPinnedAmdGpu()
    {
        string? evidenceDirectory = Environment.GetEnvironmentVariable("TRACKDUB_AMDGPU_EVIDENCE_DIR");
        Assert.SkipWhen(string.IsNullOrWhiteSpace(evidenceDirectory), "Set TRACKDUB_AMDGPU_EVIDENCE_DIR on a Windows Radeon runner.");
        Assert.True(OperatingSystem.IsWindowsVersionAtLeast(10, 0, 26100), "Windows 11 24H2 or later is required.");
        Directory.CreateDirectory(evidenceDirectory!);

        bool allowDownload = Environment.GetEnvironmentVariable("TRACKDUB_AMDGPU_ACCEPT_LICENSE") == "1";
        var registration = await WindowsMlAmdGpuCatalog.EnsureRegisteredAsync(allowDownload, TestContext.Current.CancellationToken);
        Assert.True(registration.Succeeded, registration.Detail);
        using var options = new SessionOptions
        {
            EnableProfiling = true,
            ProfileOutputPathPrefix = Path.Join(evidenceDirectory, "amdgpu-matmul"),
        };
        options.AddSessionConfigEntry("session.disable_cpu_ep_fallback", "1");
        Assert.True(AmdGpuOrtDevice.TryAppend(options, out string? failure), failure);
        using var session = new InferenceSession(Convert.FromBase64String(MatMulModel), options);
        RunMatMul(session);
        string profilePath = session.EndProfiling();
        TestContext.Current.SendDiagnosticMessage($"AMDGPU ORT profile: {profilePath}");
        using var profile = JsonDocument.Parse(File.ReadAllText(profilePath));
        var kernels = profile.RootElement.EnumerateArray().Where(IsAttributedNode).ToArray();
        Assert.NotEmpty(kernels);
        Assert.All(kernels, kernel => Assert.Equal(AmdGpu, kernel.GetProperty("args").GetProperty("provider").GetString()));
    }

    private static bool IsAttributedNode(JsonElement entry) =>
        entry.TryGetProperty("cat", out JsonElement category) && category.GetString() == "Node" &&
        entry.TryGetProperty("args", out JsonElement args) && args.TryGetProperty("provider", out _);
#endif

    private static void RunMatMul(InferenceSession session)
    {
        int[] shape = [64, 64];
        using var results = session.Run(
        [
            NamedOnnxValue.CreateFromTensor("a", new DenseTensor<float>(Enumerable.Repeat(2f, 4096).ToArray(), shape)),
            NamedOnnxValue.CreateFromTensor("b", new DenseTensor<float>(Enumerable.Repeat(3f, 4096).ToArray(), shape)),
        ]);
        float[] output = Assert.Single(results).AsTensor<float>().ToArray();
        Assert.Equal(4096, output.Length);
        Assert.All(output, value => Assert.Equal(384f, value));
    }
}
