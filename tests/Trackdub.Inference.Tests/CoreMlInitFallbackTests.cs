using System.Runtime.Versioning;
using Microsoft.ML.OnnxRuntime;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Domain;
using Trackdub.Inference.Onnx;
using Trackdub.Inference.Onnx.ExecutionProviders.Mac;

namespace Trackdub.Inference.Tests;

[SupportedOSPlatform("macos10.15")]
public sealed class CoreMlInitFallbackTests
{
    [Fact]
    public void CoreMlSessionInitFailure_SoftRequest_RetriesWithCpuAndRecordsReason()
    {
        string modelPath = WriteModel();
        try
        {
            int attempts = 0;
            using var initialOptions = new SessionOptions();
            var request = new OnnxExecutionSessionFactory.SessionCreateRequest
            {
                Selection = new OnnxExecutionSessionFactory.SessionOptionsSelection(
                    initialOptions,
                    ExecutionProviderKind.CoreMl),
                DevicePolicy = WindowsMlExecutionDevicePolicy.Explicit,
                AllowCoreMlInitFallback = true,
                SessionFactory = (path, options) =>
                {
                    attempts++;
                    if (attempts == 1)
                    {
                        throw new InvalidOperationException("Core ML model compilation failed.");
                    }

                    return new InferenceSession(path, options);
                },
            };

            (InferenceSession session, OnnxExecutionSessionFactory.SessionOptionsSelection selection) =
                OnnxExecutionSessionFactory.CreateInferenceSessionWithTrtInitFallback(
                    modelPath,
                    request,
                    CancellationToken.None);
            using (session)
            using (selection.Options)
            {
                Assert.Equal(2, attempts);
                Assert.Equal(ExecutionProviderKind.Cpu, selection.SelectedProvider);
                Assert.Contains("Core ML session init failed", selection.FallbackReason);
                Assert.Contains("Core ML model compilation failed", selection.FallbackReason);
                Assert.Contains("fell back to CPU", selection.FallbackReason);
            }
        }
        finally
        {
            File.Delete(modelPath);
        }
    }

    [Fact]
    public void CoreMlSessionInitFailure_HardPin_SurfacesOriginalFailureWithoutRetry()
    {
        string modelPath = WriteModel();
        try
        {
            int attempts = 0;
            using var initialOptions = new SessionOptions();
            var request = new OnnxExecutionSessionFactory.SessionCreateRequest
            {
                Selection = new OnnxExecutionSessionFactory.SessionOptionsSelection(
                    initialOptions,
                    ExecutionProviderKind.CoreMl),
                DevicePolicy = WindowsMlExecutionDevicePolicy.Explicit,
                AllowCoreMlInitFallback = false,
                SessionFactory = (_, _) =>
                {
                    attempts++;
                    throw new InvalidOperationException("Core ML model compilation failed.");
                },
            };

            InvalidOperationException exception = Assert.Throws<InvalidOperationException>(() =>
                OnnxExecutionSessionFactory.CreateInferenceSessionWithTrtInitFallback(
                    modelPath,
                    request,
                    CancellationToken.None));

            Assert.Equal("Core ML model compilation failed.", exception.Message);
            Assert.Equal(1, attempts);
        }
        finally
        {
            File.Delete(modelPath);
        }
    }

    [Fact]
    public void ForPooledSingle_SoftRequest_AllowsCoreMlFallbackIndependentlyOfTrtFallback()
    {
        using var options = new SessionOptions();
        var selection = new OnnxExecutionSessionFactory.SessionOptionsSelection(
            options,
            ExecutionProviderKind.CoreMl);
        var request = new OnnxExecutionSessionFactory.PooledSessionRequest
        {
            EngineFamily = "test-engine",
            Provider = ExecutionProviderKind.CoreMl,
            CancellationToken = CancellationToken.None,
            AllowTrtInitFallback = false,
            RequirePreferredExecutionProvider = false,
        };

        OnnxExecutionSessionFactory.SessionCreateRequest createRequest =
            OnnxExecutionSessionFactory.ForPooledSingle(
                request,
                selection,
                WindowsMlExecutionDevicePolicy.Explicit);

        Assert.False(createRequest.AllowTrtInitFallback);
        Assert.True(createRequest.AllowCoreMlInitFallback);
    }

    [Fact]
    public void ForPooledSingle_HardPin_DisablesCoreMlInitFallback()
    {
        using var options = new SessionOptions();
        var selection = new OnnxExecutionSessionFactory.SessionOptionsSelection(
            options,
            ExecutionProviderKind.CoreMl);
        var request = new OnnxExecutionSessionFactory.PooledSessionRequest
        {
            EngineFamily = "test-engine",
            Provider = ExecutionProviderKind.CoreMl,
            CancellationToken = CancellationToken.None,
            RequirePreferredExecutionProvider = true,
        };

        OnnxExecutionSessionFactory.SessionCreateRequest createRequest =
            OnnxExecutionSessionFactory.ForPooledSingle(
                request,
                selection,
                WindowsMlExecutionDevicePolicy.Explicit);

        Assert.False(createRequest.AllowCoreMlInitFallback);
    }

    private static string WriteModel()
    {
        string path = Path.Join(Path.GetTempPath(), $"coreml-fallback-{Guid.NewGuid():N}.onnx");
        File.WriteAllBytes(path, CoreMlReadinessProbe.BuildMatMulOnnxModel());
        return path;
    }
}
