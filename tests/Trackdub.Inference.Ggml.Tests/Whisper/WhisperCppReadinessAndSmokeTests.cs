using Trackdub.Domain;
using Trackdub.Inference.Ggml.Vulkan;
using Trackdub.Inference.Ggml.Whisper;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.Tests.Whisper;

public sealed class WhisperCppReadinessAndSmokeTests
{
    private static string WriteLibraryFile(out string root)
    {
        root = Path.Join(Path.GetTempPath(), $"whispercpp-probe-{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        string path = Path.Join(root, WhisperCppLibraryLocator.LibraryFileName);
        File.WriteAllBytes(path, []);
        return path;
    }

    [Fact]
    public void Probe_MissingLibrary_IsUnavailableForOnlyTheWhisperCppFamily()
    {
        string root = Path.Join(Path.GetTempPath(), $"whispercpp-missing-{Guid.NewGuid():N}");
        WhisperCppVulkanReadinessProbe probe = new(
            new WhisperCppLibraryLocator(root, null),
            static () => new VulkanDeviceChoice(0, "GPU"),
            static _ => "1.9.6");

        ExecutionProviderAvailability availability = probe.Probe();

        Assert.False(availability.IsAvailable);
        Assert.Equal([WhisperCppAudioTranscriptionEngine.EngineFamilyName], availability.EngineFamilies);
        Assert.Contains("not installed", availability.Detail, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Probe_InstalledLibraryAndGpu_IsAvailableWithoutClaimingKernelPlacement()
    {
        string libraryPath = WriteLibraryFile(out string root);
        try
        {
            WhisperCppVulkanReadinessProbe probe = new(
                new WhisperCppLibraryLocator(root, null),
                static () => new VulkanDeviceChoice(0, "Test GPU"),
                path => path == libraryPath ? "1.9.6" : throw new NotSupportedException("wrong"));

            ExecutionProviderAvailability availability = probe.Probe();

            Assert.True(availability.IsAvailable);
            Assert.Equal([WhisperCppAudioTranscriptionEngine.EngineFamilyName], availability.EngineFamilies);
            Assert.Contains("first model open", availability.Detail, StringComparison.OrdinalIgnoreCase);
            Assert.Equal("1.9.6", probe.TryReadInstalledVersion());
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Probe_NoGpuOrWrongVersion_IsUnavailable()
    {
        WriteLibraryFile(out string root);
        try
        {
            WhisperCppVulkanReadinessProbe noGpu = new(
                new WhisperCppLibraryLocator(root, null),
                static () => null,
                static _ => "1.9.6");
            Assert.False(noGpu.Probe().IsAvailable);

            WhisperCppVulkanReadinessProbe wrongVersion = new(
                new WhisperCppLibraryLocator(root, null),
                static () => new VulkanDeviceChoice(0, "Test GPU"),
                static _ => throw new NotSupportedException("wrong version"));
            ExecutionProviderAvailability availability = wrongVersion.Probe();
            Assert.False(availability.IsAvailable);
            Assert.Contains("wrong version", availability.Detail, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private sealed class RecordingInner : IExecutionProviderSmokeTester
    {
        public int Calls { get; private set; }

        public Task<ExecutionProviderSmokeTestResult> SmokeTestAsync(
            ExecutionProviderSmokeTestRequest request,
            CancellationToken cancellationToken = default)
        {
            Calls++;
            return Task.FromResult(new ExecutionProviderSmokeTestResult(true, "inner"));
        }
    }

    private sealed class FakeSession : IWhisperCppSession
    {
        public string LibraryVersion => "1.9.6";
        public string DeviceDescription => "Vulkan0 (Test GPU)";
        public int DeviceIndex => 2;
        public int TranscribeCalls { get; private set; }

        public WhisperCppTranscript Transcribe(float[] mono16K, WhisperCppOptions options, CancellationToken cancellationToken)
        {
            TranscribeCalls++;
            Assert.Equal(16000, mono16K.Length);
            return new WhisperCppTranscript("en", []);
        }

        public void Dispose()
        {
        }
    }

    private sealed class FakeRuntime(IWhisperCppSession? session = null, Exception? failure = null) : IWhisperCppRuntime
    {
        public string? ModelPath { get; private set; }
        public int? DeviceIndex { get; private set; }
        public bool? StrictAdmission { get; private set; }

        public Task<IWhisperCppSession> OpenAsync(string modelPath, int? deviceIndex, bool strictAdmission, CancellationToken cancellationToken = default)
        {
            ModelPath = modelPath;
            DeviceIndex = deviceIndex;
            StrictAdmission = strictAdmission;
            if (failure is not null)
            {
                throw failure;
            }

            return Task.FromResult(session ?? new FakeSession());
        }
    }

    private static ExecutionProviderSmokeTestRequest Request(string engineFamily) =>
        new(
            RuntimeStage.Asr,
            "model",
            "alias",
            engineFamily,
            "default",
            ExecutionProviderKind.Vulkan,
            "root",
            "entry.bin",
            "sha")
        {
            DeviceIndex = 2,
        };

    [Fact]
    public async Task SmokeTester_WhisperCppVulkan_OpensThePlannedEntryAndTranscribesAProbeClip()
    {
        RecordingInner inner = new();
        FakeSession session = new();
        FakeRuntime runtime = new(session);
        WhisperCppSmokeTester tester = new(inner, runtime);

        ExecutionProviderSmokeTestResult result = await tester.SmokeTestAsync(
            Request(WhisperCppAudioTranscriptionEngine.EngineFamilyName) with { StrictAdmission = true },
            CancellationToken.None);

        Assert.True(result.Passed);
        Assert.Equal("entry.bin", runtime.ModelPath);
        Assert.Equal(2, runtime.DeviceIndex);
        Assert.True(runtime.StrictAdmission);
        Assert.Equal(1, session.TranscribeCalls);
        Assert.Equal(0, inner.Calls);
        Assert.Contains("not per-operator", result.Detail, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task SmokeTester_OtherFamiliesAndProviders_DelegateUnchanged()
    {
        RecordingInner inner = new();
        FakeRuntime runtime = new();
        WhisperCppSmokeTester tester = new(inner, runtime);

        ExecutionProviderSmokeTestResult otherFamily = await tester.SmokeTestAsync(Request("whisper-onnx"), CancellationToken.None);
        ExecutionProviderSmokeTestRequest cpuRequest = Request(WhisperCppAudioTranscriptionEngine.EngineFamilyName) with
        {
            ExecutionProvider = ExecutionProviderKind.Cpu,
        };
        ExecutionProviderSmokeTestResult cpu = await tester.SmokeTestAsync(cpuRequest, CancellationToken.None);

        Assert.True(otherFamily.Passed);
        Assert.True(cpu.Passed);
        Assert.Equal(2, inner.Calls);
        Assert.Null(runtime.ModelPath);
    }

    [Fact]
    public async Task SmokeTester_NativeFailure_ReturnsAnHonestFailure()
    {
        RecordingInner inner = new();
        FakeRuntime runtime = new(failure: new InvalidOperationException("silent CPU fallback refused"));
        WhisperCppSmokeTester tester = new(inner, runtime);

        ExecutionProviderSmokeTestResult result = await tester.SmokeTestAsync(
            Request(WhisperCppAudioTranscriptionEngine.EngineFamilyName),
            CancellationToken.None);

        Assert.False(result.Passed);
        Assert.Contains("silent CPU fallback refused", result.Detail, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, inner.Calls);
    }
}
