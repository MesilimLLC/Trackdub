using Trackdub.Contracts;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.EpContext;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Tests;

[Collection(nameof(EpContextStateCollection))]
public sealed class EpContextWarmupServiceTests
{
    private const string Driver = "32.0.16.1714";

    [Fact]
    public async Task Warm_with_failed_trt_rtx_registration_reports_failed_items_without_compiling()
    {
        string directory = CreateTempDirectory();
        string missingSource = Path.Join(directory, "missing.onnx");
        try
        {
            EpContextLoadPathResolver.ResetCurrentHardwareForTesting();
            var bootstrap = new RecordingBootstrap(
                new TensorRtRtxBootstrapResult(false, null, null, "plugin bundle is missing"));
            var warmup = new EpContextWarmupService(
                new FakeStoragePaths(directory),
                new FakeHardwareProfileProvider(Profile()),
                new EpContextCompiler(bootstrap));

            EpContextWarmReport report = await warmup.WarmAsync(
                [missingSource],
                provider: ExecutionProviderKind.TensorRTRtx,
                cancellationToken: TestContext.Current.CancellationToken);

            // Registration runs once, before the per-source reuse check. If it were removed or
            // moved after the check, the missing source would reach CompileAsync and report
            // "Source model not found" instead of the registration failure.
            Assert.Equal(1, bootstrap.CallCount);
            Assert.False(bootstrap.AllowProviderDownloads);
            EpContextWarmItem item = Assert.Single(report.Items);
            Assert.Equal("failed", item.Status);
            Assert.Equal(1, report.FailedCount);
            Assert.NotNull(item.Detail);
            Assert.Contains("registration failed", item.Detail, StringComparison.OrdinalIgnoreCase);
            Assert.Contains("plugin bundle is missing", item.Detail, StringComparison.Ordinal);
            Assert.DoesNotContain("Source model not found", item.Detail, StringComparison.Ordinal);
        }
        finally
        {
            EpContextLoadPathResolver.ResetCurrentHardwareForTesting();
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task Warm_reports_a_malformed_whisper_mel_sidecar_as_a_failed_item()
    {
        string directory = CreateTempDirectory();
        string onnxDirectory = Path.Join(directory, "onnx");
        Directory.CreateDirectory(onnxDirectory);
        string modelPath = Path.Join(onnxDirectory, "encoder_model.onnx");
        try
        {
            EpContextLoadPathResolver.ResetCurrentHardwareForTesting();
            File.WriteAllText(Path.Join(directory, "preprocessor_config.json"), "{ not json");
            File.WriteAllBytes(modelPath, TestOnnxModels.BuildUnaryModel(
                "input_features", "last_hidden_state", [1, -1, 3000]));
            var warmup = new EpContextWarmupService(
                new FakeStoragePaths(directory),
                new FakeHardwareProfileProvider(Profile()),
                new EpContextCompiler(new RecordingBootstrap(
                    new TensorRtRtxBootstrapResult(true, "tensorrt-rtx-plugin-ep-abi", null, "registered"))));

            EpContextWarmReport report = await warmup.WarmAsync(
                [modelPath],
                provider: ExecutionProviderKind.TensorRTRtx,
                cancellationToken: TestContext.Current.CancellationToken);

            EpContextWarmItem item = Assert.Single(report.Items);
            Assert.Equal("failed", item.Status);
            Assert.NotNull(item.Detail);
            Assert.Contains("preprocessor_config.json", item.Detail, StringComparison.OrdinalIgnoreCase);
            Assert.Null(item.EpContextPath);
        }
        finally
        {
            EpContextLoadPathResolver.ResetCurrentHardwareForTesting();
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task Compile_reports_a_malformed_whisper_mel_sidecar_as_a_failed_result()
    {
        string directory = CreateTempDirectory();
        string onnxDirectory = Path.Join(directory, "onnx");
        Directory.CreateDirectory(onnxDirectory);
        string modelPath = Path.Join(onnxDirectory, "encoder_model.onnx");
        try
        {
            EpContextLoadPathResolver.SetCurrentHardware(Profile());
            File.WriteAllText(Path.Join(directory, "preprocessor_config.json"), "{ not json");
            File.WriteAllBytes(modelPath, TestOnnxModels.BuildUnaryModel(
                "input_features", "last_hidden_state", [1, -1, 3000]));
            var compiler = new EpContextCompiler(new RecordingBootstrap(
                new TensorRtRtxBootstrapResult(true, "tensorrt-rtx-plugin-ep-abi", null, "registered")));

            EpContextCompiler.CompileResult result = await compiler.CompileAsync(
                modelPath,
                EpContextArtifact.GetEpContextPath(modelPath),
                TestContext.Current.CancellationToken);

            Assert.False(result.Success);
            Assert.NotNull(result.FailureReason);
            Assert.Contains("preprocessor_config.json", result.FailureReason, StringComparison.OrdinalIgnoreCase);
            Assert.Null(result.EpContextPath);
        }
        finally
        {
            EpContextLoadPathResolver.ResetCurrentHardwareForTesting();
            Directory.Delete(directory, recursive: true);
        }
    }

    private static HardwareProfile Profile() =>
        new("windows", "X64", HasGpu: true,
            NvidiaGpuArchitecture: NvidiaGpuArchitectureBucket.Blackwell, GpuDriverVersion: Driver);

    private static string CreateTempDirectory()
    {
        string directory = Path.Join(Path.GetTempPath(), $"trackdub-epc-warm-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        return directory;
    }

    private sealed class RecordingBootstrap(TensorRtRtxBootstrapResult result) : ITensorRtRtxProviderBootstrap
    {
        public int CallCount { get; private set; }
        public bool AllowProviderDownloads { get; private set; }

        public Task<TensorRtRtxBootstrapResult> EnsureRegisteredAsync(
            bool allowProviderDownloads,
            CancellationToken cancellationToken = default)
        {
            CallCount++;
            AllowProviderDownloads = allowProviderDownloads;
            return Task.FromResult(result);
        }
    }

    private sealed class FakeHardwareProfileProvider(HardwareProfile profile) : IHardwareProfileProvider
    {
        public Task<HardwareProfile> GetCurrentAsync(CancellationToken cancellationToken = default) =>
            Task.FromResult(profile);
    }

    private sealed class FakeStoragePaths(string root) : IAppStoragePaths
    {
        public string RootDirectory => root;
        public string UserDataRoot => root;
        public string UserCacheRoot => root;
        public string? SharedAssetRoot => null;
        public bool IsPortable => false;
        public string ModelCacheDirectory => root;
        public string ModelCacheIndexPath => Path.Join(root, "index.json");
        public string LogFilePath => Path.Join(root, "log.txt");
        public string SettingsPath => Path.Join(root, "settings.json");
        public string LayoutPath => Path.Join(root, "layout.json");
        public string ToolCacheDirectory => root;
        public string FfmpegToolCacheDirectory => root;
        public string EngineCacheDirectory => root;
        public string ComponentCacheDirectory => root;
    }
}
