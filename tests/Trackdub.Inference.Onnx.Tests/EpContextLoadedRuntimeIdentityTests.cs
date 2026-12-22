using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.EpContext;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.TensorRtRtx;

namespace Trackdub.Inference.Onnx.Tests;

[Collection(nameof(EpContextStateCollection))]
public sealed class EpContextLoadedRuntimeIdentityTests : IDisposable
{
    private readonly string _directory = Directory.CreateTempSubdirectory("trackdub-epc-runtime-").FullName;
    private readonly TensorRtRtxDirectoryRegistration? _previous = TensorRtRtxDirectoryRegistration.Current;

    public void Dispose()
    {
        TensorRtRtxDirectoryRegistration.SetForTesting(_previous);
        Directory.Delete(_directory, recursive: true);
    }

    [Fact]
    public void An_engine_built_on_an_older_runtime_is_not_stamped_or_loaded_as_the_pinned_one()
    {
        string source = CreateArtifact();
        Register("1.7.1");
        EpContextArtifact.Stamp stamp = CreateStamp(source);
        EpContextArtifact.WriteStamp(source, stamp);

        Assert.Contains("+trt-rtx-1.7.1", stamp.TrtRtxEpVersion, StringComparison.Ordinal);
        Assert.NotNull(EpContextArtifact.TryResolveValidLoadPath(source, stamp.EnvironmentFingerprint));

        Register(TensorRtRtxProviderConstants.BundledTrtRtxRuntimeVersion);
        Assert.Null(EpContextArtifact.TryResolveValidLoadPath(source, CreateStamp(source).EnvironmentFingerprint));
    }

    [Fact]
    public void An_unverified_runtime_writes_no_stamp_no_verdict_and_no_runtime_cache()
    {
        string source = CreateArtifact();
        Register(runtimeVersion: null);

        Assert.Throws<InvalidOperationException>(() => EpContextArtifact.WriteStamp(source, CreateStamp(source)));
        Assert.False(File.Exists(EpContextArtifact.GetStampPath(source)));
        Assert.False(EpContextLoadPathResolver.HasIdentifiedHardware);
        Assert.Null(SmokeVerdictPolicy.TensorRtRtxIdentityFor(ExecutionProviderKind.TensorRTRtx));
        Assert.Equal(
            TensorRtRtxProviderConstants.BundledFingerprintVersion,
            SmokeVerdictPolicy.TensorRtRtxIdentityFor(ExecutionProviderKind.Cuda));
        Assert.Empty(OnnxExecutionSessionFactory.ResolveTensorRtRtxRuntimeCachePath());
    }

    [Theory]
    [InlineData(null, "")]
    [InlineData("1.7.1", "caller-cache")]
    public void A_caller_cache_directory_is_used_only_with_a_verified_runtime(string? runtimeVersion, string expected)
    {
        Register(runtimeVersion);

        IReadOnlyDictionary<string, string> options = OnnxExecutionSessionFactory.BuildTensorRtRtxOptionsWithOverride(
            new Dictionary<string, string> { ["nv_runtime_cache_path"] = "caller-cache" },
            OnnxExecutionSessionFactory.DefaultEnableCudaGraph,
            cudaGraphOverride: null);

        Assert.Equal(LinuxWsl.IsWsl() ? string.Empty : expected, options["nv_runtime_cache_path"]);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task A_compile_names_the_unverified_runtime_as_the_reason(bool registeredBefore)
    {
        string source = CreateArtifact();
        TensorRtRtxDirectoryRegistration.SetForTesting(null);
        if (registeredBefore)
        {
            Register(runtimeVersion: null);
        }

        var bootstrap = new UnverifiedRuntimeBootstrap();
        try
        {
            EpContextLoadPathResolver.SetCurrentHardware(new HardwareProfile("windows", "X64", HasGpu: true,
                NvidiaGpuArchitecture: NvidiaGpuArchitectureBucket.Blackwell, GpuDriverVersion: "32.0.16.1714"));

            EpContextCompiler.CompileResult result = await new EpContextCompiler(bootstrap).CompileAsync(
                source, EpContextArtifact.GetEpContextPath(source), TestContext.Current.CancellationToken);

            Assert.False(result.Success);
            Assert.Contains("TensorRT-RTX runtime could not be verified", result.FailureReason, StringComparison.Ordinal);
            Assert.DoesNotContain("warmup", result.FailureReason, StringComparison.OrdinalIgnoreCase);
            Assert.Equal(!registeredBefore, bootstrap.Called);
        }
        finally
        {
            EpContextLoadPathResolver.ResetCurrentHardwareForTesting();
        }
    }

    private sealed class UnverifiedRuntimeBootstrap : ITensorRtRtxProviderBootstrap
    {
        public bool Called { get; private set; }

        public Task<TensorRtRtxBootstrapResult> EnsureRegisteredAsync(
            bool allowProviderDownloads,
            CancellationToken cancellationToken = default)
        {
            Called = true;
            Register(runtimeVersion: null);
            return Task.FromResult(new TensorRtRtxBootstrapResult(true, TensorRtRtxProviderIds.PluginEpAbi, null, "registered"));
        }
    }

    private static void Register(string? runtimeVersion) =>
        TensorRtRtxDirectoryRegistration.SetForTesting(new("/plugin.so", runtimeVersion));

    private static EpContextArtifact.Stamp CreateStamp(string source) =>
        EpContextArtifact.CreateStamp(source, new FileInfo(source), null, "Blackwell", "32.0.16.1714");

    private string CreateArtifact()
    {
        string source = Path.Join(_directory, "model.onnx");
        File.WriteAllBytes(source, [1, 2, 3, 4]);
        File.WriteAllBytes(EpContextArtifact.GetEpContextPath(source), [5, 6, 7, 8]);
        return source;
    }
}
