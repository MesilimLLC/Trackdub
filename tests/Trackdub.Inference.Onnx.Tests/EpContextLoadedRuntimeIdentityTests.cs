using Trackdub.Domain;
using Trackdub.Inference.Onnx.EpContext;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.TensorRtRtx;

namespace Trackdub.Inference.Onnx.Tests;

[Collection(nameof(EpContextStateCollection))]
public sealed class EpContextLoadedRuntimeIdentityTests : IDisposable
{
    private readonly string _directory = Directory.CreateTempSubdirectory("trackdub-epc-runtime-").FullName;
    private readonly TensorRtRtxRegistration? _previous = TensorRtRtxRegistrationLedger.Process.Current;

    public void Dispose()
    {
        TensorRtRtxRegistrationLedger.Process.SetForTesting(_previous);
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

    private static void Register(string? runtimeVersion) =>
        TensorRtRtxRegistrationLedger.Process.SetForTesting(
            new(TensorRtRtxRegistrationSource.Wsl2Plugin, "/plugin.so", runtimeVersion));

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
