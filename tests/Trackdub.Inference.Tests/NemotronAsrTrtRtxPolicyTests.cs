using Trackdub.Domain;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed class NemotronAsrTrtRtxPolicyTests
{
    private const string NemotronAsrModelId = "tonythethompson/nemotron-3.5-asr-streaming-0.6b-onnx";
    private const string PinnedFp32Sha256 = "d569fbe78b48fbb04e169d324f5d25463838ceed7b5fc3bfe209872441979bd9";

    [Theory]
    [InlineData(NemotronAsrModelId, "windows", PinnedFp32Sha256, ExecutionProviderKind.TensorRTRtx, null, true)]
    [InlineData(NemotronAsrModelId, "windows", PinnedFp32Sha256, ExecutionProviderKind.TensorRTRtx, ExecutionProviderKind.TensorRTRtx, false)]
    [InlineData(NemotronAsrModelId, "windows", PinnedFp32Sha256, ExecutionProviderKind.DirectMl, null, false)]
    [InlineData(NemotronAsrModelId, "windows", PinnedFp32Sha256, ExecutionProviderKind.Cpu, null, false)]
    [InlineData(NemotronAsrModelId, "linux", PinnedFp32Sha256, ExecutionProviderKind.TensorRTRtx, null, false)]
    [InlineData(NemotronAsrModelId, "windows", "0000000000000000000000000000000000000000000000000000000000000000", ExecutionProviderKind.TensorRTRtx, null, false)]
    [InlineData("other/asr-model-onnx", "windows", PinnedFp32Sha256, ExecutionProviderKind.TensorRTRtx, null, false)]
    public void ExcludeProviderForAutomaticSelection_GuardsOnlyPinnedFp32NemotronOnWindowsTrtRtx(
        string modelId,
        string os,
        string sha256,
        ExecutionProviderKind candidateProvider,
        ExecutionProviderKind? preferredProvider,
        bool expectedExcluded)
    {
        BundledModelManifestEntry entry = CreateEntry(modelId, sha256);
        var hardware = new HardwareProfile(os, "x64", HasGpu: true, GpuDescription: "NVIDIA RTX");

        bool excluded = OnnxRuntimeEngineFamilyPolicyContributor.Instance.ExcludeProviderForAutomaticSelection(
            entry,
            candidateProvider,
            hardware,
            preferredProvider);

        Assert.Equal(expectedExcluded, excluded);
    }

    private static BundledModelManifestEntry CreateEntry(string modelId, string sha256)
    {
        string root = Path.Join(Path.GetTempPath(), "nemotron-policy-test", Guid.NewGuid().ToString("N"));
        return new BundledModelManifestEntry(
            ModelId: modelId,
            Task: "asr",
            EngineFamily: "nemotron-asr",
            Capabilities: ["asr"],
            LanguageCoverage: ModelLanguageCoverage.Empty,
            Tier: "quality",
            Lane: ModelLane.Commercial,
            License: "OpenMDW-1.1",
            CommercialAllowed: true,
            RedistributionAllowed: true,
            RequiresAttribution: true,
            RequiresUserConsent: false,
            VoiceCloning: false,
            CommercialUseVerified: true,
            SourceUrl: $"https://huggingface.co/{modelId}",
            Revision: "main",
            Sha256: sha256,
            DownloadFiles: ["encoder.onnx"],
            DownloadFileSources: new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase),
            DownloadFileHashes: new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase),
            Aliases: ["nemotron-3.5-asr"],
            RootDirectory: root,
            DefaultBenchmarkEntryPath: Path.Join(root, "encoder.onnx"),
            Variants: []);
    }
}
