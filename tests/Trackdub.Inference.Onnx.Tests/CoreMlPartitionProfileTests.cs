using Trackdub.Domain;
using Trackdub.Inference.Onnx.Diagnostics;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class CoreMlPartitionProfileTests
{
    private const string CoreMl = "CoreMLExecutionProvider";

    [Fact]
    public void ParseProfileJson_HybridCoreMlAndCpu_ReportsHonestCoverage()
    {
        const string json = """
        [
          { "cat": "Node", "dur": 9, "args": { "op_name": "MatMul", "provider": "CoreMLExecutionProvider" } },
          { "cat": "Node", "dur": 3, "args": { "op_name": "Identity", "provider": "CPUExecutionProvider" } }
        ]
        """;

        OrtPartitionProfileSummary summary = OrtPartitionProfileCollector.ParseProfileJson(json, CoreMl);

        Assert.Equal(1, summary.TargetProviderNodeCount);
        Assert.Equal(1, summary.CpuNodeCount);
        Assert.Equal(2, summary.TotalNodeCount);
        Assert.False(summary.IsPathologicalFallback);
        Assert.Equal(1, summary.ToPartitionCoverageMap()["targetProviderNodes"]);
        Assert.Equal(1, summary.ToPartitionCoverageMap()["cpuNodes"]);
        Assert.Equal(2, summary.ToPartitionCoverageMap()["totalNodes"]);
    }

    [Fact]
    public void ParseProfileJson_ZeroCoreMlNodes_IsPathologicalFallback()
    {
        const string json = """
        [
          { "cat": "Node", "dur": 4, "args": { "op_name": "MatMul", "provider": "CPUExecutionProvider" } }
        ]
        """;

        OrtPartitionProfileSummary summary = OrtPartitionProfileCollector.ParseProfileJson(json, CoreMl);

        Assert.Equal(0, summary.TargetProviderNodeCount);
        Assert.Equal(1, summary.CpuNodeCount);
        Assert.True(summary.IsPathologicalFallback);
    }

    [Fact]
    public void ResolveOrtProviderName_MapsCoreMlToOrtEpName() =>
        Assert.Equal(CoreMl, OrtPartitionProfileCollector.ResolveOrtProviderName(ExecutionProviderKind.CoreMl));
}
