using Trackdub.Domain;
using Trackdub.Inference.Onnx.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed partial class OnnxExecutionProviderSmokeTesterTests
{
    [Fact]
    public void EnsureSelectedProviderMatchesRequested_rejects_cpu_for_policy_selected_provider()
    {
        InvalidOperationException exception = Assert.Throws<InvalidOperationException>(() =>
            OnnxExecutionProviderSmokeTester.EnsureSelectedProviderMatchesRequested(
                ExecutionProviderKind.Qnn, "cpu", allowPolicyProviderSelection: true));

        Assert.Contains("requested provider 'qnn'", exception.Message, StringComparison.Ordinal);
        Assert.Contains("effective provider 'cpu'", exception.Message, StringComparison.Ordinal);
    }
}
