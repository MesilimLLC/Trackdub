using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Inference.Runtime.TensorRtRtx;

namespace Trackdub.Inference.Tests;

public sealed class TensorRtRtxInstallHintTests
{
    [Fact]
    public void Linux_hint_states_the_driver_resolution_as_its_own_sentence()
    {
        Assert.Contains(
            $"follows the installed driver automatically. {TensorRtRtxCudaVariantResolver.Resolution.Detail} To use your own build instead",
            TensorRtRtxProviderConstants.LinuxInstallHint,
            StringComparison.Ordinal);
    }
}
