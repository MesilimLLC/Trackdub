using Trackdub.Inference.Onnx.Runtime;

namespace Trackdub.Inference.Tests;

public sealed class WindowsDeviceBindingIdentityTests
{
    [Fact]
    public void SelectUniqueStablePciIdentity_ReturnsOnlyUnambiguousIdentity()
    {
        const string identity = "windows:pci:VEN_10DE&DEV_2704:0000:PCIROOT(0)#PCI(0100)";

        Assert.Equal(identity, WindowsDeviceEnumerator.SelectUniqueStablePciIdentity([identity]));
        Assert.Null(WindowsDeviceEnumerator.SelectUniqueStablePciIdentity([identity, identity + ":duplicate"]));
        Assert.Null(WindowsDeviceEnumerator.SelectUniqueStablePciIdentity([]));
    }
}
