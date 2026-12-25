using Trackdub.Domain;
using Trackdub.Inference.Runtime.Migraphx;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.WinMlCatalog;

namespace Trackdub.Inference.Tests;

public sealed class MigraphxProviderOrderingTests
{
    [Fact]
    public void ApplyAmdMigraphxFirst_MovesMigraphxBeforeDirectMl_OnAmdGpu()
    {
        ExecutionProviderKind[] ordered =
        [
            ExecutionProviderKind.TensorRTRtx,
            ExecutionProviderKind.DirectMl,
            ExecutionProviderKind.Migraphx,
            ExecutionProviderKind.Cpu
        ];

        IReadOnlyList<ExecutionProviderKind> result =
            MigraphxProviderOrdering.ApplyAmdMigraphxFirst(ordered, preferMigraphxOnAmdGpu: true);

        Assert.Equal(
            [
                ExecutionProviderKind.TensorRTRtx,
                ExecutionProviderKind.Migraphx,
                ExecutionProviderKind.DirectMl,
                ExecutionProviderKind.Cpu
            ],
            result);
    }

    [Fact]
    public void ApplyAmdMigraphxFirst_PreservesOrder_WhenMigraphxAlreadyBeforeDirectMl()
    {
        ExecutionProviderKind[] ordered =
        [
            ExecutionProviderKind.Migraphx,
            ExecutionProviderKind.DirectMl,
            ExecutionProviderKind.Cpu
        ];

        IReadOnlyList<ExecutionProviderKind> result =
            MigraphxProviderOrdering.ApplyAmdMigraphxFirst(ordered, preferMigraphxOnAmdGpu: true);

        Assert.Equal(ordered, result);
    }

    [Fact]
    public void ApplyAmdMigraphxFirst_LeavesOrder_WhenNotAmdGpu()
    {
        ExecutionProviderKind[] ordered =
        [
            ExecutionProviderKind.Migraphx,
            ExecutionProviderKind.DirectMl
        ];

        IReadOnlyList<ExecutionProviderKind> result =
            MigraphxProviderOrdering.ApplyAmdMigraphxFirst(ordered, preferMigraphxOnAmdGpu: false);

        Assert.Equal(ordered, result);
    }

    [Theory]
    [InlineData(ExecutionProviderKind.TensorRTRtx)]
    [InlineData(ExecutionProviderKind.TensorRt)]
    [InlineData(ExecutionProviderKind.Cuda)]
    public void ApplyAmdMigraphxFirst_DoesNotPassAnNvidiaRouteRankedAboveIt(ExecutionProviderKind nvidiaRoute)
    {
        ExecutionProviderKind[] ordered =
        [
            ExecutionProviderKind.DirectMl,
            nvidiaRoute,
            ExecutionProviderKind.Migraphx,
            ExecutionProviderKind.Cpu
        ];

        IReadOnlyList<ExecutionProviderKind> result =
            MigraphxProviderOrdering.ApplyAmdMigraphxFirst(ordered, preferMigraphxOnAmdGpu: true);

        Assert.Equal(ordered, result);
    }

    [Fact]
    public void ProbeOrder_RanksNvidiaNativeProvidersAheadOfMigraphx()
    {
        List<ExecutionProviderKind> order = [.. ExecutionProviderProbeOrder.Global];

        int migraphx = order.IndexOf(ExecutionProviderKind.Migraphx);
        Assert.InRange(order.IndexOf(ExecutionProviderKind.TensorRt), 0, migraphx - 1);
        Assert.InRange(order.IndexOf(ExecutionProviderKind.Cuda), 0, migraphx - 1);
        Assert.InRange(order.IndexOf(ExecutionProviderKind.OpenVino), migraphx + 1, order.Count - 1);
    }

    [Fact]
    public void ShouldPreferMigraphxOnAmdGpu_DetectsAmdFromGpuDescription()
    {
        var profile = new HardwareProfile("windows", "x64", HasGpu: true, GpuDescription: "AMD Radeon RX 7900 XTX");

        Assert.True(MigraphxProviderOrdering.ShouldPreferMigraphxOnAmdGpu(profile));
    }

    [Fact]
    public void ShouldPreferMigraphxOnAmdGpu_DetectsRadeonDriverDescWithoutAmdPrefix()
    {
        var profile = new HardwareProfile("windows", "x64", HasGpu: true, GpuDescription: "Radeon RX 7900 XTX");

        Assert.True(MigraphxProviderOrdering.ShouldPreferMigraphxOnAmdGpu(profile));
    }

    [Theory]
    [InlineData("AMD")]
    [InlineData("AMD Radeon RX 7900 XTX")]
    [InlineData("Radeon RX 7900 XTX")]
    [InlineData("ATI")]
    [InlineData("ATI FirePro V4900")]
    [InlineData("ATI Technologies Inc.")]
    [InlineData("ati technologies inc.")]
    public void LooksLikeAmdGpu_AcceptsAmdRadeonAndAtiNames(string name) =>
        Assert.True(MigraphxProviderOrdering.LooksLikeAmdGpu(name));

    [Theory]
    [InlineData("NVIDIA Corporation")]
    [InlineData("Intel Corporation")]
    [InlineData("NVIDIA RTX 6000 Ada Generation")]
    [InlineData("NVIDIA RTX PRO 6000 Blackwell Workstation Edition")]
    public void LooksLikeAmdGpu_IgnoresAtiInsideAnotherWord(string name) =>
        Assert.False(MigraphxProviderOrdering.LooksLikeAmdGpu(name));

    [Fact]
    public void AmdDetection_RejectsAnEnumeratedNvidiaCardNamedGeneration()
    {
        var profile = new HardwareProfile("windows", "x64", HasGpu: true, GpuDescription: "NVIDIA RTX 6000 Ada Generation")
        {
            Devices =
            [
                new DeviceEntry(
                    DeviceKind.DiscreteGpu, 0, "NVIDIA RTX 6000 Ada Generation", "NVIDIA", 49140, SharedMemoryMb: 0,
                    [ExecutionProviderKind.DirectMl]),
            ],
        };

        Assert.False(MigraphxProviderOrdering.ShouldPreferMigraphxOnAmdGpu(profile));
        Assert.False(AmdGpuProviderOrdering.IsAmdGpuHardware(profile));
    }

    [Fact]
    public void ApplyAmdGpuFirst_MovesAmdGpuBeforeDirectMl_OnWindowsAmd()
    {
        IReadOnlyList<ExecutionProviderKind> ordered =
            [ExecutionProviderKind.TensorRTRtx, ExecutionProviderKind.DirectMl, ExecutionProviderKind.AmdGpu, ExecutionProviderKind.Cpu];

        IReadOnlyList<ExecutionProviderKind> result =
            AmdGpuProviderOrdering.ApplyAmdGpuFirst(ordered, preferAmdGpuOnWindowsAmd: true);

        Assert.Equal(
            [ExecutionProviderKind.TensorRTRtx, ExecutionProviderKind.AmdGpu, ExecutionProviderKind.DirectMl, ExecutionProviderKind.Cpu],
            result);
    }

    [Fact]
    public void ApplyAmdGpuFirst_PreservesOrder_WhenAmdGpuAlreadyAheadOfDirectMl()
    {
        IReadOnlyList<ExecutionProviderKind> ordered =
            [ExecutionProviderKind.AmdGpu, ExecutionProviderKind.TensorRTRtx, ExecutionProviderKind.DirectMl, ExecutionProviderKind.Cpu];

        IReadOnlyList<ExecutionProviderKind> result =
            AmdGpuProviderOrdering.ApplyAmdGpuFirst(ordered, preferAmdGpuOnWindowsAmd: true);

        Assert.Equal(ordered, result);
    }

    [Fact]
    public void ApplyAmdGpuFirst_LeavesOrder_WhenNotWindowsAmd()
    {
        IReadOnlyList<ExecutionProviderKind> ordered =
            [ExecutionProviderKind.DirectMl, ExecutionProviderKind.AmdGpu, ExecutionProviderKind.Cpu];

        IReadOnlyList<ExecutionProviderKind> result =
            AmdGpuProviderOrdering.ApplyAmdGpuFirst(ordered, preferAmdGpuOnWindowsAmd: false);

        Assert.Equal(ordered, result);
    }

    [Fact]
    public void ApplyAmdGpuFirst_LeavesOrder_WhenAmdGpuOrDirectMlMissing()
    {
        IReadOnlyList<ExecutionProviderKind> noDirectMl = [ExecutionProviderKind.AmdGpu, ExecutionProviderKind.Cpu];
        IReadOnlyList<ExecutionProviderKind> noAmdGpu = [ExecutionProviderKind.DirectMl, ExecutionProviderKind.Cpu];

        Assert.Equal(noDirectMl, AmdGpuProviderOrdering.ApplyAmdGpuFirst(noDirectMl, preferAmdGpuOnWindowsAmd: true));
        Assert.Equal(noAmdGpu, AmdGpuProviderOrdering.ApplyAmdGpuFirst(noAmdGpu, preferAmdGpuOnWindowsAmd: true));
    }

    [Fact]
    public void IsAmdGpuHardware_DetectsAmdAndRadeon()
    {
        Assert.True(AmdGpuProviderOrdering.IsAmdGpuHardware(
            new HardwareProfile("windows", "x64", HasGpu: true, GpuDescription: "AMD Radeon RX 7900 XTX")));
        Assert.True(AmdGpuProviderOrdering.IsAmdGpuHardware(
            new HardwareProfile("windows", "x64", HasGpu: true, GpuDescription: "Radeon RX 7900 XTX")));
        Assert.False(AmdGpuProviderOrdering.IsAmdGpuHardware(
            new HardwareProfile("windows", "x64", HasGpu: true, GpuDescription: "NVIDIA RTX 5080")));
    }
}
