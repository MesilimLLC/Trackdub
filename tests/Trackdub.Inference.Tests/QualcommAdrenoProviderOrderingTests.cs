using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed class QualcommAdrenoProviderOrderingTests
{
    [Fact]
    public void ApplyCpuBeforeDirectMl_MovesCpuBeforeDirectMl_AndKeepsQnnFirst_OnQualcommAdreno()
    {
        ExecutionProviderKind[] ordered =
        [
            ExecutionProviderKind.Qnn,
            ExecutionProviderKind.DirectMl,
            ExecutionProviderKind.Cpu
        ];

        IReadOnlyList<ExecutionProviderKind> result =
            QualcommAdrenoProviderOrdering.ApplyCpuBeforeDirectMl(
                ordered,
                preferCpuOverDirectMl: true,
                preferredExecutionProvider: null);

        Assert.Equal(
            [
                ExecutionProviderKind.Qnn,
                ExecutionProviderKind.Cpu,
                ExecutionProviderKind.DirectMl
            ],
            result);
    }

    [Fact]
    public void ApplyCpuBeforeDirectMl_MovesCpuBeforeDirectMl_WhenDirectMlIsFirst()
    {
        ExecutionProviderKind[] ordered =
        [
            ExecutionProviderKind.DirectMl,
            ExecutionProviderKind.Cpu
        ];

        IReadOnlyList<ExecutionProviderKind> result =
            QualcommAdrenoProviderOrdering.ApplyCpuBeforeDirectMl(
                ordered,
                preferCpuOverDirectMl: true,
                preferredExecutionProvider: null);

        Assert.Equal(
            [
                ExecutionProviderKind.Cpu,
                ExecutionProviderKind.DirectMl
            ],
            result);
    }

    [Fact]
    public void ApplyCpuBeforeDirectMl_KeepsQnnAheadOfCpu_WhenDirectMlOverridePutsQnnSecond()
    {
        // qwen3-asr pins DirectML first, leaving [DirectMl, Qnn, Cpu]. Promoting CPU into
        // DirectML's slot must not push the eligible NPU route behind the CPU fallback.
        ExecutionProviderKind[] ordered =
        [
            ExecutionProviderKind.DirectMl,
            ExecutionProviderKind.Qnn,
            ExecutionProviderKind.Cpu
        ];

        IReadOnlyList<ExecutionProviderKind> result =
            QualcommAdrenoProviderOrdering.ApplyCpuBeforeDirectMl(
                ordered,
                preferCpuOverDirectMl: true,
                preferredExecutionProvider: null);

        Assert.Equal(
            [
                ExecutionProviderKind.Qnn,
                ExecutionProviderKind.Cpu,
                ExecutionProviderKind.DirectMl
            ],
            result);
    }

    [Fact]
    public void ApplyCpuBeforeDirectMl_PreservesDirectMlFirst_WhenDirectMlExplicitlyPreferred()
    {
        ExecutionProviderKind[] ordered =
        [
            ExecutionProviderKind.DirectMl,
            ExecutionProviderKind.Qnn,
            ExecutionProviderKind.Cpu
        ];

        IReadOnlyList<ExecutionProviderKind> result =
            QualcommAdrenoProviderOrdering.ApplyCpuBeforeDirectMl(
                ordered,
                preferCpuOverDirectMl: true,
                preferredExecutionProvider: ExecutionProviderKind.DirectMl);

        Assert.Equal(ordered, result);
    }

    [Fact]
    public void ApplyCpuBeforeDirectMl_PreservesOrder_WhenCpuAlreadyBeforeDirectMl()
    {
        ExecutionProviderKind[] ordered =
        [
            ExecutionProviderKind.Qnn,
            ExecutionProviderKind.Cpu,
            ExecutionProviderKind.DirectMl
        ];

        IReadOnlyList<ExecutionProviderKind> result =
            QualcommAdrenoProviderOrdering.ApplyCpuBeforeDirectMl(
                ordered,
                preferCpuOverDirectMl: true,
                preferredExecutionProvider: null);

        Assert.Equal(ordered, result);
    }

    [Fact]
    public void ApplyCpuBeforeDirectMl_LeavesOrder_WhenNotQualcommAdreno()
    {
        ExecutionProviderKind[] ordered =
        [
            ExecutionProviderKind.DirectMl,
            ExecutionProviderKind.Cpu
        ];

        IReadOnlyList<ExecutionProviderKind> result =
            QualcommAdrenoProviderOrdering.ApplyCpuBeforeDirectMl(
                ordered,
                preferCpuOverDirectMl: false,
                preferredExecutionProvider: null);

        Assert.Equal(ordered, result);
    }

    [Fact]
    public void ShouldPreferCpuOverDirectMl_DetectsQualcommAndAdrenoFromGpuDescription()
    {
        var qualcommProfile = new HardwareProfile(
            "windows",
            "arm64",
            HasGpu: true,
            GpuDescription: "Qualcomm(R) Adreno(TM) X2-90 GPU");
        var adrenoOnlyProfile = new HardwareProfile(
            "windows",
            "arm64",
            HasGpu: true,
            GpuDescription: "Adreno X1-85 GPU");

        Assert.True(QualcommAdrenoProviderOrdering.ShouldPreferCpuOverDirectMl(qualcommProfile));
        Assert.True(QualcommAdrenoProviderOrdering.ShouldPreferCpuOverDirectMl(adrenoOnlyProfile));
    }

    [Theory]
    [InlineData("linux", "arm64")]
    [InlineData("windows", "x64")]
    public void ShouldPreferCpuOverDirectMl_RequiresWindowsArm64(string operatingSystem, string architecture)
    {
        var profile = new HardwareProfile(
            operatingSystem,
            architecture,
            HasGpu: true,
            GpuDescription: "Qualcomm Adreno X2-90 GPU");

        Assert.False(QualcommAdrenoProviderOrdering.ShouldPreferCpuOverDirectMl(profile));
    }

    [Fact]
    public void ShouldPreferCpuOverDirectMl_UsesPlannerGpuDevices_AndIgnoresNpu()
    {
        var profile = new HardwareProfile("windows", "arm64", HasGpu: false);
        DeviceEntry npu = new(
            DeviceKind.Npu,
            0,
            "Qualcomm Snapdragon NPU",
            "Qualcomm",
            0,
            0,
            []);
        DeviceEntry gpu = new(
            DeviceKind.IntegratedGpu,
            0,
            "Qualcomm Adreno X2-90 GPU",
            "Qualcomm",
            0,
            0,
            []);

        Assert.False(QualcommAdrenoProviderOrdering.ShouldPreferCpuOverDirectMl(profile, [npu]));
        Assert.True(QualcommAdrenoProviderOrdering.ShouldPreferCpuOverDirectMl(profile, [gpu]));
    }

    [Fact]
    public void ShouldPreferCpuOverDirectMl_ReturnsFalse_ForNvidiaOrAmdGpu()
    {
        var nvidiaProfile = new HardwareProfile(
            "windows",
            "arm64",
            HasGpu: true,
            GpuDescription: "NVIDIA GeForce RTX 4090");
        var amdProfile = new HardwareProfile(
            "windows",
            "arm64",
            HasGpu: true,
            GpuDescription: "AMD Radeon RX 7900 XTX");

        Assert.False(QualcommAdrenoProviderOrdering.ShouldPreferCpuOverDirectMl(nvidiaProfile));
        Assert.False(QualcommAdrenoProviderOrdering.ShouldPreferCpuOverDirectMl(amdProfile));
    }
}
