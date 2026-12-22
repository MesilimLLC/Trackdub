using Trackdub.Inference.Onnx.AudioCpp;

namespace Trackdub.Inference.Onnx.Tests.AudioCpp;

public sealed class VulkanDevicesTests
{
    private static readonly VulkanDevice Integrated = new("Radeon Graphics", VulkanDeviceType.IntegratedGpu);
    private static readonly VulkanDevice Discrete = new("Radeon RX 7800 XT", VulkanDeviceType.DiscreteGpu);
    private static readonly VulkanDevice Software = new("llvmpipe", VulkanDeviceType.Cpu);

    [Fact]
    public void The_discrete_gpu_is_chosen_by_its_position_among_gpus()
    {
        // The software device is not in audio.cpp's numbering, so the card is 1 and not 2.
        Assert.Equal(new VulkanDeviceChoice(1, Discrete.Name), VulkanDevices.Choose([Software, Integrated, Discrete], null, null));
    }

    [Fact]
    public void An_integrated_gpu_is_used_when_it_is_the_only_one() =>
        Assert.Equal(new VulkanDeviceChoice(0, Integrated.Name), VulkanDevices.Choose([Integrated], null, null));

    [Fact]
    public void Software_rendering_does_not_count_as_a_gpu() => Assert.Null(VulkanDevices.Choose([Software], "0", null));

    [Fact]
    public void An_override_wins_over_the_automatic_choice() =>
        Assert.Equal(new VulkanDeviceChoice(0, null), VulkanDevices.Choose([Integrated, Discrete], "0", null));

    [Fact]
    public void The_first_device_is_used_when_ggml_is_told_which_devices_to_show() =>
        Assert.Equal(new VulkanDeviceChoice(0, null), VulkanDevices.Choose([Integrated, Discrete], null, "1"));

    [Fact]
    public void An_override_is_kept_when_ggml_is_told_which_devices_to_show() =>
        Assert.Equal(new VulkanDeviceChoice(3, null), VulkanDevices.Choose([Integrated, Discrete], "3", "0,1,2,3"));

    [Theory]
    [InlineData("-1")]
    [InlineData("first")]
    [InlineData("2")]
    public void An_unusable_override_is_ignored(string value) =>
        Assert.Equal(1, VulkanDevices.Choose([Integrated, Discrete], value, null)!.Index);

    [Fact]
    public void Listing_the_real_devices_returns_named_devices_or_none() =>
        Assert.All(VulkanDevices.Enumerate(), static device =>
        {
            Assert.NotEmpty(device.Name);
            Assert.True(Enum.IsDefined(device.Type));
        });

    [Theory]
    [InlineData(0, 6, true)]
    [InlineData(0, 9, true)]
    [InlineData(0, 5, false)]
    [InlineData(1, 0, false)]
    public void The_library_abi_must_have_the_same_major_and_a_new_enough_minor(uint major, uint minor, bool supported) =>
        Assert.Equal(supported, AudioCppNative.IsSupportedAbi((major << 16) | (minor << 8) | 3));
}
