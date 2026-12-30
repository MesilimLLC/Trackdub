using Trackdub.Domain;
using Trackdub.Inference.Ggml.AudioCpp;
using Trackdub.Inference.Ggml.Vulkan;

namespace Trackdub.Inference.Ggml.Tests.Vulkan;

public sealed class VulkanDevicesTests
{
    private const uint Amd = 0x1002;
    private const uint Intel = 0x8086;

    private static readonly VulkanDevice Integrated = new("Radeon Graphics", VulkanDeviceType.IntegratedGpu, Amd, Luid: 10);
    private static readonly VulkanDevice Discrete = new("Radeon RX 7800 XT", VulkanDeviceType.DiscreteGpu, Amd, Luid: 20);
    private static readonly VulkanDevice Software = new("llvmpipe", VulkanDeviceType.Cpu);

    [Fact]
    public void The_discrete_gpu_is_chosen_by_its_position_among_gpus()
    {
        // The software device is not in audio.cpp's numbering, so the card is 1 and not 2.
        Assert.Equal(new VulkanDeviceChoice(1, Discrete.Name), Choose([Software, Integrated, Discrete]));
    }

    [Fact]
    public void An_integrated_gpu_is_used_when_it_is_the_only_one() =>
        Assert.Equal(new VulkanDeviceChoice(0, Integrated.Name), Choose([Integrated]));

    [Fact]
    public void Software_rendering_does_not_count_as_a_gpu() => Assert.Null(Choose([Software], deviceOverride: "0"));

    [Fact]
    public void An_override_wins_over_the_automatic_choice() =>
        Assert.Equal(new VulkanDeviceChoice(0, null), Choose([Integrated, Discrete], deviceOverride: "0"));

    [Theory]
    [InlineData("1", 0)]
    [InlineData("1,0", 0)]
    [InlineData("0,1", 1)]
    [InlineData("0\t1", 1)]
    public void The_numbers_follow_the_devices_ggml_is_told_to_show(string visible, int expected) =>
        Assert.Equal(new VulkanDeviceChoice(expected, Discrete.Name), Choose([Integrated, Discrete], visible: visible));

    [Fact]
    public void An_override_counts_the_devices_ggml_is_told_to_show() =>
        Assert.Equal(new VulkanDeviceChoice(1, null), Choose([Integrated, Discrete], deviceOverride: "1", visible: "1,0"));

    [Fact]
    public void An_empty_visible_devices_list_is_not_the_same_as_an_unset_one() =>
        Assert.Null(Choose([Integrated, Discrete], visible: ""));

    [Fact]
    public void A_gpu_ggml_leaves_out_is_not_numbered() =>
        Assert.Equal(
            new VulkanDeviceChoice(0, Discrete.Name),
            Choose([new("Old card", VulkanDeviceType.DiscreteGpu, Amd, Luid: 5, Has16BitStorage: false), Discrete]));

    [Fact]
    public void Two_drivers_for_one_gpu_count_once_and_the_preferred_one_moves_last()
    {
        VulkanDevice proprietary = Discrete with { Name = "AMD proprietary", DriverId = 1 };
        VulkanDevice radv = Discrete with { Name = "RADV", DriverId = 3 };

        Assert.Equal(new VulkanDeviceChoice(1, "RADV"), Choose([proprietary, Integrated, radv]));
        Assert.Equal(new VulkanDeviceChoice(0, "RADV"), Choose([radv, Integrated, proprietary]));
    }

    [Theory]
    [InlineData("-1")]
    [InlineData("first")]
    [InlineData("2")]
    public void An_unusable_override_is_ignored(string value) =>
        Assert.Equal(1, Choose([Integrated, Discrete], deviceOverride: value)!.Index);

    [Fact]
    public void The_planned_gpu_is_chosen_over_the_first_one()
    {
        VulkanDevice second = Discrete with { Luid = 30 };

        Assert.Equal(1, Choose([Discrete, second], new(Entry(7, luid: 30), []))!.Index);
    }

    [Fact]
    public void A_graphics_card_is_chosen_even_when_the_plan_names_the_integrated_gpu_beside_it()
    {
        VulkanDeviceRouting routing = new(Entry(0, luid: 10), []);

        Assert.Equal(new VulkanDeviceChoice(1, Discrete.Name), Choose([Integrated, Discrete], routing));
        Assert.Equal(new VulkanDeviceChoice(0, Integrated.Name), Choose([Integrated], routing));
    }

    [Fact]
    public void An_excluded_gpu_is_skipped_even_when_it_is_planned_or_named()
    {
        VulkanDeviceRouting routing = new(Entry(0, luid: 20), [Entry(0, luid: 20)]);

        Assert.Equal(new VulkanDeviceChoice(0, Integrated.Name), Choose([Integrated, Discrete], routing));
        Assert.Equal(new VulkanDeviceChoice(0, Integrated.Name), Choose([Integrated, Discrete], routing, deviceOverride: "1"));
    }

    [Fact]
    public void An_override_is_checked_by_name_while_a_gpu_is_excluded() =>
        Assert.Equal(
            new VulkanDeviceChoice(1, Discrete.Name),
            Choose([Integrated, Discrete], new(null, [Entry(0, luid: 10)]), deviceOverride: "1"));

    [Fact]
    public void Nothing_is_chosen_when_every_gpu_is_excluded() =>
        Assert.Null(Choose([Integrated, Discrete], new(null, [Entry(0, luid: 10), Entry(1, luid: 20)])));

    [Fact]
    public void Identical_cards_are_told_apart_by_pci_address()
    {
        VulkanDevice first = new("RADV NAVI32", VulkanDeviceType.DiscreteGpu, Amd, PciAddress: "0000:03:00.0");
        VulkanDevice second = first with { PciAddress = "0000:0a:00.0" };

        Assert.Equal(1, Choose([first, second], new(null, [Entry(0, pci: "0000:03:00.0")]))!.Index);
        Assert.Equal(0, Choose([first, second], new(null, [Entry(1, pci: "0000:0A:00.0")]))!.Index);
    }

    [Fact]
    public void Identical_cards_that_cannot_be_told_apart_are_all_excluded_with_one()
    {
        VulkanDevice card = new("Radeon RX 7800 XT", VulkanDeviceType.DiscreteGpu, Amd);
        VulkanDevice arc = new("Intel Arc A770", VulkanDeviceType.DiscreteGpu, Intel);
        VulkanDeviceRouting routing = new(null, [Entry(0, luid: 20)]);

        Assert.Null(Choose([card, card], routing));
        Assert.Equal(new VulkanDeviceChoice(2, arc.Name), Choose([card, card, arc], routing));
    }

    [Fact]
    public void Listing_the_real_devices_returns_named_devices_or_none() =>
        Assert.All(VulkanDevices.Enumerate(), static device =>
        {
            Assert.NotEmpty(device.Name);
            Assert.True(Enum.IsDefined(device.Type));
        });

    [Fact]
    public void A_legacy_non_strict_override_selecting_a_different_gpu_is_preserved()
    {
        // Legacy SAM-Audio models have no strict VRAM floor. The manual override
        // should select a different non-excluded GPU even when the plan names another one.
        VulkanDeviceRouting routing = new(Entry(0, luid: 10), [], StrictAdmission: false);

        Assert.Equal(
            new VulkanDeviceChoice(1, null),
            Choose([Integrated, Discrete], routing, deviceOverride: "1"));
    }

    [Fact]
    public void A_strict_override_selecting_a_different_gpu_is_rejected()
    {
        // Strict VRAM admission models must not bypass the memory floor via override.
        VulkanDeviceRouting routing = new(Entry(0, luid: 10), [], StrictAdmission: true);

        // Override selects device 1 (Discrete, luid 20) but plan names device 0 (Integrated, luid 10).
        // The override should be rejected and the planned GPU selected instead.
        Assert.Equal(
            new VulkanDeviceChoice(0, Integrated.Name),
            Choose([Integrated, Discrete], routing, deviceOverride: "1"));
    }

    [Fact]
    public void A_strict_override_matching_the_planned_gpu_is_honored()
    {
        // Strict model with override matching the planned GPU should be honored.
        VulkanDeviceRouting routing = new(Entry(1, luid: 20), [], StrictAdmission: true);

        Assert.Equal(
            new VulkanDeviceChoice(1, null),
            Choose([Integrated, Discrete], routing, deviceOverride: "1"));
    }

    [Theory]
    [InlineData(0, 6, true)]
    [InlineData(0, 9, true)]
    [InlineData(0, 5, false)]
    [InlineData(1, 0, false)]
    public void The_library_abi_must_have_the_same_major_and_a_new_enough_minor(uint major, uint minor, bool supported) =>
        Assert.Equal(supported, AudioCppNative.IsSupportedAbi((major << 16) | (minor << 8) | 3));

    private static VulkanDeviceChoice? Choose(
        IReadOnlyList<VulkanDevice> devices, VulkanDeviceRouting? routing = null, string? deviceOverride = null, string? visible = null) =>
        VulkanDevices.Choose(devices, deviceOverride, visible, routing ?? VulkanDeviceRouting.Automatic);

    private static DeviceEntry Entry(int index, long? luid = null, string? pci = null) =>
        new(DeviceKind.DiscreteGpu, index, $"AMD adapter {index}", "AMD", 16384, 0, [ExecutionProviderKind.Vulkan], luid, pci);
}
