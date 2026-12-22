using System.Runtime.InteropServices;

namespace Trackdub.Inference.Onnx.AudioCpp;

internal enum VulkanDeviceType
{
    Other = 0,
    IntegratedGpu = 1,
    DiscreteGpu = 2,
    VirtualGpu = 3,
    Cpu = 4,
}

internal sealed record VulkanDevice(string Name, VulkanDeviceType Type);

/// <summary>A GPU as audio.cpp numbers it: <see cref="Index"/> is what its session config expects.</summary>
internal sealed record VulkanDeviceChoice(int Index, string? ExpectedName);

/// <summary>Reads the machine's Vulkan devices through the system loader, without audio.cpp.</summary>
internal static class VulkanDevices
{
    public const string DeviceVariable = "TRACKDUB_AUDIOCPP_DEVICE";

    private const string VisibleDevicesVariable = "GGML_VK_VISIBLE_DEVICES";
    private const int InstanceCreateInfoType = 1;
    private const int Success = 0;

    /// <summary>A success code: the device list changed between the two calls.</summary>
    private const int Incomplete = 5;

    // VkPhysicalDeviceProperties: five 32-bit fields with deviceType last, then char deviceName[256]. The whole struct is
    // 824 bytes on 64-bit targets.
    private const int DeviceTypeOffset = 16;
    private const int DeviceNameOffset = 20;
    private const int DevicePropertiesBufferSize = 1024;

    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate int CreateInstance(in InstanceCreateInfo createInfo, nint allocator, out nint instance);

    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate void DestroyInstance(nint instance, nint allocator);

    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate int EnumeratePhysicalDevices(nint instance, ref uint count, [In, Out] nint[]? devices);

    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate void GetPhysicalDeviceProperties(nint device, nint properties);

    /// <summary>All Vulkan devices in loader order; empty when there is no loader, driver or device.</summary>
    public static IReadOnlyList<VulkanDevice> Enumerate()
    {
        if (!TryLoadLoader(out nint loader))
        {
            return [];
        }

        try
        {
            return Enumerate(loader);
        }
        catch (EntryPointNotFoundException)
        {
            return [];
        }
        finally
        {
            NativeLibrary.Free(loader);
        }
    }

    /// <summary>The device to run on in this process's environment, or null when there is no Vulkan GPU.</summary>
    public static VulkanDeviceChoice? Choose(IReadOnlyList<VulkanDevice> devices) =>
        Choose(
            devices,
            Environment.GetEnvironmentVariable(DeviceVariable),
            Environment.GetEnvironmentVariable(VisibleDevicesVariable));

    /// <summary>
    /// Picks the first discrete GPU. audio.cpp lists integrated GPUs too, sometimes first, so its default of device 0 can
    /// put the model on the integrated GPU of a machine that also has a graphics card. Its list keeps discrete and
    /// integrated GPUs in loader order, unless <c>GGML_VK_VISIBLE_DEVICES</c> replaces the list. It also leaves out GPUs
    /// without 16-bit storage and second drivers for the same GPU, which is not mirrored here: the number can then be wrong,
    /// and the session's device check stops the run and names the variable to set.
    /// </summary>
    internal static VulkanDeviceChoice? Choose(IReadOnlyList<VulkanDevice> devices, string? deviceOverride, string? visibleDevices)
    {
        VulkanDevice[] gpus = [.. devices.Where(static device => device.Type is VulkanDeviceType.DiscreteGpu or VulkanDeviceType.IntegratedGpu)];
        if (gpus.Length == 0)
        {
            return null;
        }

        // A list made by GGML_VK_VISIBLE_DEVICES has its own length, so only audio.cpp can judge an index into it.
        bool listReplaced = !string.IsNullOrWhiteSpace(visibleDevices);
        if (int.TryParse(deviceOverride, out int index) && index >= 0 && (listReplaced || index < gpus.Length))
        {
            return new VulkanDeviceChoice(index, ExpectedName: null);
        }

        if (listReplaced)
        {
            return new VulkanDeviceChoice(0, ExpectedName: null);
        }

        int chosen = Math.Max(Array.FindIndex(gpus, static device => device.Type is VulkanDeviceType.DiscreteGpu), 0);
        return new VulkanDeviceChoice(chosen, gpus[chosen].Name);
    }

    private static bool TryLoadLoader(out nint loader)
    {
        loader = 0;
        if (OperatingSystem.IsWindows())
        {
            return NativeLibrary.TryLoad(Path.Join(Environment.SystemDirectory, "vulkan-1.dll"), out loader);
        }

        return OperatingSystem.IsLinux() && NativeLibrary.TryLoad("libvulkan.so.1", out loader);
    }

    private static List<VulkanDevice> Enumerate(nint loader)
    {
        InstanceCreateInfo createInfo = new() { Type = InstanceCreateInfoType };
        if (Export<CreateInstance>(loader, "vkCreateInstance")(in createInfo, 0, out nint instance) != Success)
        {
            return [];
        }

        try
        {
            EnumeratePhysicalDevices enumerate = Export<EnumeratePhysicalDevices>(loader, "vkEnumeratePhysicalDevices");
            uint count = 0;
            if (enumerate(instance, ref count, null) != Success || count == 0)
            {
                return [];
            }

            nint[] handles = new nint[count];
            if (enumerate(instance, ref count, handles) is not (Success or Incomplete))
            {
                return [];
            }

            GetPhysicalDeviceProperties getProperties = Export<GetPhysicalDeviceProperties>(loader, "vkGetPhysicalDeviceProperties");
            return [.. handles.Take((int)count).Select(handle => ReadDevice(getProperties, handle))];
        }
        finally
        {
            Export<DestroyInstance>(loader, "vkDestroyInstance")(instance, 0);
        }
    }

    private static VulkanDevice ReadDevice(GetPhysicalDeviceProperties getProperties, nint handle)
    {
        nint buffer = Marshal.AllocHGlobal(DevicePropertiesBufferSize);
        try
        {
            getProperties(handle, buffer);
            return new VulkanDevice(
                Marshal.PtrToStringUTF8(buffer + DeviceNameOffset) ?? string.Empty,
                (VulkanDeviceType)Marshal.ReadInt32(buffer, DeviceTypeOffset));
        }
        finally
        {
            Marshal.FreeHGlobal(buffer);
        }
    }

    private static T Export<T>(nint library, string name)
        where T : Delegate =>
        Marshal.GetDelegateForFunctionPointer<T>(NativeLibrary.GetExport(library, name));

    [StructLayout(LayoutKind.Sequential)]
    private struct InstanceCreateInfo
    {
        public int Type;
        public nint Next;
        public uint Flags;
        public nint ApplicationInfo;
        public uint EnabledLayerCount;
        public nint EnabledLayerNames;
        public uint EnabledExtensionCount;
        public nint EnabledExtensionNames;
    }
}
