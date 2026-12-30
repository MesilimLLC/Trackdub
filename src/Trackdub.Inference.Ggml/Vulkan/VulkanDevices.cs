using System.Buffers.Binary;
using System.Globalization;
using System.Runtime.InteropServices;
using Trackdub.Domain;

namespace Trackdub.Inference.Ggml.Vulkan;

internal enum VulkanDeviceType
{
    Other = 0,
    IntegratedGpu = 1,
    DiscreteGpu = 2,
    VirtualGpu = 3,
    Cpu = 4,
}

/// <summary>
/// One entry of the Vulkan loader's list. <paramref name="Luid"/> (Windows) and <paramref name="PciAddress"/> (Linux) are
/// what the entry has in common with a <see cref="DeviceEntry"/>, whose index is not a Vulkan device number.
/// </summary>
internal sealed record VulkanDevice(
    string Name,
    VulkanDeviceType Type,
    uint VendorId = 0,
    long? Luid = null,
    string? PciAddress = null,
    string? Uuid = null,
    int DriverId = 0,
    bool Has16BitStorage = true);

/// <summary>A GPU as audio.cpp numbers it: <see cref="Index"/> is what its session config expects.</summary>
internal sealed record VulkanDeviceChoice(int Index, string? ExpectedName);

/// <summary>The GPU a plan names, the GPUs the current run must not use, and whether the model has a strict VRAM admission requirement.</summary>
internal sealed record VulkanDeviceRouting(DeviceEntry? Planned, IReadOnlyList<DeviceEntry> Excluded, bool StrictAdmission = false)
{
    public static VulkanDeviceRouting Automatic { get; } = new(null, []);
}

/// <summary>Reads the machine's Vulkan devices through the system loader, without audio.cpp.</summary>
internal static class VulkanDevices
{
    public const string DeviceVariable = "TRACKDUB_AUDIOCPP_DEVICE";

    internal const string VisibleDevicesVariable = "GGML_VK_VISIBLE_DEVICES";
    private const int Success = 0;

    /// <summary>A success code: the device list changed between the two calls.</summary>
    private const int Incomplete = 5;

    private const uint ApiVersion12 = (1u << 22) | (2u << 12);

    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate int CreateInstance(in InstanceCreateInfo createInfo, nint allocator, out nint instance);

    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate void DestroyInstance(nint instance, nint allocator);

    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate int EnumeratePhysicalDevices(nint instance, ref uint count, [In, Out] nint[]? devices);

    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate void QueryPhysicalDevice(nint device, nint chain);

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

    /// <summary>The device to run on in this process's environment, or null when no Vulkan GPU may be used.</summary>
    public static VulkanDeviceChoice? Choose(IReadOnlyList<VulkanDevice> devices, VulkanDeviceRouting routing) =>
        Choose(
            devices,
            Environment.GetEnvironmentVariable(DeviceVariable),
            Environment.GetEnvironmentVariable(VisibleDevicesVariable),
            routing);

    /// <summary>
    /// Picks a discrete GPU before an integrated one, and the planned GPU among equals. Vulkan's type decides because the
    /// Linux device list calls every AMD GPU discrete and every Intel GPU integrated, so a plan made from it can name an
    /// integrated GPU next to a graphics card. audio.cpp's own default of device 0 can do the same.
    /// <para>
    /// An excluded GPU is never picked, not even when <see cref="DeviceVariable"/> names it. Where the driver reports
    /// nothing that tells two cards of one vendor apart, all of them count as excluded once one is.
    /// </para>
    /// </summary>
    internal static VulkanDeviceChoice? Choose(
        IReadOnlyList<VulkanDevice> devices, string? deviceOverride, string? visibleDevices, VulkanDeviceRouting routing)
    {
        IReadOnlyList<VulkanDevice> numbered = AsNumberedByGgml(devices, visibleDevices);
        int[] usable =
        [
            .. Enumerable.Range(0, numbered.Count).Where(i =>
                numbered[i].Type is VulkanDeviceType.DiscreteGpu or VulkanDeviceType.IntegratedGpu &&
                routing.Excluded.All(excluded => IsSameGpu(numbered[i], excluded) is false)),
        ];
        if (usable.Length == 0)
        {
            return null;
        }

        // For strict VRAM admission models, fail closed when the planned GPU is missing
        // from the runtime device list. Honoring an override or falling back to any usable
        // GPU would bypass the strict VRAM floor.
        if (routing.StrictAdmission && routing.Planned is null)
        {
            return null;
        }

        if (int.TryParse(deviceOverride, NumberStyles.None, CultureInfo.InvariantCulture, out int index) && usable.Contains(index))
        {
            // For strict VRAM admission models, an override that selects a different GPU than the
            // planned one would bypass the memory floor. Only honor the override when it matches
            // the planned GPU; unknown identity is treated as a mismatch for strict models.
            // For non-strict (legacy) models, preserve the manual override behavior.
            if (routing.StrictAdmission && routing.Planned is { } planned && IsSameGpu(numbered[index], planned) is not true)
            {
                // Fall through to planned-GPU selection below.
            }
            else
            {
                // The variable is also the way out when this numbering is wrong, so the name is held against it only when a
                // wrong number could mean an excluded GPU.
                return new VulkanDeviceChoice(index, routing.Excluded.Count > 0 ? numbered[index].Name : null);
            }
        }

        // For strict VRAM admission models, the fallback selection must also be constrained
        // to devices that match the planned GPU. Otherwise a rejected override could still
        // fall through to a different (potentially undersized) GPU.
        int[] candidates = routing.StrictAdmission && routing.Planned is { } strictPlanned
            ? [.. usable.Where(i => IsSameGpu(numbered[i], strictPlanned) is true)]
            : usable;
        if (candidates.Length == 0)
        {
            return null;
        }

        int chosen = candidates
            .OrderByDescending(i => numbered[i].Type is VulkanDeviceType.DiscreteGpu)
            .ThenByDescending(i => routing.Planned is { } planned && IsSameGpu(numbered[i], planned) is true)
            .First();
        return new VulkanDeviceChoice(chosen, numbered[chosen].Name);
    }

    /// <summary>
    /// ggml's device list, which its device numbers count: discrete and integrated GPUs with 16-bit storage, in loader
    /// order, one entry per GPU when two drivers offer the same one. <c>GGML_VK_VISIBLE_DEVICES</c> replaces it with
    /// loader positions. Follows <c>ggml_vk_instance_init</c> as of audio.cpp v0.9.9 and whisper.cpp v1.9.6.
    /// </summary>
    private static List<VulkanDevice> AsNumberedByGgml(IReadOnlyList<VulkanDevice> devices, string? visibleDevices)
    {
        if (visibleDevices is not null)
        {
            int[] positions =
            [
                // ggml turns commas into spaces and reads the rest as a stream, so any whitespace separates.
                .. visibleDevices.Replace(',', ' ').Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)
                    .Select(static text => int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out int position) ? position : -1)
                    .TakeWhile(static position => position >= 0),
            ];

            // ggml refuses to start on a position that does not exist.
            return positions.All(position => position < devices.Count) ? [.. positions.Select(position => devices[position])] : [];
        }

        // Unlike ggml's last-resort software/virtual fallback, those devices never count here: this lane must fail
        // rather than silently use a CPU-emulated Vulkan device.
        List<VulkanDevice> numbered = [];
        foreach (VulkanDevice device in devices.Where(static device =>
            device.Type is VulkanDeviceType.DiscreteGpu or VulkanDeviceType.IntegratedGpu && device.Has16BitStorage))
        {
            int same = numbered.FindIndex(other =>
                (device.Uuid is not null && device.Uuid == other.Uuid) || (device.Luid is not null && device.Luid == other.Luid));
            if (same < 0)
            {
                numbered.Add(device);
            }
            else if (DriverRank(device.DriverId) < DriverRank(numbered[same].DriverId))
            {
                numbered.RemoveAt(same);
                numbered.Add(device);
            }
        }

        return numbered;
    }

    /// <summary>ggml's order of preference between two drivers for one GPU, by <c>VkDriverId</c>. Lower wins.</summary>
    private static int DriverRank(int driverId) => driverId switch
    {
        3 or 4 or 6 or 8 => 1, // RADV, NVIDIA, Intel Mesa, Qualcomm
        2 or 5 or 18 or 24 => 2, // AMDVLK, Intel Windows, Turnip, NVK
        1 => 3, // AMD proprietary
        23 => 100, // Dozen, Vulkan on Direct3D 12
        _ => int.MaxValue,
    };

    /// <summary>Null when neither side reports an identifier the other has and the vendor does not rule it out.</summary>
    private static bool? IsSameGpu(VulkanDevice gpu, DeviceEntry entry)
    {
        if (gpu.Luid is { } luid && entry.AdapterLuid is { } adapterLuid)
        {
            return luid == adapterLuid;
        }

        if (gpu.PciAddress is { } address && entry.PciAddress is { } entryAddress)
        {
            return address.Equals(entryAddress, StringComparison.OrdinalIgnoreCase);
        }

        string? vendor = gpu.VendorId switch
        {
            0x10DE => "NVIDIA",
            0x1002 => "AMD",
            0x8086 => "Intel",
            _ => null,
        };
        return vendor is not null && !vendor.Equals(entry.VendorName, StringComparison.OrdinalIgnoreCase) ? false : null;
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
        nint instance = OpenInstance(loader);
        if (instance == 0)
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

            QueryPhysicalDevice getProperties = Export<QueryPhysicalDevice>(loader, "vkGetPhysicalDeviceProperties2");
            QueryPhysicalDevice getFeatures = Export<QueryPhysicalDevice>(loader, "vkGetPhysicalDeviceFeatures2");
            return [.. handles.Take((int)count).Select(handle => ReadDevice(getProperties, getFeatures, handle))];
        }
        finally
        {
            Export<DestroyInstance>(loader, "vkDestroyInstance")(instance, 0);
        }
    }

    private static nint OpenInstance(nint loader)
    {
        ApplicationInfo application = new() { ApiVersion = ApiVersion12 };
        nint applicationInfo = Marshal.AllocHGlobal(Marshal.SizeOf<ApplicationInfo>());
        try
        {
            Marshal.StructureToPtr(application, applicationInfo, fDeleteOld: false);
            InstanceCreateInfo createInfo = new() { Type = 1, ApplicationInfo = applicationInfo };
            return Export<CreateInstance>(loader, "vkCreateInstance")(in createInfo, 0, out nint instance) == Success ? instance : 0;
        }
        finally
        {
            Marshal.FreeHGlobal(applicationInfo);
        }
    }

    private static VulkanDevice ReadDevice(QueryPhysicalDevice getProperties, QueryPhysicalDevice getFeatures, nint handle)
    {
        // Sizes and offsets are those of the 64-bit structures, which all start with sType (4 bytes, padded) and pNext.
        byte[][] properties = Query(getProperties, handle, (1000059001, 840), (1000196000, 536), (1000071004, 64), (1000212000, 32));
        byte[][] features = Query(getFeatures, handle, (1000059000, 240), (49, 64));
        (byte[] core, byte[] driver, byte[] id, byte[] pci) = (properties[0], properties[1], properties[2], properties[3]);

        // A structure that the driver does not know stays zero. No GPU sits at PCI 0000:00:00.0, the host bridge.
        uint[] address = [.. Enumerable.Range(0, 4).Select(i => UInt32(pci, 16 + (i * sizeof(uint))))];
        byte[] uuid = id[16..32];
        return new VulkanDevice(
            Name: Text(core.AsSpan(36, 256)),
            Type: (VulkanDeviceType)UInt32(core, 32),
            VendorId: UInt32(core, 24),
            Luid: UInt32(id, 60) != 0 ? BinaryPrimitives.ReadInt64LittleEndian(id.AsSpan(48)) : null,
            PciAddress: address.Any(static part => part != 0) ? $"{address[0]:x4}:{address[1]:x2}:{address[2]:x2}.{address[3]:x}" : null,
            Uuid: uuid.Any(static value => value != 0) ? Convert.ToHexString(uuid) : null,
            DriverId: (int)UInt32(driver, 16),
            Has16BitStorage: UInt32(features[1], 16) != 0);
    }

    /// <summary>Fills a <c>pNext</c> chain of the given structures (<c>sType</c> and size) and returns each one's bytes.</summary>
    private static byte[][] Query(QueryPhysicalDevice query, nint device, params (int Type, int Size)[] chain)
    {
        int total = chain.Sum(static part => part.Size);
        nint buffer = Marshal.AllocHGlobal(total);
        try
        {
            Marshal.Copy(new byte[total], 0, buffer, total);
            int offset = 0;
            for (int i = 0; i < chain.Length; i++)
            {
                Marshal.WriteInt32(buffer + offset, chain[i].Type);
                int next = offset + chain[i].Size;
                Marshal.WriteIntPtr(buffer + offset + 8, i + 1 < chain.Length ? buffer + next : 0);
                offset = next;
            }

            query(device, buffer);
            byte[] bytes = new byte[total];
            Marshal.Copy(buffer, bytes, 0, total);
            offset = 0;
            return [.. chain.Select(part => bytes[offset..(offset += part.Size)])];
        }
        finally
        {
            Marshal.FreeHGlobal(buffer);
        }
    }

    private static uint UInt32(byte[] bytes, int offset) => BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(offset));

    private static string Text(ReadOnlySpan<byte> bytes)
    {
        int end = bytes.IndexOf((byte)0);
        return System.Text.Encoding.UTF8.GetString(end < 0 ? bytes : bytes[..end]);
    }

    private static T Export<T>(nint library, string name)
        where T : Delegate =>
        Marshal.GetDelegateForFunctionPointer<T>(NativeLibrary.GetExport(library, name));

    [StructLayout(LayoutKind.Sequential)]
    private struct ApplicationInfo
    {
        public int Type;
        public nint Next;
        public nint ApplicationName;
        public uint ApplicationVersion;
        public nint EngineName;
        public uint EngineVersion;
        public uint ApiVersion;
    }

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
