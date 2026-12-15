using System.Runtime.Versioning;
using Microsoft.Extensions.Logging;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.ExecutionProviders.LinMl;
using Trackdub.Inference.Onnx.Migraphx;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Runtime;

[SupportedOSPlatform("linux")]
public sealed class LinuxDeviceEnumerator : IDeviceEnumerator
{
    private readonly IOpenVinoAvailabilityProvider _openVino;
    private readonly ISysfsReader _sysfs;
    private readonly ILogger<LinuxDeviceEnumerator> _logger;
    private readonly Func<bool> _hasMigraphx;
    private readonly IHardwareBindingIdentityProvider? _bindingIdentityProvider;
    private readonly SemaphoreSlim _semaphore = new(1, 1);
    private IReadOnlyList<DeviceEntry>? _cachedDevices;

    public LinuxDeviceEnumerator(
        IOpenVinoAvailabilityProvider openVino,
        ISysfsReader sysfs,
    public LinuxDeviceEnumerator(
        IOpenVinoAvailabilityProvider openVino,
        ISysfsReader sysfs,
        ILogger<LinuxDeviceEnumerator> logger,
        IHardwareBindingIdentityProvider? bindingIdentityProvider = null)
        : this(openVino, sysfs, logger,
            static () => MigraphxOrtProbe.IsProviderListed() || LinuxMigraphxRuntimeProbe.IsRuntimePresent(),
            bindingIdentityProvider)
    {
    }

    internal LinuxDeviceEnumerator(
        IOpenVinoAvailabilityProvider openVino,
        ISysfsReader sysfs,
        ILogger<LinuxDeviceEnumerator> logger,
        Func<bool> hasMigraphx,
        IHardwareBindingIdentityProvider? bindingIdentityProvider = null)
    {
        _openVino = openVino ?? throw new ArgumentNullException(nameof(openVino));
        _sysfs = sysfs ?? throw new ArgumentNullException(nameof(sysfs));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _hasMigraphx = hasMigraphx ?? throw new ArgumentNullException(nameof(hasMigraphx));
        _bindingIdentityProvider = bindingIdentityProvider;
    }

    public async Task<IReadOnlyList<DeviceEntry>> GetDevicesAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        var cached = _cachedDevices;
        if (cached is not null)
            return cached;

        return await EnumerateAndCacheAsync(cancellationToken).ConfigureAwait(false);
    }

    public async Task<IReadOnlyList<DeviceEntry>> ReEnumerateAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return await EnumerateAndCacheAsync(cancellationToken).ConfigureAwait(false);
    }

    private async Task<IReadOnlyList<DeviceEntry>> EnumerateAndCacheAsync(CancellationToken cancellationToken)
    {
        await _semaphore.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            var devices = EnumerateDevices();
            _cachedDevices = devices;
            return devices;
        }
        finally
        {
            _semaphore.Release();
        }
    }

    private IReadOnlyList<DeviceEntry> EnumerateDevices()
    {
        var entries = new List<DeviceEntry>();
        int index = 0;

        IReadOnlyList<LinuxPciDeviceScanner.PciGpuDevice> gpus =
            LinuxPciDeviceScanner.EnumerateGpus(_sysfs);

        foreach (LinuxPciDeviceScanner.PciGpuDevice gpu in gpus)
        {
            (DeviceKind kind, string vendor, IReadOnlyList<ExecutionProviderKind> providers) =
                gpu.Vendor switch
                {
                    LinuxPciDeviceScanner.GpuVendor.Nvidia =>
                        (DeviceKind.DiscreteGpu, "NVIDIA",
                         (IReadOnlyList<ExecutionProviderKind>)[ExecutionProviderKind.Cuda, ExecutionProviderKind.TensorRt, ExecutionProviderKind.Vulkan]),

                    LinuxPciDeviceScanner.GpuVendor.Amd =>
                        (DeviceKind.DiscreteGpu, "AMD",
                         BuildAmdSupportedProviders()),

                    LinuxPciDeviceScanner.GpuVendor.Intel =>
                        (DeviceKind.IntegratedGpu, "Intel",
                         (IReadOnlyList<ExecutionProviderKind>)[ExecutionProviderKind.OpenVino, ExecutionProviderKind.Vulkan]),

                    _ =>
                        (DeviceKind.DiscreteGpu, "Unknown",
                         (IReadOnlyList<ExecutionProviderKind>)[ExecutionProviderKind.Cpu]),
                };

            int gpuIndex = index++;
            string bindingMaterial = string.Concat(
                "linux:pci:",
                gpu.Address,
                ":vendor:",
                gpu.HardwareVendorId?.ToString("X4", System.Globalization.CultureInfo.InvariantCulture) ?? "-",
                ":device:",
                gpu.HardwareDeviceId?.ToString("X4", System.Globalization.CultureInfo.InvariantCulture) ?? "-");
            entries.Add(new DeviceEntry(
                Kind: kind,
                DeviceIndex: gpuIndex,
                AdapterDescription: $"{vendor} GPU {gpuIndex}",
                VendorName: vendor,
                DedicatedVramMb: (int)Math.Min(gpu.VramMb, int.MaxValue),
                SharedMemoryMb: 0,
                SupportedProviders: providers,
                PciAddress: gpu.Address,
                HardwareVendorId: gpu.HardwareVendorId,
                HardwareDeviceId: gpu.HardwareDeviceId,
                HardwareBindingKey: _bindingIdentityProvider?.CreateBindingKey(bindingMaterial)));

            _logger.LogDebug(
                "Linux PCI GPU {Index}: vendor={Vendor} vram={VramMb}MB",
                gpuIndex, gpu.Vendor, gpu.VramMb);
        }

        IReadOnlyList<string> intelNpuAddresses = LinuxPciDeviceScanner.EnumerateIntelNpuAddresses(_sysfs);
        if (intelNpuAddresses.Count > 0)
        {
            // The PCI location binds this route to the physical NPU. If multiple NPUs are
            // exposed, this inventory currently has only one aggregate NPU entry, so it must
            // not claim that entry belongs to any one physical adapter.
            string? bindingMaterial = intelNpuAddresses.Count == 1
                ? $"linux:pci-npu:{intelNpuAddresses[0]}"
                : null;
            string? npuDeviceDirectory = intelNpuAddresses.Count == 1
                ? Path.Join("/sys/bus/pci/devices", intelNpuAddresses[0])
                : null;
            entries.Add(new DeviceEntry(
                Kind: DeviceKind.Npu,
                DeviceIndex: index++,
                AdapterDescription: "Intel NPU (VPU)",
                VendorName: "Intel",
                DedicatedVramMb: 0,
                SharedMemoryMb: 0,
                SupportedProviders: [ExecutionProviderKind.OpenVino],
                HardwareVendorId: npuDeviceDirectory is null
                    ? null
                    : LinuxPciDeviceScanner.ReadPciId(_sysfs, npuDeviceDirectory, "vendor"),
                HardwareDeviceId: npuDeviceDirectory is null
                    ? null
                    : LinuxPciDeviceScanner.ReadPciId(_sysfs, npuDeviceDirectory, "device"),
                HardwareBindingKey: bindingMaterial is null
                    ? null
                    : _bindingIdentityProvider?.CreateBindingKey(bindingMaterial)));

            _logger.LogDebug("Intel NPU detected via intel_vpu driver (count={NpuCount}).", intelNpuAddresses.Count);
        }

        // CPU always present
        var cpuProviderList = new List<ExecutionProviderKind> { ExecutionProviderKind.Cpu };
        if (_openVino.UseOpenVinoCpuProxy)
        {
            cpuProviderList.Add(ExecutionProviderKind.OpenVino);
        }
        if (System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture == System.Runtime.InteropServices.Architecture.X64
            && Dnnl.DnnlOrtProbe.IsProviderListed())
        {
            cpuProviderList.Add(ExecutionProviderKind.Dnnl);
        }
        IReadOnlyList<ExecutionProviderKind> cpuProviders = cpuProviderList;

        entries.Add(new DeviceEntry(
            Kind: DeviceKind.Cpu,
            DeviceIndex: index,
            AdapterDescription: "CPU",
            VendorName: "Generic",
            DedicatedVramMb: 0,
            SharedMemoryMb: 0,
            SupportedProviders: cpuProviders,
            HardwareBindingKey: _bindingIdentityProvider?.CreateBindingKey("linux:cpu")));

        return entries;
    }

    private IReadOnlyList<ExecutionProviderKind> BuildAmdSupportedProviders()
    {
        var providers = new List<ExecutionProviderKind> { ExecutionProviderKind.Cpu, ExecutionProviderKind.Vulkan };
        // With the ROCm MIGraphX runtime present, the LinML catalog's plugin EP can serve MIGraphX
        // even before it is installed; bootstrap installs or falls back to CPU.
        if (_hasMigraphx())
        {
            providers.Insert(0, ExecutionProviderKind.Migraphx);
        }

        return providers;
    }
}
