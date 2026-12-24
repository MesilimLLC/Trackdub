using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json;
using Trackdub.Composition;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Benchmarks.Portable;

/// <summary>
/// Discovers host CPU, memory, OS, GPU/NPU devices, drivers, runtime versions,
/// available execution providers, and dynamic model catalog counts.
/// </summary>
public static class PortableProbeRunner
{
    public const string Usage =
        "probe [--output <file.json>] [--format console|json|both]";

    public static async Task<int> RunAsync(
        string[] args,
        TextWriter output,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(args);
        ArgumentNullException.ThrowIfNull(output);
        ArgumentNullException.ThrowIfNull(error);

        string? outputPath = null;
        ReportFormat format = ReportFormat.Console;

        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            if (arg is "--help" or "-h")
            {
                output.WriteLine(Usage);
                return 0;
            }

            if (i + 1 >= args.Length)
            {
                error.WriteLine($"Missing value for {arg}.");
                return 1;
            }

            string value = args[++i];
            switch (arg)
            {
                case "--output":
                    outputPath = value;
                    break;
                case "--format":
                    if (!Enum.TryParse(value, ignoreCase: true, out format))
                    {
                        error.WriteLine($"Unknown format '{value}'. Expected console, json, or both.");
                        return 1;
                    }
                    break;
                default:
                    error.WriteLine($"Unknown option '{arg}'.");
                    return 1;
            }
        }

        PortableProbeReport report = await CaptureAsync(cancellationToken).ConfigureAwait(false);

        if (!string.IsNullOrWhiteSpace(outputPath))
        {
            string fullPath = Path.GetFullPath(outputPath);
            string? parent = Path.GetDirectoryName(fullPath);
            if (!string.IsNullOrEmpty(parent))
            {
                Directory.CreateDirectory(parent);
            }

            string json = JsonSerializer.Serialize(report, PortableBenchmarkJson.Options);
            await File.WriteAllTextAsync(fullPath, json, cancellationToken).ConfigureAwait(false);
        }

        if (format is ReportFormat.Json or ReportFormat.Both && string.IsNullOrWhiteSpace(outputPath))
        {
            output.WriteLine(JsonSerializer.Serialize(report, PortableBenchmarkJson.Options));
        }

        if (format is ReportFormat.Console or ReportFormat.Both)
        {
            WriteConsoleSummary(report, output, outputPath);
        }

        return 0;
    }

    public static async Task<PortableProbeReport> CaptureAsync(CancellationToken cancellationToken)
    {
        IReadOnlyList<DeviceEntry> devices = await EnumerateDevicesBestEffortAsync(cancellationToken)
            .ConfigureAwait(false);

        string? gpuDriverVersion = null;
        try
        {
            HardwareProfile profile = await new MachineHardwareProfileProvider()
                .GetCurrentAsync(cancellationToken)
                .ConfigureAwait(false);
            gpuDriverVersion = profile.GpuDriverVersion;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            // Driver version is optional diagnostic evidence.
        }

        Dictionary<string, string> runtimeVersions = BenchmarkRuntimeVersions.Capture();
        runtimeVersions.TryGetValue("Microsoft.ML.OnnxRuntime", out string? ortVersion);
        runtimeVersions.TryGetValue("Microsoft.ML.OnnxRuntimeGenAI", out string? genAiVersion);
        if (genAiVersion is null)
        {
            runtimeVersions.TryGetValue("Microsoft.ML.OnnxRuntimeGenAI.Managed", out genAiVersion);
        }

        PortableDeviceRecord[] deviceRecords = devices
            .Select(d => new PortableDeviceRecord
            {
                Kind = d.Kind.ToString(),
                DeviceIndex = d.DeviceIndex,
                Name = d.AdapterDescription,
                Vendor = d.VendorName,
                DedicatedVramMb = d.Kind == DeviceKind.Cpu ? null : d.DedicatedVramMb,
                SharedMemoryMb = d.Kind == DeviceKind.Cpu ? null : d.SharedMemoryMb,
                DriverVersion = d.Kind is DeviceKind.DiscreteGpu or DeviceKind.IntegratedGpu ? gpuDriverVersion : null,
                SupportedProviders = d.SupportedProviders.Select(p => p.ToString()).ToArray(),
            })
            .ToArray();

        string[] providers = deviceRecords
            .SelectMany(d => d.SupportedProviders)
            .Append(ExecutionProviderKind.Cpu.ToString())
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .Order(StringComparer.OrdinalIgnoreCase)
            .ToArray();

        int? modelCount = null;
        int? stageCount = null;
        Dictionary<string, int>? modelsByStage = null;
        if (BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out _) &&
            registry is not null)
        {
            modelsByStage = registry.Entries
                .GroupBy(e => e.Task, StringComparer.OrdinalIgnoreCase)
                .OrderBy(g => g.Key, StringComparer.OrdinalIgnoreCase)
                .ToDictionary(g => g.Key, g => g.Count(), StringComparer.OrdinalIgnoreCase);
            modelCount = registry.Entries.Count;
            stageCount = modelsByStage.Count;
        }

        return new PortableProbeReport
        {
            TimestampUtc = DateTimeOffset.UtcNow,
            GitRevision = ResolveSourceRevision(),
            CpuModel = BenchmarkHardwareInfo.GetCpuName(),
            LogicalProcessors = Environment.ProcessorCount,
            TotalSystemRamMb = BenchmarkHardwareInfo.GetTotalMemoryMb(),
            OsDescription = RuntimeInformation.OSDescription,
            OsPlatform = ResolveOsPlatform(),
            Architecture = RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant(),
            DotNetVersion = Environment.Version.ToString(),
            OnnxRuntimeVersion = ortVersion,
            OnnxRuntimeGenAiVersion = genAiVersion,
            GpuDriverVersion = gpuDriverVersion,
            Devices = deviceRecords,
            AvailableProviders = providers,
            CatalogModelCount = modelCount,
            CatalogStageCount = stageCount,
            CatalogModelsByStage = modelsByStage,
        };
    }

    internal static string ResolveOsPlatform()
    {
        if (OperatingSystem.IsWindows()) return "windows";
        if (OperatingSystem.IsLinux()) return "linux";
        if (OperatingSystem.IsMacOS()) return "macos";
        return "unknown";
    }

    internal static string? ResolveSourceRevision()
    {
        try
        {
            Assembly? inferenceAssembly = AppDomain.CurrentDomain.GetAssemblies()
                .FirstOrDefault(a => string.Equals(a.GetName().Name, "Trackdub.Inference.Onnx", StringComparison.Ordinal));
            string? revision = inferenceAssembly?.GetCustomAttributes<AssemblyMetadataAttribute>()
                .FirstOrDefault(a => string.Equals(a.Key, "TrackdubSourceRevision", StringComparison.Ordinal))
                ?.Value;
            if (!string.IsNullOrWhiteSpace(revision))
            {
                return revision;
            }

            string? infoVersion = typeof(PortableProbeRunner).Assembly
                .GetCustomAttribute<AssemblyInformationalVersionAttribute>()
                ?.InformationalVersion;
            if (!string.IsNullOrWhiteSpace(infoVersion))
            {
                int plusIndex = infoVersion.IndexOf('+');
                return plusIndex >= 0 && plusIndex + 1 < infoVersion.Length
                    ? infoVersion[(plusIndex + 1)..]
                    : infoVersion;
            }
        }
        catch (Exception)
        {
            // Revision metadata is optional provenance.
        }

        return null;
    }

    internal static async Task<IReadOnlyList<DeviceEntry>> EnumerateDevicesBestEffortAsync(
        CancellationToken cancellationToken)
    {
        try
        {
            return await DeviceEnumeratorFactory.Create()
                .GetDevicesAsync(cancellationToken)
                .ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return [];
        }
    }

    private static void WriteConsoleSummary(PortableProbeReport report, TextWriter output, string? outputPath)
    {
        output.WriteLine($"Portable Probe ({report.OsPlatform}/{report.Architecture})");
        output.WriteLine($"  CPU: {report.CpuModel} ({report.LogicalProcessors} logical processors)");
        output.WriteLine($"  RAM: {report.TotalSystemRamMb} MB");
        output.WriteLine($"  OS: {report.OsDescription}");
        output.WriteLine($"  .NET: {report.DotNetVersion} | ORT: {report.OnnxRuntimeVersion ?? "unloaded"} | GenAI: {report.OnnxRuntimeGenAiVersion ?? "unloaded"}");
        output.WriteLine($"  Git revision: {report.GitRevision ?? "unknown"}");
        output.WriteLine($"  Available providers: {string.Join(", ", report.AvailableProviders)}");
        foreach (PortableDeviceRecord device in report.Devices)
        {
            string mem = device.DedicatedVramMb.HasValue
                ? $"{device.DedicatedVramMb} MB dedicated + {device.SharedMemoryMb ?? 0} MB shared"
                : "system RAM";
            output.WriteLine($"  Device [{device.Kind} #{device.DeviceIndex}]: {device.Name} ({device.Vendor}) - {mem}");
        }
        if (report.CatalogModelCount.HasValue)
        {
            output.WriteLine($"  Catalog: {report.CatalogModelCount} models across {report.CatalogStageCount} stages");
        }
        if (!string.IsNullOrWhiteSpace(outputPath))
        {
            output.WriteLine($"  Probe report written to: {outputPath}");
        }
    }
}
