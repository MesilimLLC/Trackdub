#if WINDOWS
using System.Diagnostics;
using System.Reflection;
using System.Security.Cryptography;

namespace Trackdub.Composition.Tests;

/// <summary>
/// ADR-0017 layout guard. The application loads Windows ML's ONNX Runtime and the inference worker
/// loads the stock CUDA build, so the two must never share an <c>onnxruntime.dll</c> or a managed
/// <c>Microsoft.ML.OnnxRuntime.dll</c>. The worker's project strips Windows ML's copies out of its
/// own output with several MSBuild targets; nothing else notices when one of them stops working.
/// Expected hashes come from the <c>Trackdub.NativePair</c> assembly metadata the build stamps
/// from the restored packages, so no NuGet cache lookup is needed here.
/// </summary>
public sealed class OrtOutputLayoutTests
{
    private const string Rid = "win-x64";
    private const string NativeSlot = "runtimes\\" + Rid + "\\native";
    private static readonly string[] ProviderDlls =
        ["onnxruntime_providers_cuda.dll", "onnxruntime_providers_tensorrt.dll", "onnxruntime_providers_shared.dll"];

    private static readonly string AppRoot = AppContext.BaseDirectory;
    private static readonly string WorkerRoot = Path.Join(AppRoot, "inference-worker");

    private sealed record OrtBuild(string PackageVersion, string NativeVersion, string Sha256);

    [Fact]
    public void Application_loads_only_the_Windows_ML_runtime()
    {
        OrtBuild windowsMl = RequireBuild("WindowsML");

        foreach (string native in NativeCopies(AppRoot))
        {
            AssertNativeMatches(native, windowsMl, "Windows ML (CopyWinMlAssetsToOutput)");
        }

        Assert.True(File.Exists(Path.Join(AppRoot, "DirectML.dll")), "Windows ML's DirectML.dll is missing from the application root.");
        Assert.True(File.Exists(Path.Join(AppRoot, "Microsoft.Windows.AI.MachineLearning.dll")),
            "Microsoft.Windows.AI.MachineLearning.dll is missing from the application root.");

        string[] providers = Directory.EnumerateFiles(AppRoot, "onnxruntime_providers_*.dll", SearchOption.AllDirectories)
            .Where(path => !IsUnder(WorkerRoot, path))
            .ToArray();
        Assert.True(providers.Length == 0,
            $"Stock CUDA/TensorRT provider DLLs belong under inference-worker\\ only: {string.Join(", ", providers)}");
    }

    [Fact]
    public void Worker_loads_only_the_stock_CUDA_runtime()
    {
        OrtBuild stock = RequireBuild("Stock");

        Assert.True(File.Exists(Path.Join(WorkerRoot, "Trackdub.InferenceWorker.exe")),
            $"Trackdub.InferenceWorker.exe was not shipped under {WorkerRoot} (AddInferenceWorkerToOutputItems).");

        foreach (string native in NativeCopies(WorkerRoot))
        {
            AssertNativeMatches(native, stock, "the stock GPU package (UseOrtGpuRuntimeAtRoot)");
        }

        // ORT resolves provider DLLs relative to the runtime it loaded, so each copy needs its own.
        foreach (string directory in new[] { WorkerRoot, Path.Join(WorkerRoot, NativeSlot) })
        {
            foreach (string provider in ProviderDlls)
            {
                Assert.True(File.Exists(Path.Join(directory, provider)), $"{provider} is missing beside the worker's onnxruntime.dll in {directory}.");
            }
        }

        Version binding = ManagedOrtVersion(WorkerRoot);
        Version expected = Version.Parse(stock.PackageVersion);
        Assert.True(binding.Major == expected.Major && binding.Minor == expected.Minor && binding.Build == expected.Build,
            $"The worker's Microsoft.ML.OnnxRuntime.dll is {binding}, expected the stock {expected} binding (Windows ML's is 0.0.0.0).");

        string[] windowsMlPayload = Directory.EnumerateFiles(WorkerRoot, "*.dll", SearchOption.AllDirectories)
            .Where(path => Path.GetFileName(path) is "DirectML.dll" or "Microsoft.Windows.AI.MachineLearning.dll")
            .ToArray();
        Assert.True(windowsMlPayload.Length == 0, $"The worker must not carry the Windows ML runtime: {string.Join(", ", windowsMlPayload)}");
    }

    [Fact]
    public void Application_and_worker_do_not_share_ORT_files()
    {
        RequireBuild("WindowsML");
        string appManaged = Path.Join(AppRoot, "Microsoft.ML.OnnxRuntime.dll");
        string workerManaged = Path.Join(WorkerRoot, "Microsoft.ML.OnnxRuntime.dll");
        Assert.NotEqual(Sha256(appManaged), Sha256(workerManaged));
        Assert.NotEqual(ManagedOrtVersion(AppRoot), ManagedOrtVersion(WorkerRoot));

        Assert.NotEqual(Sha256(Path.Join(AppRoot, "onnxruntime.dll")), Sha256(Path.Join(WorkerRoot, "onnxruntime.dll")));
    }

    private static string[] NativeCopies(string root) =>
        [Path.Join(root, "onnxruntime.dll"), Path.Join(root, NativeSlot, "onnxruntime.dll")];

    private static void AssertNativeMatches(string path, OrtBuild expected, string source)
    {
        Assert.True(File.Exists(path), $"{path} is missing.");
        Assert.True(string.Equals(Sha256(path), expected.Sha256, StringComparison.OrdinalIgnoreCase),
            $"{path} is not the onnxruntime.dll from {source}.");
        string? version = FileVersionInfo.GetVersionInfo(path).ProductVersion;
        Assert.True(version?.StartsWith(expected.NativeVersion, StringComparison.Ordinal) == true,
            $"{path} reports product version '{version}', expected {expected.NativeVersion}.");
    }

    private static Version ManagedOrtVersion(string root) =>
        AssemblyName.GetAssemblyName(Path.Join(root, "Microsoft.ML.OnnxRuntime.dll")).Version!;

    private static string Sha256(string path)
    {
        using FileStream stream = File.OpenRead(path);
        return Convert.ToHexString(SHA256.HashData(stream));
    }

    private static bool IsUnder(string directory, string path) =>
        path.StartsWith(directory + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase);

    private static OrtBuild RequireBuild(string flavor)
    {
        OrtBuild[] builds = Assembly.Load("Trackdub.Inference.Onnx")
            .GetCustomAttributes<AssemblyMetadataAttribute>()
            .Where(attribute => attribute.Key == "Trackdub.NativePair" && attribute.Value is not null)
            .Select(attribute => attribute.Value!.Split('|'))
            .Where(parts => parts.Length == 8 && parts[0] == flavor && parts[5] == Rid)
            .Select(parts => new OrtBuild(parts[1], parts[2], parts[6]))
            .Distinct()
            .ToArray();

        // The DNNL flavor disables the stamp and ships no worker, so it has no layout to check.
        Assert.SkipWhen(builds.Length == 0 && !Directory.Exists(WorkerRoot), "No native pair metadata and no inference worker: not a Windows ML + worker build.");
        Assert.True(builds.Length == 1, $"Expected one {flavor} {Rid} Trackdub.NativePair entry in Trackdub.Inference.Onnx, found {builds.Length}.");
        return builds[0];
    }
}
#endif
