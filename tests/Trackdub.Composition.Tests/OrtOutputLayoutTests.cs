#if WINDOWS
using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using Trackdub.Inference.Onnx.Runtime;

namespace Trackdub.Composition.Tests;

/// <summary>
/// ADR-0017 layout guard. The application loads Windows ML's ONNX Runtime and the inference worker
/// loads the stock CUDA build, so the two must never share an <c>onnxruntime.dll</c> or a managed
/// <c>Microsoft.ML.OnnxRuntime.dll</c>. The worker's project strips Windows ML's copies out of its
/// own output with several MSBuild targets; nothing else notices when one of them stops working.
/// Expected hashes come from the <c>Trackdub.NativePair</c> assembly metadata the build stamps
/// from the restored packages, so no NuGet cache lookup is needed here. Each output folder has its
/// own compile of <c>Trackdub.Inference.Onnx</c>, and therefore its own stamp.
/// </summary>
public sealed class OrtOutputLayoutTests
{
    private static readonly string Rid = RuntimeInformation.ProcessArchitecture == Architecture.Arm64 ? "win-arm64" : "win-x64";
    private static readonly string NativeSlot = "runtimes\\" + Rid + "\\native\\";
    private const string NativeOrt = "onnxruntime.dll";
    private const string NativeGenAi = "onnxruntime-genai.dll";
    private const string ManagedOrt = "Microsoft.ML.OnnxRuntime.dll";
    private static readonly string[] GenAiNatives = [NativeGenAi, "onnxruntime-genai-cuda.dll"];
    private static readonly string[] ProviderDlls =
        ["onnxruntime_providers_cuda.dll", "onnxruntime_providers_tensorrt.dll", "onnxruntime_providers_shared.dll"];

    private static readonly OutputFolder App = new()
    {
        Root = AppContext.BaseDirectory,
        OrtFlavor = "WindowsML",
        GenAiFlavor = "WinML",
        OrtSource = "Windows ML (CopyWinMlAssetsToOutput)",
    };

    private static readonly OutputFolder Worker = new()
    {
        Root = Path.Join(AppContext.BaseDirectory, "inference-worker"),
        OrtFlavor = "Stock",
        GenAiFlavor = "Cuda",
        OrtSource = "the stock GPU package (UseOrtGpuRuntimeAtRoot)",
    };

    [Fact]
    public void Application_loads_only_the_Windows_ML_runtime()
    {
        AssertOrtNatives(App);

        Assert.True(File.Exists(App.At("DirectML.dll")), "Windows ML's DirectML.dll is missing from the application root.");
        Assert.True(File.Exists(App.At("Microsoft.Windows.AI.MachineLearning.dll")),
            "Microsoft.Windows.AI.MachineLearning.dll is missing from the application root.");

        string[] providers = Directory.EnumerateFiles(App.Root, "onnxruntime_providers_*.dll", SearchOption.AllDirectories)
            .Where(path => !path.StartsWith(Worker.Root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
            .ToArray();
        Assert.True(providers.Length == 0,
            $"Stock CUDA/TensorRT provider DLLs belong under inference-worker\\ only: {string.Join(", ", providers)}");
    }

    [Fact]
    public void Worker_loads_only_the_stock_CUDA_runtime()
    {
        Assert.SkipUnless(Rid == "win-x64", "The stock CUDA worker native payload is provided for Windows x64.");

        AssertOrtNatives(Worker);

        Assert.True(File.Exists(Worker.At("Trackdub.InferenceWorker.exe")),
            $"Trackdub.InferenceWorker.exe was not shipped under {Worker.Root} (AddInferenceWorkerToOutputItems).");

        // ORT resolves provider DLLs relative to the runtime it loaded, so each copy needs its own.
        string[] missing = ProviderDlls.Concat(ProviderDlls.Select(provider => NativeSlot + provider))
            .Where(relative => !File.Exists(Worker.At(relative)))
            .ToArray();
        Assert.True(missing.Length == 0, $"Provider DLLs missing beside the worker's onnxruntime.dll: {string.Join(", ", missing)}");

        Version binding = Worker.ManagedOrtVersion;
        Version expected = Version.Parse(RequireOrt(Worker).OrtPackageVersion);
        Assert.True(binding.Major == expected.Major && binding.Minor == expected.Minor && binding.Build == expected.Build,
            $"The worker's {ManagedOrt} is {binding}, expected the stock {expected} binding (Windows ML's is 0.0.0.0).");

        string[] windowsMlPayload = Directory.EnumerateFiles(Worker.Root, "*.dll", SearchOption.AllDirectories)
            .Where(path => Path.GetFileName(path) is "DirectML.dll" or "Microsoft.Windows.AI.MachineLearning.dll")
            .ToArray();
        Assert.True(windowsMlPayload.Length == 0, $"The worker must not carry the Windows ML runtime: {string.Join(", ", windowsMlPayload)}");
    }

    [Fact]
    public void Application_GenAI_pairs_with_the_Windows_ML_runtime()
    {
        AssertGenAiPair(App);
    }

    [Fact]
    public void Worker_GenAI_pairs_with_the_stock_CUDA_runtime()
    {
        Assert.SkipUnless(Rid == "win-x64", "The stock CUDA worker native payload is provided for Windows x64.");

        AssertGenAiPair(Worker);

        // deps.json lists the runtimes slot for the CUDA package, so it must hold that build too.
        Array.ForEach(GenAiNatives, AssertWorkerSlotMatchesRoot);
    }

    private static void AssertWorkerSlotMatchesRoot(string native)
    {
        string root = Worker.At(native);
        string slot = Worker.At(NativeSlot + native);
        Assert.True(File.Exists(root), $"{root} is missing.");
        Assert.True(File.Exists(slot) && GenAiNativeRuntimeSelection.HashFile(slot) == GenAiNativeRuntimeSelection.HashFile(root),
            $"{slot} is not the CUDA build at the worker root. An incremental build can keep a stale Windows ML copy; delete it and rebuild.");
    }

    [Fact]
    public void Application_and_worker_do_not_share_ORT_files()
    {
        Assert.SkipUnless(Rid == "win-x64", "The stock CUDA worker native payload is provided for Windows x64.");

        RequireOrt(App);

        Assert.NotEqual(GenAiNativeRuntimeSelection.HashFile(App.At(ManagedOrt)), GenAiNativeRuntimeSelection.HashFile(Worker.At(ManagedOrt)));
        Assert.NotEqual(App.ManagedOrtVersion, Worker.ManagedOrtVersion);
        Assert.NotEqual(GenAiNativeRuntimeSelection.HashFile(App.At(NativeOrt)), GenAiNativeRuntimeSelection.HashFile(Worker.At(NativeOrt)));
    }

    private static void AssertOrtNatives(OutputFolder folder)
    {
        NativePairManifest expected = RequireOrt(folder);

        foreach (string path in new[] { folder.At(NativeOrt), folder.At(NativeSlot + NativeOrt) })
        {
            Assert.True(File.Exists(path), $"{path} is missing.");
            Assert.True(string.Equals(GenAiNativeRuntimeSelection.HashFile(path), expected.OrtSha256, StringComparison.OrdinalIgnoreCase),
                $"{path} is not the onnxruntime.dll from {folder.OrtSource}.");
            string? version = FileVersionInfo.GetVersionInfo(path).ProductVersion;
            Assert.True(version?.StartsWith(expected.OrtVersion, StringComparison.Ordinal) == true,
                $"{path} reports product version '{version}', expected {expected.OrtVersion}.");
        }
    }

    // Uses the runtime's own search order and pairing rule, so this fails when the process would.
    private static void AssertGenAiPair(OutputFolder folder)
    {
        RequireOrt(folder);

        string? genAi = GenAiNativeRuntimeSelection.FindCandidate(folder.Root, folder.Root, Rid, NativeGenAi);
        NativePairVerification result = GenAiNativeRuntimeSelection.Verify(folder.At(NativeOrt), genAi, Rid, StampsFor(folder));

        Assert.True(result.Status == NativePairStatus.Compatible,
            $"{folder.Root}: GenAI native pair {result.Status}. {result.Detail} ORT='{result.OrtPath}', GenAI='{result.GenAiPath}'.");
        Assert.Equal(folder.OrtFlavor, result.Pair!.OrtFlavor);
        Assert.Equal(folder.GenAiFlavor, result.Pair.GenAiFlavor);
    }

    private static NativePairManifest[] Stamps(Assembly assembly) =>
        assembly.GetCustomAttributes<AssemblyMetadataAttribute>()
            .Where(attribute => attribute.Key == "Trackdub.NativePair" && attribute.Value is not null)
            .Select(attribute => attribute.Value!.Split('|'))
            .Where(parts => parts.Length == 8)
            .Select(parts => new NativePairManifest(parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], parts[6], parts[7]))
            .ToArray();

    // Each output folder has its own compile of Trackdub.Inference.Onnx, so read that folder's stamps.
    private static NativePairManifest[] StampsFor(OutputFolder folder)
    {
        if (folder.Root == App.Root)
        {
            return Stamps(typeof(GenAiNativeRuntimeSelection).Assembly);
        }

        string assembly = folder.At("Trackdub.Inference.Onnx.dll");
        return File.Exists(assembly) ? Stamps(Assembly.LoadFile(assembly)) : [];
    }

    private static NativePairManifest RequireOrt(OutputFolder folder)
    {
        NativePairManifest[] matches = StampsFor(folder)
            .Where(stamp => stamp.OrtFlavor == folder.OrtFlavor && stamp.Rid == Rid)
            .ToArray();

        // The DNNL flavor disables the stamp and ships no worker, so it has no layout to check.
        Assert.SkipWhen(matches.Length == 0 && !Directory.Exists(Worker.Root), "No native pair metadata and no inference worker: not a Windows ML + worker build.");
        Assert.True(folder.Root == App.Root || File.Exists(folder.At("Trackdub.Inference.Onnx.dll")),
            $"Trackdub.Inference.Onnx.dll is missing from {folder.Root}; the worker may not have been built.");
        int builds = matches.Select(stamp => (stamp.OrtPackageVersion, stamp.OrtVersion, stamp.OrtSha256)).Distinct().Count();
        Assert.True(builds == 1,
            $"Trackdub.Inference.Onnx names {builds} {folder.OrtFlavor} {Rid} ONNX Runtime builds in Trackdub.NativePair; expected one.");
        return matches[0];
    }

    private sealed class OutputFolder
    {
        public required string Root { get; init; }
        public required string OrtFlavor { get; init; }
        public required string GenAiFlavor { get; init; }
        public required string OrtSource { get; init; }
        public Version ManagedOrtVersion => AssemblyName.GetAssemblyName(At(ManagedOrt)).Version!;

        public string At(string relativePath) => Path.Join(Root, relativePath);
    }
}
#endif
