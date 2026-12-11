using System.Reflection.PortableExecutable;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Trackdub.Infrastructure.ModelOptimization;

/// <summary>
/// Turns a checked-in Olive recipe (resources/olive-recipes) into a runnable one: resolves the
/// ${MODEL_ROOT} / ${TRT_RTX_EP_PATH} placeholders the recipes share with tools/olive/Validate-*.ps1.
/// </summary>
internal static partial class OliveRecipePreparation
{
    public const string ModelRootPlaceholder = "MODEL_ROOT";
    public const string TrtRtxEpPathPlaceholder = "TRT_RTX_EP_PATH";
    public const string TrtRtxEpDirectoryEnvironmentVariable = "TRACKDUB_TRT_RTX_EP_DIR";
    public const string PruneScriptResourceName = "Trackdub.Infrastructure.ModelOptimization.prune_attention_outputs.py";

    private const string TrtRtxPluginFileNameWindows = "onnxruntime_providers_nv_tensorrt_rtx.dll";
    private const string TrtRtxPluginFileNameLinux = "libonnxruntime_providers_nv_tensorrt_rtx.so";

    [GeneratedRegex(@"\$\{([A-Z0-9_]+)\}")]
    private static partial Regex PlaceholderPattern();

    public static IReadOnlySet<string> FindPlaceholders(string recipeText) =>
        PlaceholderPattern().Matches(recipeText).Select(match => match.Groups[1].Value).ToHashSet(StringComparer.Ordinal);

    /// <summary>
    /// Substitutes placeholders inside JSON string literals. Values are written with forward
    /// slashes and JSON-escaped so Windows paths stay valid JSON.
    /// </summary>
    public static string ResolvePlaceholders(string recipeText, IReadOnlyDictionary<string, string> values) =>
        PlaceholderPattern().Replace(recipeText, match =>
        {
            string name = match.Groups[1].Value;
            if (!values.TryGetValue(name, out string? value))
            {
                throw new InvalidOperationException($"Olive recipe placeholder '${{{name}}}' has no value.");
            }

            string encoded = JsonSerializer.Serialize(value.Replace('\\', '/'));
            return encoded[1..^1];
        });

    /// <summary>
    /// Mirrors TensorRtRtxPluginLocator's order minus the Studio setting: TRACKDUB_TRT_RTX_EP_DIR, then
    /// the installed bundle under &lt;UserDataRoot&gt;/Providers/trt-rtx/&lt;version&gt;/&lt;cuda&gt;/&lt;rid&gt;
    /// (newest version first).
    /// </summary>
    public static string? FindTrtRtxProviderLibrary(
        string userDataRoot,
        Func<string, string?> getEnvironmentVariable,
        FileInfo? consumerExecutable = null)
    {
        if (!OperatingSystem.IsWindows() && !OperatingSystem.IsLinux()) return null;

        string fileName = OperatingSystem.IsWindows() ? TrtRtxPluginFileNameWindows : TrtRtxPluginFileNameLinux;

        string? environmentDirectory = getEnvironmentVariable(TrtRtxEpDirectoryEnvironmentVariable);
        if (!string.IsNullOrWhiteSpace(environmentDirectory))
        {
            string candidate = Path.Join(environmentDirectory, fileName);
            return File.Exists(candidate) ? Path.GetFullPath(candidate) : null;
        }

        // The plugin is loaded by the Olive child, which may be any olive on PATH, so the bundle
        // must match that executable's architecture rather than this process's or the OS's.
        string? runtimeIdentifier = TrtRtxRuntimeIdentifier(consumerExecutable);
        DirectoryInfo providersRoot = new(Path.Join(userDataRoot, "Providers", "trt-rtx"));
        return runtimeIdentifier is not null && providersRoot.Exists
            ? FindInstalledTrtRtxLibrary(providersRoot, cudaDirectory => Path.Join(cudaDirectory, runtimeIdentifier, fileName))
            : null;
    }

    private static string? FindInstalledTrtRtxLibrary(DirectoryInfo providersRoot, Func<string, string> libraryInCudaDirectory) =>
        Directory.EnumerateDirectories(providersRoot.FullName)
            .OrderByDescending(directory => Version.TryParse(Path.GetFileName(directory), out Version? version) ? version : new Version(0, 0))
            .SelectMany(Directory.EnumerateDirectories)
            .Select(libraryInCudaDirectory)
            .FirstOrDefault(File.Exists);

    public static string? TrtRtxRuntimeIdentifier(FileInfo? consumerExecutable = null)
    {
        if (OperatingSystem.IsWindows() && ReadPeMachine(consumerExecutable) is Machine machine)
        {
            return machine switch
            {
                Machine.Amd64 => "win-x64",
                Machine.Arm64 => "win-arm64",
                _ => null
            };
        }

        // No readable consumer image (a Linux script, or no consumer named): the installer's
        // OS-architecture RID, which is also what a host-native interpreter loads.
        try
        {
            return Trackdub.Contracts.ApplicationContracts.TensorRtRtxCudaVariantResolver.ResolveRuntimeIdentifier();
        }
        catch (PlatformNotSupportedException)
        {
            return null;
        }
    }

    private static Machine? ReadPeMachine(FileInfo? executable)
    {
        if (executable is not { Exists: true })
        {
            return null;
        }

        try
        {
            using FileStream stream = executable.OpenRead();
            return new PEHeaders(stream).CoffHeader.Machine;
        }
        catch (Exception ex) when (ex is BadImageFormatException or IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    public static string? GetInputModelPath(JsonNode recipe) =>
        recipe["input_model"]?["model_path"] is JsonValue value && value.TryGetValue(out string? path) ? path : null;

    public static void SetInputModelPath(JsonNode recipe, string modelPath) =>
        recipe["input_model"]!["model_path"] = modelPath.Replace('\\', '/');

    public static string ExtractPruneScript(string directory)
    {
        using Stream stream = typeof(OliveRecipePreparation).Assembly.GetManifestResourceStream(PruneScriptResourceName)
            ?? throw new InvalidOperationException($"Embedded resource '{PruneScriptResourceName}' is missing.");
        string scriptPath = Path.Join(directory, "prune_attention_outputs.py");
        using FileStream file = File.Create(scriptPath);
        stream.CopyTo(file);
        return scriptPath;
    }
}
