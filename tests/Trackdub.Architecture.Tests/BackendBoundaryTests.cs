using System.Text.Json;
using System.Xml.Linq;

namespace Trackdub.Architecture.Tests;

/// <summary>
/// Enforces the Phase 2 backend-isolation contract:
/// <list type="bullet">
///   <item>Native backend projects reference only neutral projects and never depend on ONNX or <c>Trackdub.InferenceWorker</c>, directly or transitively.</item>
///   <item><c>Trackdub.Inference.Onnx</c> and <c>Trackdub.InferenceWorker</c> never depend on the native backends.</item>
///   <item>Neutral inference and native projects carry no ONNX/WinML packages or namespaces.</item>
///   <item>Apple tests and worker clients (when added) remain ONNX-free.</item>
///   <item>Routing and macOS UMA/device-probe seams remain in neutral <c>Trackdub.Inference</c>.</item>
///   <item>Cloud hosts exclude the native backends transitively.</item>
///   <item>Native backend lock files cover portable RIDs with no ONNX graph entries.</item>
/// </list>
/// </summary>
public sealed class BackendBoundaryTests
{
    private static readonly string[] ForbiddenOnnxIdentifiers =
    [
        "Trackdub.Inference.Onnx",
        "Trackdub.InferenceWorker",
        "Trackdub.OnnxRuntime",
        "Microsoft.ML.OnnxRuntime",
        "Microsoft.Windows.AI.MachineLearning",
    ];

    private static readonly string[] RequiredPortableRids =
    [
        "win-x64",
        "win-arm64",
        "linux-x64",
        "linux-arm64",
        "osx-x64",
        "osx-arm64",
    ];

    [Theory]
    [InlineData("Trackdub.Inference.Apple")]
    [InlineData("Trackdub.Inference.Ggml")]
    [InlineData("Trackdub.Inference.OpenVino")]
    public void NativeBackend_ReferencesOnlyNeutralProjectsAndExcludesOnnxTransitively(string projectName)
    {
        string repoRoot = FindRepoRoot();
        Dictionary<string, HashSet<string>> graph = ReadAllProjectDependencies(Path.Join(repoRoot, "src"));

        bool hasProject = graph.TryGetValue(projectName, out HashSet<string>? dependencies);
        Assert.True(hasProject, $"Expected native backend project {projectName}.");
        Assert.NotNull(dependencies);
        Assert.Equal(
            ["Trackdub.Contracts", "Trackdub.Domain", "Trackdub.Inference"],
            dependencies.OrderBy(x => x, StringComparer.Ordinal).ToArray());

        HashSet<string> closure = CollectTransitiveDependencies(graph, projectName);
        Assert.DoesNotContain("Trackdub.Inference.Onnx", closure);
        Assert.DoesNotContain("Trackdub.InferenceWorker", closure);
        Assert.DoesNotContain("Trackdub.OnnxRuntime.Dnnl.Native", closure);
    }

    [Theory]
    [InlineData("Trackdub.Inference.Onnx")]
    [InlineData("Trackdub.InferenceWorker")]
    public void OnnxProjects_DoNotDependOnNativeBackendsTransitively(string projectName)
    {
        string repoRoot = FindRepoRoot();
        Dictionary<string, HashSet<string>> graph = ReadAllProjectDependencies(Path.Join(repoRoot, "src"));

        Assert.True(graph.ContainsKey(projectName), $"Expected project '{projectName}'.");
        HashSet<string> closure = CollectTransitiveDependencies(graph, projectName);
        Assert.DoesNotContain("Trackdub.Inference.Apple", closure);
        Assert.DoesNotContain("Trackdub.Inference.Ggml", closure);
        Assert.DoesNotContain("Trackdub.Inference.OpenVino", closure);
    }

    [Theory]
    [InlineData("Trackdub.Inference")]
    [InlineData("Trackdub.Inference.Apple")]
    [InlineData("Trackdub.Inference.Ggml")]
    [InlineData("Trackdub.Inference.OpenVino")]
    public void NeutralAndNativeProjects_CarryNoOnnxPackagesOrNamespaces(string projectName)
    {
        string repoRoot = FindRepoRoot();
        string projectDir = Path.Join(repoRoot, "src", projectName);
        string csprojPath = Path.Join(projectDir, $"{projectName}.csproj");
        XDocument doc = XDocument.Load(csprojPath);

        string[] packageIncludes = doc.Descendants("PackageReference")
            .Select(e => e.Attribute("Include")?.Value)
            .Where(v => !string.IsNullOrWhiteSpace(v))
            .Cast<string>()
            .ToArray();

        foreach (string package in packageIncludes)
        {
            Assert.DoesNotContain(
                ForbiddenOnnxIdentifiers,
                forbidden => package.Contains(forbidden, StringComparison.OrdinalIgnoreCase));
        }

        if (projectName != "Trackdub.Inference")
        {
            Assert.Empty(packageIncludes);
        }

        foreach (string csFile in Directory.EnumerateFiles(projectDir, "*.cs", SearchOption.AllDirectories))
        {
            string relative = Path.GetRelativePath(projectDir, csFile).Replace('\\', '/');
            if (relative.StartsWith("obj/", StringComparison.OrdinalIgnoreCase) ||
                relative.StartsWith("bin/", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            string content = File.ReadAllText(csFile);
            foreach (string forbidden in ForbiddenOnnxIdentifiers)
            {
                Assert.False(
                    content.Contains($"using {forbidden}", StringComparison.Ordinal),
                    $"{relative} must not import forbidden namespace '{forbidden}'.");
            }
        }
    }

    [Fact]
    public void AppleTestsAndWorkers_ExcludeOnnxAndInferenceWorker()
    {
        string repoRoot = FindRepoRoot();
        Dictionary<string, HashSet<string>> srcGraph = ReadAllProjectDependencies(Path.Join(repoRoot, "src"));
        Dictionary<string, HashSet<string>> testGraph = ReadAllProjectDependencies(Path.Join(repoRoot, "tests"));
        var combined = new Dictionary<string, HashSet<string>>(srcGraph, StringComparer.Ordinal);
        foreach ((string name, HashSet<string> deps) in testGraph)
        {
            combined[name] = deps;
        }

        foreach (string appleProject in combined.Keys.Where(k =>
                     k.Contains("Apple", StringComparison.OrdinalIgnoreCase)))
        {
            HashSet<string> closure = CollectTransitiveDependencies(combined, appleProject);
            Assert.DoesNotContain("Trackdub.Inference.Onnx", closure);
            Assert.DoesNotContain("Trackdub.InferenceWorker", closure);
        }

        string workersAppleDir = Path.Join(repoRoot, "workers", "apple");
        if (Directory.Exists(workersAppleDir))
        {
            foreach (string file in Directory.EnumerateFiles(workersAppleDir, "*.*", SearchOption.AllDirectories)
                         .Where(f =>
                             f.EndsWith(".csproj", StringComparison.OrdinalIgnoreCase) ||
                             f.EndsWith(".swift", StringComparison.OrdinalIgnoreCase) ||
                             f.EndsWith(".cs", StringComparison.OrdinalIgnoreCase)))
            {
                string text = File.ReadAllText(file);
                Assert.DoesNotContain("Trackdub.Inference.Onnx", text, StringComparison.Ordinal);
                Assert.DoesNotContain("Trackdub.InferenceWorker", text, StringComparison.Ordinal);
            }
        }
    }

    [Fact]
    public void NeutralRoutingAndMacUmaSeams_LiveInTrackdubInferenceNotOnnx()
    {
        string repoRoot = FindRepoRoot();

        Assert.True(Directory.Exists(Path.Join(repoRoot, "src", "Trackdub.Inference", "Runtime", "Routing")));
        Assert.False(Directory.Exists(Path.Join(repoRoot, "src", "Trackdub.Inference.Onnx", "Runtime", "Routing")));

        Assert.True(File.Exists(Path.Join(repoRoot, "src", "Trackdub.Inference", "Pipelines", "Translation", "RoutedTranslationEngine.cs")));
        Assert.True(File.Exists(Path.Join(repoRoot, "src", "Trackdub.Inference", "Pipelines", "TextRefinement", "RoutedTextRefinementEngine.cs")));

        string planningDir = Path.Join(repoRoot, "src", "Trackdub.Inference", "Runtime", "Planning");
        string[] neutralMacFiles =
        [
            Path.Join(planningDir, "IMacUnifiedMemoryProbe.cs"),
            Path.Join(planningDir, "MacOsUnifiedMemoryProbe.cs"),
            Path.Join(planningDir, "MacDeviceEnumerator.cs"),
        ];

        foreach (string file in neutralMacFiles)
        {
            Assert.True(File.Exists(file), $"Expected neutral macOS probe/enumerator file: {file}");
            string text = File.ReadAllText(file);
            Assert.DoesNotContain("Trackdub.Inference.Onnx", text, StringComparison.Ordinal);
            Assert.DoesNotContain("Microsoft.ML.OnnxRuntime", text, StringComparison.Ordinal);
        }
    }

    [Theory]
    [InlineData("Trackdub.Api")]
    [InlineData("Trackdub.CloudJobAdapter")]
    public void CloudHosts_ExcludeNativeBackendsTransitively(string hostProject)
    {
        string repoRoot = FindRepoRoot();
        Dictionary<string, HashSet<string>> graph = ReadAllProjectDependencies(Path.Join(repoRoot, "src"));
        Assert.True(graph.ContainsKey(hostProject), $"Expected project '{hostProject}' in src graph.");
        HashSet<string> closure = CollectTransitiveDependencies(graph, hostProject);
        Assert.DoesNotContain("Trackdub.Inference.Apple", closure);
        Assert.DoesNotContain("Trackdub.Inference.Ggml", closure);
        Assert.DoesNotContain("Trackdub.Inference.OpenVino", closure);
    }

    [Theory]
    [InlineData("Trackdub.Inference.Apple")]
    [InlineData("Trackdub.Inference.Ggml")]
    [InlineData("Trackdub.Inference.OpenVino")]
    public void NativeBackend_LockFileCoversPortableRidsWithoutOnnxDependencies(string projectName)
    {
        string repoRoot = FindRepoRoot();
        string csprojPath = Path.Join(repoRoot, "src", projectName, $"{projectName}.csproj");
        string lockPath = Path.Join(repoRoot, "src", projectName, "packages.lock.json");

        XDocument csproj = XDocument.Load(csprojPath);
        string? targetFramework = csproj.Descendants("TargetFramework").FirstOrDefault()?.Value?.Trim();
        Assert.False(string.IsNullOrWhiteSpace(targetFramework), $"Expected <TargetFramework> in {projectName}.csproj.");
        string ridsText = csproj.Descendants("RuntimeIdentifiers").FirstOrDefault()?.Value ?? string.Empty;
        HashSet<string> declaredRids = ridsText
            .Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .ToHashSet(StringComparer.OrdinalIgnoreCase);

        foreach (string rid in RequiredPortableRids)
        {
            Assert.Contains(rid, declaredRids);
        }

        Assert.True(File.Exists(lockPath), $"Expected src/{projectName}/packages.lock.json.");
        string lockJson = File.ReadAllText(lockPath);
        foreach (string forbidden in ForbiddenOnnxIdentifiers)
        {
            Assert.DoesNotContain(forbidden, lockJson, StringComparison.OrdinalIgnoreCase);
        }

        using JsonDocument doc = JsonDocument.Parse(lockJson);
        JsonElement dependencies = doc.RootElement.GetProperty("dependencies");
        foreach (string rid in RequiredPortableRids)
        {
            Assert.True(
                dependencies.TryGetProperty($"{targetFramework}/{rid}", out _),
                $"Expected packages.lock.json RID target '{targetFramework}/{rid}'.");
        }
    }

    private static Dictionary<string, HashSet<string>> ReadAllProjectDependencies(string rootDir)
    {
        var graph = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);
        if (!Directory.Exists(rootDir))
        {
            return graph;
        }

        foreach (string csproj in Directory.EnumerateFiles(rootDir, "*.csproj", SearchOption.AllDirectories))
        {
            string name = Path.GetFileNameWithoutExtension(csproj);
            XDocument doc = XDocument.Load(csproj);
            var deps = new HashSet<string>(
                doc.Descendants("ProjectReference")
                    .Select(reference => reference.Attribute("Include")?.Value)
                    .Where(include => !string.IsNullOrWhiteSpace(include))
                    .Select(include => Path.GetFileNameWithoutExtension(include!.Replace('\\', '/'))),
                StringComparer.Ordinal);

            graph[name] = deps;
        }

        return graph;
    }

    private static HashSet<string> CollectTransitiveDependencies(
        Dictionary<string, HashSet<string>> graph,
        string root)
    {
        var visited = new HashSet<string>(StringComparer.Ordinal);
        var stack = new Stack<string>();
        if (graph.TryGetValue(root, out HashSet<string>? direct))
        {
            foreach (string dep in direct)
            {
                stack.Push(dep);
            }
        }

        while (stack.TryPop(out string? current))
        {
            if (!visited.Add(current))
            {
                continue;
            }

            if (graph.TryGetValue(current, out HashSet<string>? next))
            {
                foreach (string dep in next)
                {
                    stack.Push(dep);
                }
            }
        }

        return visited;
    }

    private static string FindRepoRoot()
    {
        string? dir = AppContext.BaseDirectory;
        while (!string.IsNullOrEmpty(dir))
        {
            if (File.Exists(Path.Join(dir, "Trackdub.slnx")))
            {
                return dir;
            }

            dir = Directory.GetParent(dir)?.FullName;
        }

        throw new InvalidOperationException("Could not locate Trackdub repository root.");
    }
}
