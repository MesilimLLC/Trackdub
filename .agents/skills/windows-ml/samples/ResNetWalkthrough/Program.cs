using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.Windows.AI.MachineLearning;

// Adapted from Microsoft Learn. README.md maps each API pattern to its source.
// This is a single-process walkthrough, not Trackdub's production session manager.
internal static class Program
{
    private const string WebGpuName = "WebGpuExecutionProvider";
    private const int WarmupRuns = 2;
    private const int UsageExitCode = 2;
    private const int PlacementFailureExitCode = 4;

    public static async Task<int> Main(string[] args)
    {
        if (args.Length == 0)
        {
            PrintUsage();
            return UsageExitCode;
        }
        if (!TryParseArguments(args, out ParsedArguments parsed, out string? argumentError))
        {
            if (!string.IsNullOrEmpty(argumentError))
                Console.Error.WriteLine($"Error: {argumentError}");
            PrintUsage();
            return UsageExitCode;
        }

        string modelPath = parsed.ModelPath;
        string imagePath = parsed.ImagePath;
        if (!File.Exists(modelPath) || !File.Exists(imagePath))
            throw new FileNotFoundException("Supply an existing ONNX model and image.");

        string epName = parsed.EpName;
        OrtHardwareDeviceType deviceType = parsed.DeviceType;
        int deviceIndex = parsed.DeviceIndex;
        bool allowDownload = parsed.AllowDownload;
        bool useCache = parsed.UseCache;
        string? profileDirectory = parsed.ProfileDirectory;

        if (profileDirectory is not null)
            Console.WriteLine($"Process ID: {Environment.ProcessId}");

        var environment = OrtEnv.Instance();
        bool registeredWebGpu = false;
        string? originalWorkingDirectory = null;
        try
        {
            bool included = string.Equals(epName, "CPUExecutionProvider", StringComparison.OrdinalIgnoreCase)
                || string.Equals(epName, "DmlExecutionProvider", StringComparison.OrdinalIgnoreCase);
            if (!included)
            {
                if (!OperatingSystem.IsWindowsVersionAtLeast(10, 0, 26100))
                    throw new PlatformNotSupportedException("Catalog EPs require Windows 11 24H2/build 26100 or later.");
                if (!await PrepareProviderAsync(epName, allowDownload, parsed.PreventCatalogAcquisition))
                    return 3;
                registeredWebGpu = string.Equals(epName, WebGpuName, StringComparison.OrdinalIgnoreCase);
            }

            var devices = environment.GetEpDevices()
                .Where(d => string.Equals(d.EpName, epName, StringComparison.OrdinalIgnoreCase)
                    && d.HardwareDevice.Type == deviceType).ToList();
            for (int i = 0; i < devices.Count; i++)
                Console.WriteLine($"Matching device {i}: {devices[i].EpName}, {devices[i].EpVendor}, {devices[i].HardwareDevice.Type}");
            if (deviceIndex < 0 || deviceIndex >= devices.Count)
                throw new InvalidOperationException("Requested EP/type/device index is unavailable. No provider substitution was made.");

            var selected = new[] { devices[deviceIndex] };
            using var options = new SessionOptions();
            // Learn's provider_specific_option is a placeholder, not a configuration key.
            options.AppendExecutionProvider(environment, selected, new Dictionary<string, string>());
            // Compatibility metadata is keyed by the EP name reported by the device,
            // which can differ in casing from the command-line selection name.
            string selectedPath = useCache && deviceType != OrtHardwareDeviceType.CPU
                ? GetValidatedModelPath(environment, options, selected, modelPath, selected[0].EpName, deviceIndex)
                : modelPath;
            if (profileDirectory is not null)
            {
                Directory.CreateDirectory(profileDirectory);
                options.EnableProfiling = true;
                options.ProfileOutputPathPrefix = Path.Join(
                    profileDirectory,
                    $"{SanitizeFileName(selected[0].EpName)}-ort-profile");
                // Windows ML's ORT may ignore ProfileOutputPathPrefix and write the profile into the
                // process working directory. Point that directory at the requested output folder first.
                originalWorkingDirectory = Environment.CurrentDirectory;
                Environment.CurrentDirectory = profileDirectory;
            }
            using var session = new InferenceSession(selectedPath, options);
            PrintMetadata("Input", session.InputMetadata);
            PrintMetadata("Output", session.OutputMetadata);
            ValidateResNetMetadata(session);

            DenseTensor<float> tensor = Preprocess(imagePath);
            using var input = OrtValue.CreateTensorValueFromMemory(
                OrtMemoryInfo.DefaultInstance, tensor.Buffer, new long[] { 1, 3, 224, 224 });
            var inputs = new Dictionary<string, OrtValue> { [session.InputMetadata.Single().Key] = input };
            using var runOptions = new RunOptions();

            if (profileDirectory is null)
            {
                using var results = session.Run(runOptions, inputs, session.OutputNames);
                float[] logits = results[0].GetTensorDataAsSpan<float>().ToArray();
                EnsureValidLogits(logits);
                PrintPredictions(logits);
                Console.WriteLine("Run returned successfully. This does not establish full graph acceleration or classification accuracy.");
                return 0;
            }

            for (int i = 0; i < WarmupRuns; i++)
            {
                using var warmup = session.Run(runOptions, inputs, session.OutputNames);
            }

            var latencySamplesMs = new List<double>(parsed.Runs);
            float[] measuredLogits = [];
            for (int i = 0; i < parsed.Runs; i++)
            {
                long started = Stopwatch.GetTimestamp();
                using var results = session.Run(runOptions, inputs, session.OutputNames);
                double elapsedMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
                latencySamplesMs.Add(elapsedMs);
                measuredLogits = results[0].GetTensorDataAsSpan<float>().ToArray();
                EnsureValidLogits(measuredLogits);
            }

            string reportedProfilePath = session.EndProfiling();
            if (string.IsNullOrWhiteSpace(reportedProfilePath))
                throw new InvalidOperationException("ORT profiling did not return a profile file name.");
            // The working directory is the profile directory, so relative profile names resolve there.
            string sourceProfilePath = Path.GetFullPath(reportedProfilePath);
            if (!File.Exists(sourceProfilePath))
            {
                string prefixedPath = Path.Join(profileDirectory, Path.GetFileName(reportedProfilePath));
                if (File.Exists(prefixedPath))
                    sourceProfilePath = prefixedPath;
            }
            if (!File.Exists(sourceProfilePath))
                throw new FileNotFoundException("ORT profiling did not produce the expected profile file.", sourceProfilePath);
            string profilePath = Path.Join(profileDirectory, Path.GetFileName(sourceProfilePath));
            if (!string.Equals(Path.GetDirectoryName(sourceProfilePath), profileDirectory, StringComparison.OrdinalIgnoreCase))
            {
                File.Move(sourceProfilePath, profilePath, overwrite: true);
            }
            else
            {
                profilePath = sourceProfilePath;
            }

            PlacementResult placement = AnalyzeProfile(profilePath, selected[0].EpName, epName);
            LatencySummary latency = SummarizeLatency(latencySamplesMs);
            PrintPredictions(measuredLogits);
            PrintProfilingSummary(selected[0].EpName, latency, placement, profilePath);

            string reportPath = Path.Join(
                profileDirectory,
                $"{SanitizeFileName(selected[0].EpName)}-validation.json");
            WriteValidationReport(reportPath, parsed, selected[0], placement, latency, profilePath);
            Console.WriteLine($"Validation report: {reportPath}");

            if (!placement.Passed)
                return PlacementFailureExitCode;
            Console.WriteLine("Run returned successfully. ORT event-trace node placement was verified; classification accuracy was not evaluated.");
            return 0;
        }
        finally
        {
            if (originalWorkingDirectory is not null)
                Environment.CurrentDirectory = originalWorkingDirectory;
            // All session/options scopes end before this cleanup, including on exceptions.
            if (registeredWebGpu)
                environment.UnregisterExecutionProviderLibrary(WebGpuName);
        }
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: ResNetWalkthrough <resnet50-v2-7.onnx> <image> [EpName] [CPU|GPU|NPU] [device-index] [--download] [--no-catalog-acquisition] [--cache] [--profile <dir>] [--runs <count>]");
        Console.WriteLine("Default: CPU, no catalog download, no compilation. Device index is within the matching EP/type list.");
        Console.WriteLine("--no-catalog-acquisition is used by the validation matrix to reject non-Ready catalog EPs without calling EnsureReadyAsync().");
        Console.WriteLine($"--profile enables ORT event tracing, verifies node placement, measures session.Run latency ({WarmupRuns} warmups + --runs, default 5) and writes a JSON report; exit code 4 means the placement check failed.");
    }

    private static bool TryParseArguments(string[] args, out ParsedArguments parsed, out string? error)
    {
        parsed = null!;
        error = null;
        var positional = new List<string>();
        bool allowDownload = false;
        bool preventCatalogAcquisition = false;
        bool useCache = false;
        bool runsSpecified = false;
        string? profileDirectory = null;
        int runs = 5;

        for (int i = 0; i < args.Length; i++)
        {
            string argument = args[i];
            switch (argument)
            {
                case "--download":
                    allowDownload = true;
                    break;
                case "--no-catalog-acquisition":
                    preventCatalogAcquisition = true;
                    break;
                case "--cache":
                    useCache = true;
                    break;
                case "--profile":
                    if (i + 1 >= args.Length || args[i + 1].StartsWith("--", StringComparison.Ordinal))
                    {
                        error = "--profile requires a directory path.";
                        return false;
                    }
                    profileDirectory = Path.GetFullPath(args[++i]);
                    break;
                case "--runs":
                    if (i + 1 >= args.Length ||
                        !int.TryParse(args[++i], NumberStyles.None, CultureInfo.InvariantCulture, out runs) ||
                        runs < 1 || runs > 100)
                    {
                        error = "--runs requires an integer from 1 to 100.";
                        return false;
                    }
                    runsSpecified = true;
                    break;
                default:
                    if (argument.StartsWith("--", StringComparison.Ordinal))
                    {
                        error = $"Unknown option '{argument}'.";
                        return false;
                    }
                    positional.Add(argument);
                    break;
            }
        }

        if (positional.Count < 2)
            return false;
        if (positional.Count > 5)
        {
            error = "Too many positional arguments.";
            return false;
        }
        if (runsSpecified && profileDirectory is null)
        {
            error = "--runs requires --profile.";
            return false;
        }

        string epName = positional.Count > 2 ? positional[2] : "CPUExecutionProvider";
        string typeName = positional.Count > 3
            ? positional[3]
            : string.Equals(epName, "CPUExecutionProvider", StringComparison.OrdinalIgnoreCase) ? "CPU" : "GPU";
        if (!Enum.TryParse(typeName, true, out OrtHardwareDeviceType deviceType) || !Enum.IsDefined(deviceType))
        {
            error = "Device type must be CPU, GPU or NPU.";
            return false;
        }
        int deviceIndex = 0;
        if (positional.Count > 4 &&
            !int.TryParse(positional[4], NumberStyles.Integer, CultureInfo.InvariantCulture, out deviceIndex))
        {
            error = "Device index must be an integer.";
            return false;
        }

        parsed = new ParsedArguments(
            Path.GetFullPath(positional[0]),
            Path.GetFullPath(positional[1]),
            epName,
            deviceType,
            deviceIndex,
            allowDownload,
            preventCatalogAcquisition,
            useCache,
            profileDirectory,
            runs);
        return true;
    }

    private static async Task<bool> PrepareProviderAsync(string name, bool allowDownload, bool preventCatalogAcquisition)
    {
        var provider = ExecutionProviderCatalog.GetDefault().FindAllProviders()
            .FirstOrDefault(p => string.Equals(p.Name, name, StringComparison.OrdinalIgnoreCase));
        if (provider is null)
        {
            Console.Error.WriteLine($"{name}: not offered on this device/package combination.");
            return false;
        }
        Console.WriteLine($"{provider.Name}: {provider.ReadyState}");
        if (provider.ReadyState == ExecutionProviderReadyState.NotPresent && !allowDownload)
        {
            Console.Error.WriteLine("Not installed. Re-run with --download to allow catalog acquisition (Microsoft Store in Windows ML 2.5.96+; Windows Update in 2.4.89 and earlier).");
            return false;
        }
        if (preventCatalogAcquisition)
        {
            if (provider.ReadyState != ExecutionProviderReadyState.Ready)
            {
                Console.Error.WriteLine(
                    $"{provider.Name}: provider is not ready (state {provider.ReadyState}). " +
                    "Catalog acquisition is disabled for this run.");
                return false;
            }
            if (!provider.TryRegister())
            {
                Console.Error.WriteLine($"{provider.Name}: registration returned false.");
                return false;
            }
            return true;
        }
        var result = await provider.EnsureReadyAsync();
        switch (result.Status)
        {
            case ExecutionProviderReadyResultState.Success:
                if (provider.ReadyState == ExecutionProviderReadyState.Ready && provider.TryRegister())
                    return true;
                Console.Error.WriteLine("Preparation succeeded, but registration did not succeed.");
                return false;
            case ExecutionProviderReadyResultState.InProgress:
                Console.Error.WriteLine("Installation remains in progress; retry later. No session was created.");
                return false;
            default:
                Console.Error.WriteLine($"{provider.Name}: 0x{result.ExtendedError?.HResult:X8} {result.DiagnosticText}");
                return false;
        }
    }

    private static void PrintMetadata(string kind, IReadOnlyDictionary<string, NodeMetadata> metadata)
    {
        foreach (var entry in metadata)
            Console.WriteLine($"{kind} {entry.Key}: {entry.Value.ElementType} [{string.Join(",", entry.Value.Dimensions)}]");
    }

    private static void ValidateResNetMetadata(InferenceSession session)
    {
        if (session.InputMetadata.Count != 1 || session.OutputMetadata.Count != 1)
            throw new NotSupportedException("This walkthrough requires one input and one output.");
        var input = session.InputMetadata.Single().Value;
        var output = session.OutputMetadata.Single().Value;
        if (input.ElementType != typeof(float) || !MatchesSingleImageShape(input.Dimensions, new[] { 3, 224, 224 })
            || output.ElementType != typeof(float) || !MatchesSingleImageShape(output.Dimensions, new[] { 1000 }))
            throw new NotSupportedException("Expected float32 input [batch,3,224,224] and float32 output [batch,1000], with batch fixed to 1 or dynamic. Use the documented ResNet export.");
    }

    private static bool MatchesSingleImageShape(int[] dimensions, int[] nonBatchDimensions) =>
        dimensions.Length == nonBatchDimensions.Length + 1
        && dimensions[0] is 1 or -1
        && dimensions.Skip(1).SequenceEqual(nonBatchDimensions);

    private static DenseTensor<float> Preprocess(string imagePath)
    {
        using var original = new Bitmap(imagePath);
        using var image = new Bitmap(224, 224);
        // Center-crop to a square, then resize. DrawImage uses source pixel coordinates.
        int edge = Math.Min(original.Width, original.Height);
        using (var graphics = Graphics.FromImage(image))
        {
            graphics.DrawImage(original, new Rectangle(0, 0, 224, 224),
                (original.Width - edge) / 2, (original.Height - edge) / 2, edge, edge, GraphicsUnit.Pixel);
        }
        float[] mean = { 0.485f, 0.456f, 0.406f };
        float[] deviation = { 0.229f, 0.224f, 0.225f };
        var tensor = new DenseTensor<float>(new[] { 1, 3, 224, 224 });
        for (int y = 0; y < 224; y++)
        {
            for (int x = 0; x < 224; x++)
            {
                Color pixel = image.GetPixel(x, y);
                tensor[0, 0, y, x] = ((pixel.R / 255f) - mean[0]) / deviation[0];
                tensor[0, 1, y, x] = ((pixel.G / 255f) - mean[1]) / deviation[1];
                tensor[0, 2, y, x] = ((pixel.B / 255f) - mean[2]) / deviation[2];
            }
        }
        return tensor;
    }

    private static void EnsureValidLogits(float[] logits)
    {
        if (logits.Length != 1000 || logits.Any(v => !float.IsFinite(v)))
            throw new InvalidDataException("Expected 1000 finite ResNet logits.");
    }

    private static void PrintPredictions(float[] logits)
    {
        float maximum = logits.Max();
        float[] exponentials = logits.Select(v => MathF.Exp(v - maximum)).ToArray();
        float sum = exponentials.Sum();
        foreach (var prediction in exponentials.Select((v, i) => (Index: i, Probability: v / sum))
            .OrderByDescending(v => v.Probability).Take(5))
            Console.WriteLine($"Class index {prediction.Index}: {prediction.Probability:P4}");
    }

    private static LatencySummary SummarizeLatency(IReadOnlyList<double> samples)
    {
        if (samples.Count == 0)
            throw new ArgumentException("At least one latency sample is required.", nameof(samples));
        double[] sorted = samples.OrderBy(value => value).ToArray();
        double median = sorted.Length % 2 == 1
            ? sorted[sorted.Length / 2]
            : (sorted[(sorted.Length / 2) - 1] + sorted[sorted.Length / 2]) / 2.0;
        return new LatencySummary(sorted[0], median, samples.Average(), sorted[^1], samples.ToArray());
    }

    private static PlacementResult AnalyzeProfile(string profilePath, string selectedEpName, string requestedEpName)
    {
        var nodeStats = new Dictionary<string, NodePlacement>(StringComparer.Ordinal);
        var providerStats = new Dictionary<string, ProviderPlacement>(StringComparer.OrdinalIgnoreCase);
        int totalExecutions = 0;
        int targetExecutions = 0;

        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(profilePath));
        if (document.RootElement.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException("ORT profile root is not a JSON array.");

        foreach (JsonElement item in document.RootElement.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.Object ||
                !item.TryGetProperty("cat", out JsonElement category) ||
                !string.Equals(category.GetString(), "Node", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            string name = item.TryGetProperty("name", out JsonElement nameElement) &&
                nameElement.GetString() is { Length: > 0 } parsedName ? parsedName : "(unnamed)";
            string provider = "(unattributed)";
            string opName = "(unknown)";
            if (item.TryGetProperty("args", out JsonElement args) && args.ValueKind == JsonValueKind.Object)
            {
                if (args.TryGetProperty("provider", out JsonElement providerElement) &&
                    providerElement.GetString() is { Length: > 0 } parsedProvider)
                {
                    provider = parsedProvider;
                }
                if (args.TryGetProperty("op_name", out JsonElement opElement) &&
                    opElement.GetString() is { Length: > 0 } parsedOp)
                {
                    opName = parsedOp;
                }
            }
            double durationUs = item.TryGetProperty("dur", out JsonElement durationElement) &&
                durationElement.TryGetDouble(out double parsedDuration)
                ? Math.Max(0.0, parsedDuration)
                : 0.0;

            string nodeKey = $"{provider}\u001f{name}\u001f{opName}";
            if (!nodeStats.TryGetValue(nodeKey, out NodePlacement? node))
            {
                node = new NodePlacement { Name = name, OpName = opName, Provider = provider };
                nodeStats.Add(nodeKey, node);
            }
            node.Executions++;
            node.DurationUs += durationUs;

            if (!providerStats.TryGetValue(provider, out ProviderPlacement? providerPlacement))
            {
                providerPlacement = new ProviderPlacement();
                providerStats.Add(provider, providerPlacement);
            }
            providerPlacement.NodeExecutions++;
            providerPlacement.DurationUs += durationUs;

            totalExecutions++;
            if (IsTargetProvider(provider, selectedEpName, requestedEpName))
                targetExecutions++;
        }

        foreach (NodePlacement node in nodeStats.Values)
            providerStats[node.Provider].UniqueNodes++;

        List<NodePlacement> nodes = nodeStats.Values
            .OrderBy(node => node.Provider, StringComparer.OrdinalIgnoreCase)
            .ThenBy(node => node.OpName, StringComparer.OrdinalIgnoreCase)
            .ThenBy(node => node.Name, StringComparer.Ordinal)
            .ToList();

        int outsideExecutions = totalExecutions - targetExecutions;
        bool passed = totalExecutions > 0 && targetExecutions > 0 && outsideExecutions == 0;
        string failureReason = "";
        if (totalExecutions == 0)
        {
            failureReason = "No ORT Node events were present in the profile.";
        }
        else if (outsideExecutions > 0)
        {
            IEnumerable<string> outsideProviders = providerStats
                .Where(pair => !IsTargetProvider(pair.Key, selectedEpName, requestedEpName))
                .Select(pair => $"{pair.Key} ({pair.Value.UniqueNodes} unique node(s), {pair.Value.NodeExecutions} execution(s))");
            failureReason =
                $"{outsideExecutions} of {totalExecutions} Node event(s) ran outside {selectedEpName}: {string.Join(", ", outsideProviders)}.";
        }

        return new PlacementResult
        {
            TargetProvider = selectedEpName,
            RequestedProvider = requestedEpName,
            Passed = passed,
            FailureReason = failureReason,
            TotalNodeExecutions = totalExecutions,
            TargetNodeExecutions = targetExecutions,
            ByProvider = providerStats,
            Nodes = nodes,
        };
    }

    private static bool IsTargetProvider(string provider, string selectedEpName, string requestedEpName) =>
        string.Equals(provider, selectedEpName, StringComparison.OrdinalIgnoreCase)
        || string.Equals(provider, requestedEpName, StringComparison.OrdinalIgnoreCase);

    private static void PrintProfilingSummary(
        string selectedEpName, LatencySummary latency, PlacementResult placement, string profilePath)
    {
        Console.WriteLine($"ORT profile: {profilePath}");
        Console.WriteLine(
            $"Latency (session.Run, {WarmupRuns} warmup runs excluded): runs={latency.SamplesMs.Length}, " +
            $"min={latency.MinMs:F2} ms, median={latency.MedianMs:F2} ms, mean={latency.MeanMs:F2} ms, max={latency.MaxMs:F2} ms");
        foreach (var pair in placement.ByProvider
            .OrderByDescending(pair => pair.Value.NodeExecutions)
            .ThenBy(pair => pair.Key, StringComparer.OrdinalIgnoreCase))
        {
            ProviderPlacement stats = pair.Value;
            Console.WriteLine(
                $"Placement: {pair.Key}: {stats.UniqueNodes} unique node(s), " +
                $"{stats.NodeExecutions} node execution(s), {stats.DurationUs / 1000.0:F2} ms summed node time");
        }
        List<NodePlacement> outside = placement.Nodes
            .Where(node => !IsTargetProvider(node.Provider, selectedEpName, placement.RequestedProvider))
            .ToList();
        if (outside.Count > 0)
        {
            Console.WriteLine($"Nodes outside {selectedEpName}:");
            foreach (NodePlacement node in outside.Take(10))
                Console.WriteLine($"  {node.Provider}: {node.OpName} {node.Name} ({node.Executions} execution(s))");
            if (outside.Count > 10)
                Console.WriteLine($"  ... and {outside.Count - 10} more node(s); see the validation report.");
        }
        if (placement.Passed)
        {
            Console.WriteLine(
                $"Placement check: PASS - {placement.TotalNodeExecutions} profiled Node event(s) ran on {selectedEpName}.");
        }
        else
        {
            Console.Error.WriteLine($"Placement check: FAIL - {placement.FailureReason}");
        }
    }

    private static void WriteValidationReport(
        string reportPath,
        ParsedArguments parsed,
        OrtEpDevice selected,
        PlacementResult placement,
        LatencySummary latency,
        string profilePath)
    {
        var report = new
        {
            SchemaVersion = 1,
            GeneratedAtUtc = DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture),
            RequestedExecutionProvider = parsed.EpName,
            SelectedExecutionProvider = selected.EpName,
            DeviceType = parsed.DeviceType.ToString(),
            DeviceIndex = parsed.DeviceIndex,
            ModelPath = parsed.ModelPath,
            ImagePath = parsed.ImagePath,
            ModelSha256 = ComputeSha256(parsed.ModelPath),
            ImageSha256 = ComputeSha256(parsed.ImagePath),
            WarmupRuns,
            MeasuredRuns = latency.SamplesMs.Length,
            LatencyMs = new
            {
                Min = latency.MinMs,
                Median = latency.MedianMs,
                Mean = latency.MeanMs,
                Max = latency.MaxMs,
                Samples = latency.SamplesMs,
            },
            Placement = placement,
            OrtProfilePath = profilePath,
            OrtProfileSha256 = ComputeSha256(profilePath),
        };
        string json = JsonSerializer.Serialize(report, new JsonSerializerOptions
        {
            WriteIndented = true,
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        });
        File.WriteAllText(reportPath, json);
    }

    private static string ComputeSha256(string path)
    {
        using var stream = File.OpenRead(path);
        return Convert.ToHexString(SHA256.HashData(stream));
    }

    private static string SanitizeFileName(string value)
    {
        char[] invalid = Path.GetInvalidFileNameChars();
        string sanitized = new(value.Select(character => invalid.Contains(character) ? '_' : character).ToArray());
        return string.IsNullOrWhiteSpace(sanitized) ? "provider" : sanitized;
    }

    private static string GetValidatedModelPath(OrtEnv environment, SessionOptions options,
        IReadOnlyList<OrtEpDevice> devices, string source, string epName, int deviceIndex)
    {
        // Sample policy: optimal-only; source identity is independent of EP compatibility.
        // This sample accepts the single-file ResNet export, not arbitrary external-data models.
        string sourceHash = ComputeSha256(source);
        string identity = $"resnet-walkthrough-v1|{sourceHash}|{epName}|{deviceIndex}|empty-options";
        string key = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(identity)));
        string root = Path.Join(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "WindowsMlSkill", "ResNetWalkthrough", key);
        Directory.CreateDirectory(root);
        string indexPath = Path.Join(root, "validated.txt");
        try
        {
            if (File.Exists(indexPath) && Guid.TryParseExact(File.ReadAllText(indexPath), "N", out var generation))
            {
                string cached = Path.Join(root, generation.ToString("N"), "model.onnx");
                if (IsOptimal(environment, cached, epName, devices))
                {
                    Console.WriteLine("Reusing source-matched, EP-validated compiled model.");
                    return cached;
                }
            }
            string attempt = Guid.NewGuid().ToString("N");
            string directory = Path.Join(root, attempt);
            Directory.CreateDirectory(directory);
            string compiled = Path.Join(directory, "model.onnx");
            using (var compiler = new OrtModelCompilationOptions(options))
            {
                compiler.SetInputModelPath(source);
                compiler.SetOutputModelPath(compiled);
                compiler.CompileModel();
            }
            if (IsOptimal(environment, compiled, epName, devices))
            {
                // Preserve the entire generation directory, including external engine sidecars.
                string temporaryIndex = Path.Join(root, attempt + ".txt");
                File.WriteAllText(temporaryIndex, attempt);
                File.Move(temporaryIndex, indexPath, overwrite: true);
                Console.WriteLine("Compiled artifact validated; published cache index.");
                return compiled;
            }
        }
        catch (Exception error) when (error is OnnxRuntimeException or IOException or UnauthorizedAccessException)
        {
            // Validation errors do not justify publishing a fresh artifact during this run.
            Console.Error.WriteLine($"Cache unavailable: {error.Message}");
        }
        Console.WriteLine("Using original model; no unvalidated compiled artifact was selected.");
        return source;
    }

    private static bool IsOptimal(OrtEnv environment, string modelPath, string epName, IReadOnlyList<OrtEpDevice> devices)
    {
        if (!File.Exists(modelPath))
            return false;
        string information = environment.GetCompatibilityInfoFromModel(modelPath, epName);
        if (string.IsNullOrWhiteSpace(information))
            return false;
        var compatibility = environment.GetModelCompatibilityForEpDevices(devices, information);
        Console.WriteLine($"Compiled-model compatibility: {compatibility}");
        return compatibility == OrtCompiledModelCompatibility.EP_SUPPORTED_OPTIMAL;
    }

    private sealed record ParsedArguments(
        string ModelPath,
        string ImagePath,
        string EpName,
        OrtHardwareDeviceType DeviceType,
        int DeviceIndex,
        bool AllowDownload,
        bool PreventCatalogAcquisition,
        bool UseCache,
        string? ProfileDirectory,
        int Runs);

    private sealed record LatencySummary(
        double MinMs,
        double MedianMs,
        double MeanMs,
        double MaxMs,
        double[] SamplesMs);

    private sealed class NodePlacement
    {
        public string Name { get; set; } = "";
        public string OpName { get; set; } = "";
        public string Provider { get; set; } = "";
        public int Executions { get; set; }
        public double DurationUs { get; set; }
    }

    private sealed class ProviderPlacement
    {
        public int UniqueNodes { get; set; }
        public int NodeExecutions { get; set; }
        public double DurationUs { get; set; }
    }

    private sealed class PlacementResult
    {
        public string TargetProvider { get; set; } = "";
        public string RequestedProvider { get; set; } = "";
        public bool Passed { get; set; }
        public string FailureReason { get; set; } = "";
        public int TotalNodeExecutions { get; set; }
        public int TargetNodeExecutions { get; set; }
        public Dictionary<string, ProviderPlacement> ByProvider { get; set; } = new(StringComparer.OrdinalIgnoreCase);
        public List<NodePlacement> Nodes { get; set; } = [];
    }
}
