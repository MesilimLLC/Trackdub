using System.Text.Json;
using System.Text.RegularExpressions;
using Trackdub.Composition.Runtime.Planning;
using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx;
using Trackdub.Inference.Onnx.QwenTextRefinement;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

// Runs the production QwenTextRefinementEngine over a translated SRT (Pass 1), or condenses
// segments that overrun their dubbing slot (Pass 2), using the stretch-first planner.
//   srt-refine <input.srt> <output-dir> <target-language> [model-alias] [source-segments.json]
//   srt-refine condense <clips.json> <output-dir> <target-language> [model-alias]
internal static class Program
{
    private static async Task<int> Main(string[] args)
    {
        if (args.Length >= 1 && args[0] == "condense")
        {
            return await CondenseAsync(args).ConfigureAwait(false);
        }

        if (args.Length < 3)
        {
            Console.Error.WriteLine("usage: srt-refine <input.srt> <output-dir> <target-language> [model-alias] [source-segments.json]");
            Console.Error.WriteLine("       srt-refine condense <clips.json> <output-dir> <target-language> [model-alias]");
            return 2;
        }

        string inputPath = args[0];
        string outputDir = args[1];
        string targetLanguage = args[2];
        string? modelAlias = args.Length > 3 ? args[3] : null;
        Directory.CreateDirectory(outputDir);

        List<SrtCue> cues = ParseSrt(inputPath);
        Console.WriteLine($"Parsed {cues.Count} cues from {inputPath}; model={modelAlias ?? "planner default"}");

        QwenTextRefinementEngine engine = CreateEngine();
        List<(double Start, string Text)> sources = args.Length > 4 ? LoadSourceSegments(args[4]) : [];
        var sourceMatches = new Dictionary<int, int>();
        var segments = cues
            .Select(cue =>
            {
                (int matches, string? sourceText) = SourceFor(sources, cue.Start);
                sourceMatches[cue.Index] = matches;
                return new TextRefinementInputSegment(
                    cue.Index,
                    cue.Start,
                    cue.End,
                    cue.Text,
                    sourceText);
            })
            .ToList();
        if (sources.Count > 0)
        {
            int unmatched = cues.Count(cue => sourceMatches[cue.Index] != 1);
            if (unmatched > 0)
            {
                Console.Error.WriteLine($"warning: {unmatched}/{cues.Count} cues had no unique source segment and will be polished without the source reference");
            }
        }
        var request = new TextRefinementRequest(
            Segments: segments,
            Scope: TextRefinementScope.Translation,
            SourceLanguage: "en",
            TargetLanguage: targetLanguage,
            PreferredModelAlias: modelAlias);

        IReadOnlyList<RefinedTextSegment> refined = await engine.RefineAsync(request, CancellationToken.None).ConfigureAwait(false);
        Console.WriteLine($"Engine: {engine.LastExecutionSummary?.BootstrapDetail}");

        var byIndex = refined.ToDictionary(r => r.Index);
        var report = new List<object>(cues.Count);
        var srt = new System.Text.StringBuilder();
        foreach (SrtCue cue in cues)
        {
            RefinedTextSegment r = byIndex[cue.Index];
            string text = r.DisplayedText;
            srt.Append(cue.Number).Append('\n')
                .Append(cue.TimeLine).Append('\n')
                .Append(text).Append("\n\n");
            report.Add(new
            {
                cue = cue.Number,
                start = cue.Start,
                end = cue.End,
                window = cue.End - cue.Start,
                raw = cue.Text,
                refined = text,
                accepted = r.Accepted,
                status = r.GuardStatus.ToString(),
                corrections = r.AppliedCorrections,
                sourceMatchCount = sources.Count == 0 ? (int?)null : sourceMatches[cue.Index]
            });
        }

        File.WriteAllText(Path.Join(outputDir, "refined.srt"), srt.ToString());
        File.WriteAllText(
            Path.Join(outputDir, "report.json"),
            JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"Accepted {refined.Count(r => r.Accepted)}/{refined.Count} segments; wrote {outputDir}");
        return 0;
    }

    // clips.json: [{ "index", "draft", "source", "allowed", "actual" }]. allowed = slot seconds, actual = TTS take seconds.
    private static async Task<int> CondenseAsync(string[] args)
    {
        if (args.Length < 4)
        {
            Console.Error.WriteLine("usage: srt-refine condense <clips.json> <output-dir> <target-language> [model-alias]");
            return 2;
        }

        string clipsPath = args[1];
        string outputDir = args[2];
        string targetLanguage = args[3];
        string? modelAlias = args.Length > 4 ? args[4] : null;
        Directory.CreateDirectory(outputDir);

        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(clipsPath));
        var clips = doc.RootElement.EnumerateArray().Select(e => new ClipInput(
            e.GetProperty("index").GetInt32(),
            e.GetProperty("draft").GetString() ?? string.Empty,
            e.GetProperty("source").GetString() ?? string.Empty,
            e.GetProperty("allowed").GetDouble(),
            e.GetProperty("actual").GetDouble())).ToList();

        var plans = clips.ToDictionary(
            c => c.Index,
            c => DubbingLengthPlanner.Plan(c.Draft, targetLanguage, c.Allowed, c.Actual));
        var toCondense = clips
            .Where(c => plans[c.Index].NeedsCondensation)
            .Select(c => new CondensationInputSegment(c.Index, c.Draft, c.Source, plans[c.Index].HardMax!.Value, plans[c.Index].TargetBudget!.Value))
            .ToList();
        Console.WriteLine($"{toCondense.Count}/{clips.Count} segments need condensation; model={modelAlias ?? "planner default"}");

        QwenTextRefinementEngine engine = CreateEngine();
        IReadOnlyList<CondensedTextSegment> condensed = toCondense.Count == 0
            ? []
            : await engine.CondenseAsync(new CondensationRequest(toCondense, targetLanguage, modelAlias), CancellationToken.None).ConfigureAwait(false);
        Console.WriteLine($"Engine: {engine.LastExecutionSummary?.BootstrapDetail}");

        var byIndex = condensed.ToDictionary(c => c.Index);
        var report = clips.Select(c =>
        {
            DubbingLengthPlan plan = plans[c.Index];
            bool hasResult = byIndex.TryGetValue(c.Index, out CondensedTextSegment? result);
            return (object)new
            {
                index = c.Index,
                allowed = c.Allowed,
                actual = c.Actual,
                ratio = Math.Round(c.Actual / c.Allowed, 3),
                needsCondensation = plan.NeedsCondensation,
                stretchFactor = plan.StretchFactor,
                hardMax = plan.HardMax,
                targetBudget = plan.TargetBudget,
                draftChars = c.Draft.Length,
                outputChars = hasResult ? result!.Text.Length : c.Draft.Length,
                draft = c.Draft,
                output = hasResult ? result!.Text : c.Draft,
                accepted = hasResult && result!.Accepted,
                status = hasResult ? result!.GuardStatus.ToString() : "NotNeeded",
                corrections = hasResult ? result!.AppliedCorrections : Array.Empty<string>(),
            };
        }).ToList();

        File.WriteAllText(
            Path.Join(outputDir, "condense-report.json"),
            JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"Condensed {condensed.Count(c => c.Accepted)}/{toCondense.Count} accepted; wrote {outputDir}");
        return 0;
    }

    private sealed record ClipInput(int Index, string Draft, string Source, double Allowed, double Actual);

    private static QwenTextRefinementEngine CreateEngine()
    {
        if (!BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? manifestError))
        {
            throw new InvalidOperationException($"Failed to load bundled model manifest: {manifestError}");
        }

        var runtimePlanner = new RuntimePlanner(
            registry!,
            new MachineHardwareProfileProvider(),
            new OnnxExecutionProviderDiscovery(),
            new OnnxExecutionProviderSmokeTester(),
            new BundledManifestModelCacheInventory(registry!));
        BenchmarkModelPathResolver modelPathResolver = BenchmarkModelPathResolver.CreateDefault();
        return new QwenTextRefinementEngine(runtimePlanner, modelPathResolver);
    }

    private static List<(double Start, string Text)> LoadSourceSegments(string path)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        return doc.RootElement.EnumerateArray()
            .Select(e => (e.GetProperty("start").GetDouble(), e.GetProperty("text").GetString() ?? string.Empty))
            .ToList();
    }

    private static (int Matches, string? Text) SourceFor(List<(double Start, string Text)> sources, double start)
    {
        var match = sources.Where(src => Math.Abs(src.Start - start) < 0.05).ToList();
        return (match.Count, match.Count == 1 ? match[0].Text : null);
    }

    private sealed record SrtCue(int Index, int Number, double Start, double End, string TimeLine, string Text);

    private static List<SrtCue> ParseSrt(string path)
    {
        var cues = new List<SrtCue>();
        var timing = new Regex(@"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)");
        int skippedBlocks = 0;
        foreach (string block in Regex.Split(File.ReadAllText(path), @"(?:\r\n|\r|\n)[ \t]*(?:\r\n|\r|\n)"))
        {
            if (string.IsNullOrWhiteSpace(block))
            {
                continue;
            }

            string[] lines = block.Trim().Split('\n').Select(l => l.TrimEnd('\r')).ToArray();
            int timingLine = Array.FindIndex(lines, l => timing.IsMatch(l));
            if (timingLine < 0)
            {
                skippedBlocks++;
                continue;
            }

            Match m = timing.Match(lines[timingLine]);
            double start = Seconds(m.Groups[1].Value, m.Groups[2].Value, m.Groups[3].Value, m.Groups[4].Value);
            double end = Seconds(m.Groups[5].Value, m.Groups[6].Value, m.Groups[7].Value, m.Groups[8].Value);
            int number = cues.Count + 1;
            string text = string.Join(" ", lines.Skip(timingLine + 1));
            cues.Add(new SrtCue(cues.Count, number, start, end, lines[timingLine], text));
        }

        if (skippedBlocks > 0)
        {
            Console.Error.WriteLine($"warning: skipped {skippedBlocks} malformed SRT block(s) without a timing line");
        }

        return cues;
    }

    private static double Seconds(string h, string m, string s, string ms) =>
        (int.Parse(h) * 3600) + (int.Parse(m) * 60) + int.Parse(s) + (int.Parse(ms.PadRight(3, '0')[..3]) / 1000.0);
}
