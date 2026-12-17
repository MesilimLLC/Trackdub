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
//   srt-refine <input.srt> <output-dir> <target-language> [model-alias] [source-segments.json] [source-language]
//   srt-refine condense <clips.json> <output-dir> <target-language> [model-alias]
// s1-mini is registered eval-only: its fragment lives in tools/localization/srt-refine/eval-fragments/
// and is loaded only by this tool, never by the app's default registry. Stage its weights in
// tools/localization/srt-refine/s1-mini-onnx/ (gitignored). Without them, pass another alias.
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
            Console.Error.WriteLine("usage: srt-refine <input.srt> <output-dir> <target-language> [model-alias] [source-segments.json] [source-language]");
            Console.Error.WriteLine("       srt-refine condense <clips.json> <output-dir> <target-language> [model-alias]");
            return 2;
        }

        string inputPath = args[0];
        string outputDir = args[1];
        string targetLanguage = args[2];
        string? modelAlias = NormalizeAlias(args.Length > 3 ? args[3] : null);
        string? sourceLanguage = args.Length > 5 ? args[5] : null;
        Directory.CreateDirectory(outputDir);

        List<SrtCue> cues = ParseSrt(inputPath);
        Console.WriteLine($"Parsed {cues.Count} cues from {inputPath}; model={modelAlias ?? "planner default"}");

        QwenTextRefinementEngine engine = CreateEngine();
        List<(double Start, string Text)> sources = args.Length > 4 ? LoadSourceSegments(args[4]) : [];
        var sourceMatches = new Dictionary<int, int>();
        Dictionary<int, (int Matches, string? Text)> assigned = AssignSources(cues, sources);
        var segments = cues
            .Select(cue =>
            {
                (int matches, string? sourceText) = assigned[cue.Index];
                sourceMatches[cue.Index] = matches;
                return new TextRefinementInputSegment(
                    cue.Index,
                    cue.Start,
                    cue.End,
                    cue.Text,
                    sourceText);
            })
            .ToList();
        if (args.Length > 4 && sources.Count == 0)
        {
            Console.Error.WriteLine("warning: source segments file is empty; every cue will be polished without the source reference");
        }
        else if (sources.Count > 0)
        {
            int unreferenced = segments.Count(segment => string.IsNullOrWhiteSpace(segment.SourceText));
            if (unreferenced > 0)
            {
                Console.Error.WriteLine($"warning: {unreferenced}/{cues.Count} cues had no unique, nonblank source segment and will be polished without the source reference");
            }
        }
        var request = new TextRefinementRequest(
            Segments: segments,
            Scope: TextRefinementScope.Translation,
            SourceLanguage: sourceLanguage,
            TargetLanguage: targetLanguage,
            PreferredModelAlias: modelAlias,
            RequirePreferredModelAlias: modelAlias is not null);

        IReadOnlyList<RefinedTextSegment> refined = await engine.RefineAsync(request, CancellationToken.None).ConfigureAwait(false);
        PrintEngineSummary(engine);
        string? selectedModel = engine.LastExecutionSummary?.ModelId;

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
                model = selectedModel,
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
        string? modelAlias = NormalizeAlias(args.Length > 4 ? args[4] : null);
        Directory.CreateDirectory(outputDir);

        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(clipsPath));
        var clips = doc.RootElement.EnumerateArray().Select(e => new ClipInput(
            e.GetProperty("index").GetInt32(),
            e.GetProperty("draft").GetString() ?? string.Empty,
            e.GetProperty("source").GetString() ?? string.Empty,
            e.GetProperty("allowed").GetDouble(),
            e.GetProperty("actual").GetDouble())).ToList();
        IEnumerable<int> repeatedIndexes = clips.GroupBy(c => c.Index).Where(g => g.Count() > 1).Select(g => g.Key);
        if (repeatedIndexes.Any())
        {
            Console.Error.WriteLine($"error: clip index repeated in {clipsPath}: {string.Join(", ", repeatedIndexes)}; each clip needs a unique index");
            return 2;
        }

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
            : await engine.CondenseAsync(
                new CondensationRequest(toCondense, targetLanguage, modelAlias, RequirePreferredModelAlias: modelAlias is not null),
                CancellationToken.None).ConfigureAwait(false);
        PrintEngineSummary(engine);
        string? selectedModel = engine.LastExecutionSummary?.ModelId;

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
                model = selectedModel,
            };
        }).ToList();

        File.WriteAllText(
            Path.Join(outputDir, "condense-report.json"),
            JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"Condensed {condensed.Count(c => c.Accepted)}/{toCondense.Count} accepted; wrote {outputDir}");
        return 0;
    }

    private static string? FindUpward(string start, string relativePath)
    {
        for (string? dir = start; dir is not null; dir = Path.GetDirectoryName(dir))
        {
            string candidate = Path.Join(dir, relativePath);
            if (File.Exists(candidate) || Directory.Exists(candidate))
            {
                return candidate;
            }
        }

        return null;
    }

    private static string? NormalizeAlias(string? raw) =>
        string.IsNullOrWhiteSpace(raw) ? null : raw.Trim();

    private static void PrintEngineSummary(QwenTextRefinementEngine engine)
    {
        StageRuntimeExecutionSummary? summary = engine.LastExecutionSummary;
        Console.WriteLine(
            $"Engine: {summary?.BootstrapDetail} model={summary?.ModelId ?? "unknown"} " +
            $"alias={summary?.ModelAlias ?? "none"} ep={summary?.SelectedProvider ?? "unknown"}");
    }

    private sealed record ClipInput(int Index, string Draft, string Source, double Allowed, double Actual);

    private static QwenTextRefinementEngine CreateEngine()
    {
        string? bundledManifest = FindUpward(AppContext.BaseDirectory, Path.Join("src", "Trackdub.Inference", "Runtime", "ModelManifest", "bundled-models.manifest.json"));
        string? evalFragments = FindUpward(AppContext.BaseDirectory, Path.Join("tools", "localization", "srt-refine", "eval-fragments"));
        if (bundledManifest is null || evalFragments is null)
        {
            throw new InvalidOperationException("Bundled model manifest or srt-refine eval-fragments directory was not found.");
        }

        // Only the eval fragments are added: the app's models/manifest-fragments are deliberately not loaded.
        BundledModelManifestRegistry registry = BundledModelManifestRegistry.LoadWithFragments(bundledManifest, evalFragments);
        var runtimePlanner = new RuntimePlanner(
            registry,
            new MachineHardwareProfileProvider(),
            new OnnxExecutionProviderDiscovery(),
            new OnnxExecutionProviderSmokeTester(),
            new BundledManifestModelCacheInventory(registry));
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

    // A source row anchors at most one cue: when several cues claim the same row, the nearest keeps
    // it and the others are left unreferenced rather than sharing a reference.
    private static Dictionary<int, (int Matches, string? Text)> AssignSources(List<SrtCue> cues, List<(double Start, string Text)> sources)
    {
        var assigned = new Dictionary<int, (int Matches, string? Text)>();
        var claims = new Dictionary<int, List<(int CueIndex, double Distance)>>();
        foreach (SrtCue cue in cues)
        {
            List<int> candidates = Enumerable.Range(0, sources.Count)
                .Where(row => Math.Abs(sources[row].Start - cue.Start) < 0.05)
                .ToList();
            assigned[cue.Index] = (candidates.Count, null);
            if (candidates.Count == 1)
            {
                int row = candidates[0];
                if (!claims.TryGetValue(row, out List<(int CueIndex, double Distance)>? list))
                {
                    list = [];
                    claims[row] = list;
                }

                list.Add((cue.Index, Math.Abs(sources[row].Start - cue.Start)));
            }
        }

        foreach (KeyValuePair<int, List<(int CueIndex, double Distance)>> claim in claims)
        {
            (int cueIndex, _) = claim.Value.OrderBy(entry => entry.Distance).First();
            assigned[cueIndex] = (1, sources[claim.Key].Text);
        }

        return assigned;
    }

    private sealed record SrtCue(int Index, int Number, double Start, double End, string TimeLine, string Text);

    private static List<SrtCue> ParseSrt(string path)
    {
        var cues = new List<SrtCue>();
        // Anchored at line start: subtitle text that happens to contain a timestamp range must
        // not be mistaken for a timing line. Trailing position/style settings stay allowed, but
        // only in the recognized key:number form -- arbitrary trailing text is cue text.
        var timing = new Regex(@"^(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)");
        var settings = new Regex(@"^[A-Za-z]{1,4}\d*:[0-9]+(?:[.,][0-9]+)?(\s+[A-Za-z]{1,4}\d*:[0-9]+(?:[.,][0-9]+)?)*$");
        bool IsTimingLine(string line)
        {
            Match match = timing.Match(line);
            if (!match.Success)
            {
                return false;
            }

            string remainder = line[match.Length..].Trim();
            return remainder.Length == 0 || settings.IsMatch(remainder);
        }
        // Normalize CRLF/CR to LF first: a blank-line split on raw text can mistake the \r and \n
        // of a single CRLF ending for two separators, and CR-only files have no \n to split on.
        var lines = File.ReadAllText(path)
            .Replace("\r\n", "\n", StringComparison.Ordinal)
            .Replace('\r', '\n')
            .Split('\n')
            .Select(static line => line.Trim())
            .ToArray();
        var blocks = new List<List<string>>();
        var current = new List<string>();
        foreach (string line in lines)
        {
            if (line.Length == 0)
            {
                if (current.Count > 0)
                {
                    blocks.Add(current);
                    current = [];
                }

                continue;
            }

            current.Add(line);
        }

        if (current.Count > 0)
        {
            blocks.Add(current);
        }

        int skippedBlocks = 0;
        int ambiguousNumericLines = 0;
        int splitMergedCues = 0;
        int previousInputNumber = 0;
        foreach (List<string> block in blocks)
        {
            int[] timingLines = Enumerable.Range(0, block.Count)
                .Where(index => IsTimingLine(block[index]))
                .ToArray();
            if (timingLines.Length == 0)
            {
                skippedBlocks++;
                continue;
            }

            // A block can hold several cues when the blank separator line is missing. The first
            // timing line always opens a cue; a later one opens another only when the numeric line
            // before it is the number that cue carries. That line is the independent boundary
            // evidence: a timing-shaped payload line has no such number, so it stays cue text.
            // Continuity runs against the input's own cue numbers, not the count of parsed cues.
            int firstCueIndex = 0;
            bool blockIsIndexed = timingLines[0] > 0
                && int.TryParse(block[0], out firstCueIndex)
                && firstCueIndex == previousInputNumber + 1;
            int lastInputNumber = blockIsIndexed ? firstCueIndex : previousInputNumber + 1;
            var cueStarts = new List<int> { timingLines[0] };
            foreach (int timingLine in timingLines.Skip(1))
            {
                int expectedNumber = lastInputNumber + 1;
                if (timingLine > 0
                    && int.TryParse(block[timingLine - 1], out int headerNumber)
                    && headerNumber == expectedNumber)
                {
                    cueStarts.Add(timingLine);
                    lastInputNumber = expectedNumber;
                    splitMergedCues++;
                }
            }

            previousInputNumber = lastInputNumber;
            for (int cueIndex = 0; cueIndex < cueStarts.Count; cueIndex++)
            {
                int timingIndex = cueStarts[cueIndex];
                int textEnd = cueIndex + 1 < cueStarts.Count ? cueStarts[cueIndex + 1] : block.Count;
                if (cueIndex + 1 < cueStarts.Count && textEnd > timingIndex + 1)
                {
                    if (blockIsIndexed)
                    {
                        textEnd--;
                    }
                    else
                    {
                        ambiguousNumericLines++;
                    }
                }

                Match m = timing.Match(block[timingIndex]);
                double start = Seconds(m.Groups[1].Value, m.Groups[2].Value, m.Groups[3].Value, m.Groups[4].Value);
                double end = Seconds(m.Groups[5].Value, m.Groups[6].Value, m.Groups[7].Value, m.Groups[8].Value);
                int number = cues.Count + 1;
                string text = string.Join(" ", block.Skip(timingIndex + 1).Take(textEnd - timingIndex - 1));
                cues.Add(new SrtCue(cues.Count, number, start, end, block[timingIndex], text));
            }
        }

        if (skippedBlocks > 0)
        {
            Console.Error.WriteLine($"warning: skipped {skippedBlocks} malformed SRT block(s) without a timing line");
        }

        if (splitMergedCues > 0)
        {
            Console.Error.WriteLine($"warning: split {splitMergedCues} cue boundar(y/ies) at a numeric line matching the next cue number; a subtitle line can repeat a cue number, so verify these cues");
        }

        if (ambiguousNumericLines > 0)
        {
            Console.Error.WriteLine($"warning: kept {ambiguousNumericLines} numeric line(s) before a merged cue as text; no index evidence in their block");
        }

        return cues;
    }

    private static double Seconds(string h, string m, string s, string ms) =>
        (int.Parse(h) * 3600) + (int.Parse(m) * 60) + int.Parse(s) + (int.Parse(ms.PadRight(3, '0')[..3]) / 1000.0);
}
