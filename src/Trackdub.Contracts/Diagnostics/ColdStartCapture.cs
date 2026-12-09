using System.Collections.Concurrent;
using System.Diagnostics;
using Trackdub.Contracts.Benchmarking;

namespace Trackdub.Contracts.Diagnostics;

/// <summary>
/// Always-on, one-shot recorder for pipeline cold-start evidence: how long from the
/// pipeline start request to the first completed inference. A capture is activated once
/// per pipeline run and flows with async work (like
/// <see cref="Benchmarking.BenchmarkPhaseCapture"/>), so inference that completes on any
/// worker thread within the run is observed. When no capture is active every mark is a
/// no-op, so inference code pays only a null check on the hot path.
/// </summary>
/// <remarks>
/// Completion marks are recorded by the run choke points of each inference backend
/// (ONNX Runtime run retry wrapper, GenAI token generation, worker-process results,
/// engines that call <c>Run</c> directly). The first completion wins per phase; later
/// marks are ignored so the evidence always describes the run's true first inference.
/// </remarks>
public sealed class ColdStartCapture
{
    private static readonly AsyncLocal<ColdStartCapture?> Ambient = new();
    private static readonly AsyncLocal<PhaseContext?> AmbientPhase = new();

    private readonly long startTimestamp = Stopwatch.GetTimestamp();
    private readonly object gate = new();
    private readonly ConcurrentDictionary<string, PhaseAggregate> phases = new(StringComparer.Ordinal);

    private long? firstStageStartTimestamp;
    private string? firstStageStartedStageName;
    private InferenceMilestone? firstInference;
    private InferenceMilestone? smokeInference;
    private InferenceMilestone? stageInference;
    private InferenceMilestone? unclassifiedInference;
    private volatile bool smokeRecorded;
    private volatile bool stageRecorded;
    private volatile bool unclassifiedRecorded;
    private IApplicationLogger? logger;

    private sealed record PhaseContext(ColdStartPhase Phase, string? StageName)
    {
        public static readonly PhaseContext Unclassified = new(ColdStartPhase.Unclassified, null);
    }

    private sealed record InferenceMilestone(long Timestamp, string Source, PhaseContext Phase);

    private sealed record PhaseAggregate(double TotalMs, int Count, double WallMs, long CoveredUntil)
    {
        /// <summary>Adds a duration with no interval information; it is assumed not to overlap earlier spans.</summary>
        public PhaseAggregate Add(double ms) => new(TotalMs + ms, Count + 1, WallMs + ms, CoveredUntil);

        /// <summary>
        /// Adds a span. Spans arrive in end-time order, so wall time (the length of the union of all
        /// spans) grows only by the part of this span after everything already counted. A span that
        /// arrives out of order contributes nothing extra, which can slightly undercount wall time.
        /// </summary>
        public PhaseAggregate Add(long startTimestamp, long endTimestamp)
        {
            long newStart = Math.Max(startTimestamp, CoveredUntil);
            double added = endTimestamp > newStart ? ElapsedMs(newStart, endTimestamp) : 0;
            return new(
                TotalMs + ElapsedMs(startTimestamp, endTimestamp),
                Count + 1,
                WallMs + added,
                Math.Max(CoveredUntil, endTimestamp));
        }
    }

    /// <summary>The capture active on this async flow, or <see langword="null"/> when none.</summary>
    public static ColdStartCapture? Current => Ambient.Value;

    /// <summary>Phase context active on this async flow, or <see langword="null"/> outside any phase.</summary>
    public static ColdStartPhase? CurrentPhase => AmbientPhase.Value?.Phase;

    /// <summary>
    /// Logger captured by the run host once a session is available; used to emit the
    /// cold-start summary line at run end. Best-effort evidence, never required.
    /// </summary>
    public IApplicationLogger? Logger
    {
        get
        {
            lock (gate)
            {
                return logger;
            }
        }
    }

    /// <summary>Activates <paramref name="capture"/> for the calling async flow and everything it spawns.</summary>
    public static IDisposable Activate(ColdStartCapture capture)
    {
        ArgumentNullException.ThrowIfNull(capture);
        ColdStartCapture? previous = Ambient.Value;
        Ambient.Value = capture;
        return new CaptureScope(previous);
    }

    /// <summary>
    /// Marks the calling async flow as running inference under <paramref name="phase"/>,
    /// attributing any completion marks inside the scope. Disposal restores the previous
    /// phase context.
    /// </summary>
    public static IDisposable EnterPhase(ColdStartPhase phase, string? stageName = null)
    {
        PhaseContext? previous = AmbientPhase.Value;
        AmbientPhase.Value = new PhaseContext(phase, stageName);
        return new PhaseScope(previous);
    }

    /// <summary>Attaches the run host's logger for the end-of-run summary line.</summary>
    public void SetLogger(IApplicationLogger? logger)
    {
        lock (gate)
        {
            this.logger = logger;
        }
    }

    /// <summary>
    /// Records the first stage entering execution. Ignored when no capture is active or a
    /// first stage is already recorded.
    /// </summary>
    public static void MarkFirstStageStart(string stageName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(stageName);
        Ambient.Value?.RecordFirstStageStart(stageName);
    }

    /// <summary>
    /// Records the first completed inference at this choke point, attributed to the
    /// ambient phase context. No-op when no capture is active; later marks are ignored.
    /// </summary>
    /// <param name="source">
    /// Choke point or engine label that produced the completion (for example
    /// <c>onnx-run</c>, <c>smoke:genai</c>, <c>qwen3-tts:decode</c>,
    /// <c>inference-worker:tts</c>).
    /// </param>
    public static void MarkInferenceCompleted(string source)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(source);
        ColdStartCapture? capture = Ambient.Value;
        if (capture is null)
        {
            return;
        }

        capture.RecordInference(source, AmbientPhase.Value ?? PhaseContext.Unclassified);
    }

    /// <summary>
    /// Records elapsed milliseconds under a named phase, aggregating across the run
    /// (nested and repeated spans sum). No-op when no capture is active.
    /// </summary>
    public static void RecordPhase(string name, double elapsedMs)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        Ambient.Value?.AddPhase(name, elapsedMs);
    }

    /// <summary>
    /// Records a span, given as <see cref="Stopwatch.GetTimestamp"/> values, under a named phase.
    /// Unlike <see cref="RecordPhase(string, double)"/> this also tracks wall-clock time, so spans
    /// that overlap across threads are not double counted in <see cref="PhaseTotal.WallMs"/>.
    /// No-op when no capture is active.
    /// </summary>
    public static void RecordPhase(string name, long startTimestamp, long endTimestamp)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        Ambient.Value?.AddPhase(name, startTimestamp, endTimestamp);
    }

    /// <summary>Builds immutable evidence from the milestones recorded so far.</summary>
    public PipelineColdStartTiming BuildTiming()
    {
        lock (gate)
        {
            return new PipelineColdStartTiming
            {
                RunElapsedMs = ElapsedMs(startTimestamp, Stopwatch.GetTimestamp()),
                FirstStageStartElapsedMs = ElapsedSinceStart(firstStageStartTimestamp),
                FirstStageStartedStageName = firstStageStartedStageName,
                FirstInferenceCompletionElapsedMs = ElapsedSinceStart(firstInference?.Timestamp),
                FirstInferenceSource = firstInference?.Source,
                FirstInferencePhase = firstInference?.Phase.Phase ?? ColdStartPhase.Unclassified,
                FirstInferenceStageName = firstInference?.Phase.StageName,
                FirstSmokeInferenceCompletionElapsedMs = ElapsedSinceStart(smokeInference?.Timestamp),
                FirstSmokeInferenceSource = smokeInference?.Source,
                FirstStageInferenceCompletionElapsedMs = ElapsedSinceStart(stageInference?.Timestamp),
                FirstStageInferenceSource = stageInference?.Source,
                FirstUnclassifiedInferenceCompletionElapsedMs = ElapsedSinceStart(unclassifiedInference?.Timestamp),
                FirstUnclassifiedInferenceSource = unclassifiedInference?.Source,
                PhaseTotals = SnapshotPhases(),
            };
        }
    }

    private void AddPhase(string name, double elapsedMs) =>
        phases.AddOrUpdate(name, new PhaseAggregate(elapsedMs, 1, elapsedMs, 0), (_, existing) => existing.Add(elapsedMs));

    private void AddPhase(string name, long startTimestamp, long endTimestamp) =>
        phases.AddOrUpdate(
            name,
            static (_, span) => new PhaseAggregate(
                ElapsedMs(span.Start, span.End), 1, ElapsedMs(span.Start, span.End), span.End),
            static (_, existing, span) => existing.Add(span.Start, span.End),
            (Start: startTimestamp, End: endTimestamp));

    private IReadOnlyDictionary<string, PhaseTotal> SnapshotPhases() =>
        phases
            .OrderByDescending(static pair => pair.Value.TotalMs)
            .ToDictionary(
                static pair => pair.Key,
                static pair => new PhaseTotal(pair.Value.TotalMs, pair.Value.Count, pair.Value.WallMs),
                StringComparer.Ordinal);

    /// <summary>Formats a one-line summary of <paramref name="timing"/> for run logs.</summary>
    public static string BuildSummaryMessage(PipelineColdStartTiming timing)
    {
        ArgumentNullException.ThrowIfNull(timing);
        string phases = FormatPhaseTotals(timing.PhaseTotals);
        if (timing.FirstInferenceCompletionElapsedMs is not { } firstInferenceMs)
        {
            return $"Cold start: no inference completed within the run (elapsed {timing.RunElapsedMs:F0} ms).{phases}";
        }

        string phase = timing.FirstInferencePhase switch
        {
            ColdStartPhase.Stage when timing.FirstInferenceStageName is not null =>
                $"stage:{timing.FirstInferenceStageName}",
            ColdStartPhase.Stage => "stage",
            ColdStartPhase.Smoke => "smoke",
            _ => "unclassified",
        };

        string stageStart = timing.FirstStageStartElapsedMs is { } stageStartMs
            ? $" First stage start at {stageStartMs:F0} ms (stage: {timing.FirstStageStartedStageName})."
            : " No stage started.";

        return $"Cold start: pipeline start -> first inference completed in {firstInferenceMs:F0} ms "
            + $"(source: {timing.FirstInferenceSource}, phase: {phase}).{stageStart}{phases}";
    }

    /// <summary>
    /// Formats the largest phase totals (descending) as a compact
    /// <c> Phases: name=123 ms x2, ...</c> suffix. Null when no phases were recorded.
    /// </summary>
    public static string FormatPhaseTotals(IReadOnlyDictionary<string, PhaseTotal> phaseTotals)
    {
        ArgumentNullException.ThrowIfNull(phaseTotals);
        if (phaseTotals.Count == 0)
        {
            return string.Empty;
        }

        IEnumerable<string> entries = phaseTotals
            .Take(6)
            .Select(static pair => FormatPhase(pair.Key, pair.Value));
        return $" Phases: {string.Join(", ", entries)}.";
    }

    private static string FormatPhase(string name, PhaseTotal total)
    {
        string text = total.Count > 1
            ? $"{name}={total.TotalMs:F0} ms x{total.Count}"
            : $"{name}={total.TotalMs:F0} ms";

        // Parallel spans sum to more than the time that actually passed; show the real elapsed time.
        return total.Count > 1 && total.WallMs is { } wall && wall < total.TotalMs * 0.95
            ? $"{text} (wall {wall:F0} ms)"
            : text;
    }

    private void RecordFirstStageStart(string stageName)
    {
        lock (gate)
        {
            firstStageStartTimestamp ??= Stopwatch.GetTimestamp();
            firstStageStartedStageName ??= stageName;
        }
    }

    private void RecordInference(string source, PhaseContext phase)
    {
        // Fast path: this phase's milestone is already recorded. Inference choke points
        // like per-token decode loops mark on every step; after the first record those
        // marks must stay lock-free.
        if (phase.Phase switch
        {
            ColdStartPhase.Smoke => smokeRecorded,
            ColdStartPhase.Stage => stageRecorded,
            _ => unclassifiedRecorded,
        })
        {
            return;
        }

        lock (gate)
        {
            var milestone = new InferenceMilestone(Stopwatch.GetTimestamp(), source, phase);
            firstInference ??= milestone;
            switch (phase.Phase)
            {
                case ColdStartPhase.Smoke:
                    if (!smokeRecorded)
                    {
                        smokeRecorded = true;
                        smokeInference = milestone;
                    }

                    break;
                case ColdStartPhase.Stage:
                    if (!stageRecorded)
                    {
                        stageRecorded = true;
                        stageInference = milestone;
                    }

                    break;
                default:
                    if (!unclassifiedRecorded)
                    {
                        unclassifiedRecorded = true;
                        unclassifiedInference = milestone;
                    }

                    break;
            }
        }
    }

    private double? ElapsedSinceStart(long? milestoneTimestamp) =>
        milestoneTimestamp is { } timestamp ? ElapsedMs(startTimestamp, timestamp) : null;

    private static double ElapsedMs(long start, long end) =>
        Stopwatch.GetElapsedTime(start, end).TotalMilliseconds;

    private sealed class CaptureScope(ColdStartCapture? previous) : IDisposable
    {
        public void Dispose() => Ambient.Value = previous;
    }

    private sealed class PhaseScope(PhaseContext? previous) : IDisposable
    {
        public void Dispose() => AmbientPhase.Value = previous;
    }
}
