using System.Diagnostics;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Benchmarks.Micro;

internal sealed class WorkerStartupProbe
{
    private readonly ProbeOptions options;

    private WorkerStartupProbe(ProbeOptions options) => this.options = options;

    public static async Task<int> RunAsync(string[] args)
    {
        ProbeOptions options;
        try
        {
            options = ProbeOptions.Parse(args);
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException or OverflowException)
        {
            Console.Error.WriteLine(ex.Message);
            Console.Error.WriteLine(ProbeOptions.Usage);
            return 2;
        }

        return await new WorkerStartupProbe(options).RunAsync().ConfigureAwait(false);
    }

    private async Task<int> RunAsync()
    {
        if (options.IncludeTts && !options.RealKokoro)
        {
            Environment.SetEnvironmentVariable(WorkerIpcEchoHost.EnvironmentVariable, "1");
        }

        List<ProbeRow> rows = await MeasureRowsAsync().ConfigureAwait(false);
        WorkerStartupProbeSummary.Print(options.Targets, rows);
        return 0;
    }

    private async Task<List<ProbeRow>> MeasureRowsAsync()
    {
        var rows = new List<ProbeRow>();
        for (int warmup = 1; warmup <= options.Warmups; warmup++)
        {
            await MeasureRoundAsync(new ProbeIteration(warmup), rows: null).ConfigureAwait(false);
        }

        for (int iteration = 1; iteration <= options.Iterations; iteration++)
        {
            await MeasureRoundAsync(new ProbeIteration(iteration), rows).ConfigureAwait(false);
        }

        return rows;
    }

    private async Task MeasureRoundAsync(ProbeIteration iteration, List<ProbeRow>? rows)
    {
        foreach (ProbeTarget target in options.Targets)
        {
            ProbeRow row = await MeasureAsync(target, iteration).ConfigureAwait(false);
            if (rows is null)
            {
                continue;
            }

            rows.Add(row);
            Console.WriteLine(FormattableString.Invariant(
                $"{row.Target},{row.Iteration},hello={row.HelloMs:0.000},warm={row.WarmMs:0.000},firstTts={row.FirstTtsMs:0.000},secondTts={row.SecondTtsMs:0.000},shutdown={row.ShutdownMs:0.000},total={row.TotalMs:0.000}"));
        }
    }

    private async Task<ProbeRow> MeasureAsync(ProbeTarget target, ProbeIteration iteration)
    {
        long totalStart = Stopwatch.GetTimestamp();
        var client = new InferenceWorkerClient(target.Path);
        bool disposed = false;
        try
        {
            long helloStart = Stopwatch.GetTimestamp();
            WorkerHelloResult hello = await MeasureHelloAsync(client).ConfigureAwait(false);
            double helloMs = Stopwatch.GetElapsedTime(helloStart).TotalMilliseconds;

            double warmMs = double.NaN;
            double firstTtsMs = double.NaN;
            double secondTtsMs = double.NaN;
            if (options.IncludeTts)
            {
                (warmMs, firstTtsMs, secondTtsMs) = await MeasureTtsAsync(client).ConfigureAwait(false);
            }

            long shutdownStart = Stopwatch.GetTimestamp();
            await client.DisposeAsync().ConfigureAwait(false);
            disposed = true;
            double shutdownMs = Stopwatch.GetElapsedTime(shutdownStart).TotalMilliseconds;
            double totalMs = Stopwatch.GetElapsedTime(totalStart).TotalMilliseconds;
            return new ProbeRow(target.Name, iteration.Value, helloMs, warmMs, firstTtsMs, secondTtsMs, shutdownMs, totalMs, hello.OnnxRuntimeVersion);
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Worker startup probe failed for '{target.Name}' iteration {iteration.Value}: {ex.Message}", ex);
        }
        finally
        {
            if (!disposed)
            {
                await client.DisposeAsync().ConfigureAwait(false);
            }
        }
    }

    private static async Task<WorkerHelloResult> MeasureHelloAsync(InferenceWorkerClient client)
    {
        WorkerHelloResult? hello = await client.TryGetHelloAsync(CancellationToken.None).ConfigureAwait(false);
        if (hello is not null)
        {
            return hello;
        }

        string detail;
        try
        {
            await client.WarmTtsAsync(WorkerIpcFixtures.CreatePlan(), CancellationToken.None).ConfigureAwait(false);
            detail = "The discovery handshake failed, but a warm request unexpectedly succeeded.";
        }
        catch (Exception ex)
        {
            detail = ex.Message;
        }

        throw new InvalidOperationException($"The worker did not complete the production handshake. {detail}");
    }

    private async Task<(double WarmMs, double FirstMs, double SecondMs)> MeasureTtsAsync(InferenceWorkerClient client)
    {
        return options.RealKokoro
            ? await MeasureKokoroTtsAsync(client).ConfigureAwait(false)
            : await MeasureEchoTtsAsync(client).ConfigureAwait(false);
    }

    private static async Task<(double WarmMs, double FirstMs, double SecondMs)> MeasureEchoTtsAsync(InferenceWorkerClient client)
    {
        TtsSynthesisRequest request = WorkerIpcFixtures.CreateTtsRequest();
        StageRuntimePlan plan = WorkerIpcFixtures.CreatePlan();

        long firstStart = Stopwatch.GetTimestamp();
        TtsSynthesisResult first = await client.SynthesizeTtsAsync(request, plan, CancellationToken.None).ConfigureAwait(false);
        double firstMs = Stopwatch.GetElapsedTime(firstStart).TotalMilliseconds;

        long secondStart = Stopwatch.GetTimestamp();
        TtsSynthesisResult second = await client.SynthesizeTtsAsync(request, plan, CancellationToken.None).ConfigureAwait(false);
        double secondMs = Stopwatch.GetElapsedTime(secondStart).TotalMilliseconds;

        if (first.WavBytes.Length != WorkerIpcFixtures.WavByteCount || second.WavBytes.Length != WorkerIpcFixtures.WavByteCount)
        {
            throw new InvalidOperationException("The echo worker returned an unexpected payload size.");
        }

        return (double.NaN, firstMs, secondMs);
    }

    private static async Task<(double WarmMs, double FirstMs, double SecondMs)> MeasureKokoroTtsAsync(InferenceWorkerClient client)
    {
        StageRuntimePlan plan = CreateKokoroPlan();
        TtsSynthesisRequest request = WorkerIpcFixtures.CreateTtsRequest();

        long warmStart = Stopwatch.GetTimestamp();
        await client.WarmTtsAsync(plan, CancellationToken.None).ConfigureAwait(false);
        double warmMs = Stopwatch.GetElapsedTime(warmStart).TotalMilliseconds;

        long firstStart = Stopwatch.GetTimestamp();
        TtsSynthesisResult first = await client.SynthesizeTtsAsync(request, plan, CancellationToken.None).ConfigureAwait(false);
        double firstMs = Stopwatch.GetElapsedTime(firstStart).TotalMilliseconds;

        long secondStart = Stopwatch.GetTimestamp();
        TtsSynthesisResult second = await client.SynthesizeTtsAsync(request, plan, CancellationToken.None).ConfigureAwait(false);
        double secondMs = Stopwatch.GetElapsedTime(secondStart).TotalMilliseconds;

        if (first.WavBytes.Length < 1024 || second.WavBytes.Length < 1024)
        {
            throw new InvalidOperationException("The Kokoro worker returned an unexpectedly small payload.");
        }

        return (warmMs, firstMs, secondMs);
    }

    private static StageRuntimePlan CreateKokoroPlan()
    {
        string? entryPath = Environment.GetEnvironmentVariable("TRACKDUB_PROBE_KOKORO_ENTRY");
        if (string.IsNullOrWhiteSpace(entryPath) || !File.Exists(entryPath))
        {
            throw new InvalidOperationException(
                "Set TRACKDUB_PROBE_KOKORO_ENTRY to the absolute path of the Kokoro model.onnx for kokoro-tts mode.");
        }

        string fullEntry = Path.GetFullPath(entryPath);
        string entryDirectory = Path.GetDirectoryName(fullEntry)
            ?? throw new InvalidOperationException("Cannot resolve the Kokoro model directory.");
        string root = string.Equals(Path.GetFileName(entryDirectory), "onnx", StringComparison.OrdinalIgnoreCase)
            ? Path.GetDirectoryName(entryDirectory) ?? entryDirectory
            : entryDirectory;
        return new StageRuntimePlan
        {
            Stage = RuntimeStage.Tts,
            Status = StageRuntimePlanStatus.Ready,
            ModelId = "onnx-community/Kokoro-82M-v1.0-ONNX",
            ModelAlias = "kokoro",
            EngineFamily = "kokoro",
            Variant = "default",
            ExecutionProvider = ParseProbeProvider(),
            RequirePreferredExecutionProvider = false,
            ModelEntryPath = fullEntry,
            ModelRootPath = root,
            ModelEntryRelativePath = Path.GetFileName(fullEntry),
            ModelRevisionHash = "1939ad2a8e416c0acfeecc08a694d14ef25f2231",
            DeviceIndex = 0,
        };
    }

    private static ExecutionProviderKind ParseProbeProvider()
    {
        if (!Enum.TryParse(Environment.GetEnvironmentVariable("TRACKDUB_PROBE_KOKORO_PROVIDER"), ignoreCase: true, out ExecutionProviderKind provider)
            || !Enum.IsDefined(provider))
        {
            throw new ArgumentException(
                "Set TRACKDUB_PROBE_KOKORO_PROVIDER to a defined execution provider (for example Cpu or Cuda).");
        }

        return provider;
    }
}
