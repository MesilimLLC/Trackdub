using System.Diagnostics;
using Trackdub.Contracts.Pipeline;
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
        if (options.IncludeTts)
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
                $"{row.Target},{row.Iteration},hello={row.HelloMs:0.000},firstTts={row.FirstTtsMs:0.000},secondTts={row.SecondTtsMs:0.000},shutdown={row.ShutdownMs:0.000},total={row.TotalMs:0.000}"));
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

            double firstTtsMs = double.NaN;
            double secondTtsMs = double.NaN;
            if (options.IncludeTts)
            {
                (firstTtsMs, secondTtsMs) = await MeasureTtsAsync(client).ConfigureAwait(false);
            }

            long shutdownStart = Stopwatch.GetTimestamp();
            await client.DisposeAsync().ConfigureAwait(false);
            disposed = true;
            double shutdownMs = Stopwatch.GetElapsedTime(shutdownStart).TotalMilliseconds;
            double totalMs = Stopwatch.GetElapsedTime(totalStart).TotalMilliseconds;
            return new ProbeRow(target.Name, iteration.Value, helloMs, firstTtsMs, secondTtsMs, shutdownMs, totalMs, hello.OnnxRuntimeVersion);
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

    private static async Task<(double FirstMs, double SecondMs)> MeasureTtsAsync(InferenceWorkerClient client)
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

        return (firstMs, secondMs);
    }
}
