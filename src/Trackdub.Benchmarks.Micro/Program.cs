using BenchmarkDotNet.Running;

namespace Trackdub.Benchmarks.Micro;

public static class Program
{
    public static async Task<int> Main(string[] args)
    {
        if (string.Equals(
                Environment.GetEnvironmentVariable(WorkerIpcEchoHost.EnvironmentVariable),
                "1",
                StringComparison.Ordinal))
        {
            return await WorkerIpcEchoHost.RunAsync().ConfigureAwait(false);
        }

        if (args.Length > 0 && string.Equals(args[0], "worker-startup-probe", StringComparison.OrdinalIgnoreCase))
        {
            return await WorkerStartupProbe.RunAsync(args[1..]).ConfigureAwait(false);
        }

        if (args.Length == 0)
        {
            args =
            [
                "--filter",
                "Trackdub.Benchmarks.Micro.AudioResamplingBenchmarks.*",
                "Trackdub.Benchmarks.Micro.DeepFilterNetSignalBenchmarks.*",
                "Trackdub.Benchmarks.Micro.LatentSyncTensorBenchmarks.NormalizeRgba*",
            ];
        }

        BenchmarkSwitcher.FromAssembly(typeof(Program).Assembly).Run(args);
        return 0;
    }
}
