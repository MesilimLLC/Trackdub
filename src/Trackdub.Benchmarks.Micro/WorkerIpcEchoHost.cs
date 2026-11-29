using Trackdub.Inference.Onnx.Worker;

namespace Trackdub.Benchmarks.Micro;

internal static class WorkerIpcEchoHost
{
    public const string EnvironmentVariable = "TRACKDUB_BDN_WORKER_IPC_ECHO";

    public static async Task<int> RunAsync()
    {
        Stream input = Console.OpenStandardInput();
        Stream output = Console.OpenStandardOutput();
        byte[] wavBytes = WorkerIpcFixtures.CreateWavBytes();

        try
        {
            while (await InferenceWorkerProtocol.ReadAsync(input, CancellationToken.None).ConfigureAwait(false) is { } message)
            {
                switch (message.Kind)
                {
                    case InferenceWorkerProtocol.Shutdown:
                        return 0;
                    case InferenceWorkerProtocol.Cancel:
                        break;
                    case InferenceWorkerProtocol.Hello:
                        await WriteResultAsync(
                            output,
                            message.Id,
                            new WorkerHelloResult(
                                InferenceWorkerProtocol.Version,
                                InferenceWorkerProtocol.BuildStamp,
                                "benchmark",
                                CudaAvailable: false,
                                "Benchmark echo worker")).ConfigureAwait(false);
                        break;
                    case InferenceWorkerProtocol.TtsSynthesize:
                        _ = InferenceWorkerProtocol.FromPayload<WorkerTtsRequest>(message.Payload);
                        await WriteResultAsync(
                            output,
                            message.Id,
                            WorkerIpcFixtures.CreateWorkerTtsResult(wavBytes),
                            wavBytes).ConfigureAwait(false);
                        break;
                    default:
                        await InferenceWorkerProtocol.WriteAsync(
                            output,
                            new WorkerMessage(message.Id, InferenceWorkerProtocol.Error)
                            {
                                Error = $"Unsupported benchmark echo worker request '{message.Kind}'.",
                                ErrorType = nameof(NotSupportedException),
                            },
                            CancellationToken.None).ConfigureAwait(false);
                        break;
                }
            }

            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Benchmark echo worker failed: {ex}");
            return 1;
        }
    }

    private static Task WriteResultAsync<T>(Stream output, long id, T result, byte[]? binaryPayload = null) =>
        InferenceWorkerProtocol.WriteAsync(
            output,
            new WorkerMessage(id, InferenceWorkerProtocol.Result, InferenceWorkerProtocol.ToPayload(result))
            {
                BinaryPayload = binaryPayload,
            },
            CancellationToken.None);
}
