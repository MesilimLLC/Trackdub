using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Benchmarks.Micro;

internal static class WorkerIpcFixtures
{
    public const int WavByteCount = 256 * 1024;
    public const int SampleRate = 24_000;

    public static byte[] CreateWavBytes()
    {
        byte[] bytes = new byte[WavByteCount];
        for (int index = 0; index < bytes.Length; index++)
        {
            bytes[index] = (byte)(((index * 31) + 17) % 251);
        }

        return bytes;
    }

    public static TtsSynthesisRequest CreateTtsRequest() =>
        new(
            "This is a representative inference worker request for measuring the production framed JSON protocol.",
            "en-us",
            new VoiceCatalogEntry("af_heart", "en-us", "female", "Heart"),
            Speed: 1.0f,
            TargetDurationSeconds: 5.0);

    public static StageRuntimePlan CreatePlan() =>
        new()
        {
            Stage = RuntimeStage.Tts,
            Status = StageRuntimePlanStatus.Ready,
            ModelId = "kokoro-benchmark",
            ModelAlias = "kokoro",
            EngineFamily = "kokoro",
            Variant = "default",
            ExecutionProvider = ExecutionProviderKind.Cuda,
            RequirePreferredExecutionProvider = true,
            ModelEntryPath = "kokoro.onnx",
            ModelRootPath = "models/kokoro",
            ModelEntryRelativePath = "kokoro.onnx",
            ModelRevisionHash = "benchmark",
            DeviceIndex = 0,
        };

    public static WorkerTtsResult CreateWorkerTtsResult(byte[] wavBytes) =>
        new(
            Convert.ToBase64String(wavBytes),
            wavBytes.Length / 2,
            SampleRate,
            "kokoro-benchmark",
            "af_heart",
            "benchmark-echo",
            new StageRuntimeExecutionSummary("benchmark-echo", "benchmark-echo", "kokoro-benchmark"));

    public static string GetWorkerExecutablePath()
    {
        string fileName = OperatingSystem.IsWindows()
            ? "Trackdub.Benchmarks.Micro.exe"
            : "Trackdub.Benchmarks.Micro";
        string path = Path.Join(AppContext.BaseDirectory, fileName);
        return File.Exists(path)
            ? path
            : throw new FileNotFoundException("The benchmark echo worker executable was not found.", path);
    }
}
