using System.Buffers.Binary;
using System.Text;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Ggml.Whisper;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.Tests.Whisper;

public sealed class WhisperCppAudioTranscriptionEngineTests
{
    private sealed class ThrowingPlanner : IRuntimePlanner
    {
        public Task<StageRuntimePlan> PlanAsync(
            StageRuntimePlanningRequest request,
            CancellationToken cancellationToken = default) =>
            throw new InvalidOperationException("The plan overload should not plan again.");
    }

    private sealed class ScriptedSession(IReadOnlyList<WhisperCppTranscript> responses) : IWhisperCppSession
    {
        private readonly Queue<WhisperCppTranscript> responses = new(responses);

        public string LibraryVersion => "1.9.6";

        public string DeviceDescription => "Test Vulkan GPU";

        public int DeviceIndex => 1;

        public List<int> SampleLengths { get; } = [];

        public WhisperCppTranscript Transcribe(
            float[] mono16K,
            WhisperCppOptions options,
            CancellationToken cancellationToken)
        {
            SampleLengths.Add(mono16K.Length);
            return responses.Dequeue();
        }

        public void Dispose()
        {
        }
    }

    private sealed class FakeRuntime(IWhisperCppSession session) : IWhisperCppRuntime
    {
        public string? ModelPath { get; private set; }
        public int? DeviceIndex { get; private set; }
        public bool? StrictAdmission { get; private set; }

        public Task<IWhisperCppSession> OpenAsync(
            string modelPath,
            int? deviceIndex,
            bool strictAdmission,
            CancellationToken cancellationToken = default)
        {
            ModelPath = modelPath;
            DeviceIndex = deviceIndex;
            StrictAdmission = strictAdmission;
            return Task.FromResult(session);
        }
    }

    private static StageRuntimePlan CreatePlan(string modelPath) =>
        new()
        {
            Stage = RuntimeStage.Asr,
            Status = StageRuntimePlanStatus.Ready,
            ModelId = "ggml-org/whisper-base-ggml",
            ModelAlias = "whisper-cpp-base",
            EngineFamily = WhisperCppAudioTranscriptionEngine.EngineFamilyName,
            BackendId = RuntimeBackendIds.Ggml,
            ExecutionProvider = ExecutionProviderKind.Vulkan,
            ModelEntryPath = modelPath,
            ModelEntryRelativePath = Path.GetFileName(modelPath),
            ModelRootPath = Path.GetDirectoryName(modelPath),
            DeviceIndex = 1,
        };

    private static WhisperCppAudioTranscriptionEngine CreateEngine(IWhisperCppRuntime runtime) =>
        new(new ThrowingPlanner(), runtime);

    private static string WriteWav(string directory, int seconds = 1, short sample = 8192)
    {
        int frames = 16000 * seconds;
        byte[] bytes = new byte[44 + (frames * 2)];
        Encoding.ASCII.GetBytes("RIFF").CopyTo(bytes, 0);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(4), (uint)(36 + (frames * 2)));
        Encoding.ASCII.GetBytes("WAVE").CopyTo(bytes, 8);
        Encoding.ASCII.GetBytes("fmt ").CopyTo(bytes, 12);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(16), 16);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(20), 1);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(22), 1);
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(24), 16000);
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(28), 32000);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(32), 2);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(34), 16);
        Encoding.ASCII.GetBytes("data").CopyTo(bytes, 36);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(40), (uint)(frames * 2));
        for (int frame = 0; frame < frames; frame++)
        {
            BinaryPrimitives.WriteInt16LittleEndian(bytes.AsSpan(44 + (frame * 2)), sample);
        }

        string path = Path.Join(directory, "audio.wav");
        File.WriteAllBytes(path, bytes);
        return path;
    }

    [Fact]
    public async Task TranscribeAsync_ReadsOnlyTheRequestedRegion_AndReportsSelectedDeviceEvidence()
    {
        string directory = Path.Join(Path.GetTempPath(), $"whispercpp-engine-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        try
        {
            string audioPath = WriteWav(directory, seconds: 2);
            string modelPath = Path.Join(directory, "model.bin");
            File.WriteAllBytes(modelPath, []);
            ScriptedSession session = new([
                new WhisperCppTranscript("en", [
                    new WhisperCppSegment(0, 100, "hello", [])
                ]),
            ]);
            FakeRuntime runtime = new(session);
            WhisperCppAudioTranscriptionEngine engine = CreateEngine(runtime);

            IReadOnlyList<RecognizedTranscriptSegment> result = await engine.TranscribeAsync(
                new AudioTranscriptionRequest(audioPath, [new SpeechRegion(3, 0.5, 1.5)]),
                CreatePlan(modelPath) with { StrictAdmission = true },
                CancellationToken.None);

            RecognizedTranscriptSegment segment = Assert.Single(result);
            Assert.Equal(3, segment.Index);
            Assert.Equal(0.5, segment.StartSeconds, 3);
            Assert.Equal(1.5, segment.EndSeconds, 3);
            Assert.Equal("hello", segment.Text);
            Assert.Equal(modelPath, runtime.ModelPath);
            Assert.Equal([16000], session.SampleLengths);
            Assert.Equal(1, runtime.DeviceIndex);
            Assert.True(runtime.StrictAdmission);

            StageRuntimeExecutionSummary summary = engine.LastExecutionSummary!;
            Assert.Equal(RuntimeBackendIds.Ggml, summary.BackendId);
            Assert.Equal("1.9.6", summary.BackendVersion);
            Assert.Equal(RuntimeAccelerationKind.Gpu, summary.PlannedAcceleration);
            Assert.Null(summary.VerifiedAcceleration);
            Assert.Equal(RuntimeExecutionVerificationLevels.SelectedProviderOnly, summary.ExecutionVerificationLevel);
            Assert.Contains("not attested", summary.BootstrapDetail, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task TranscribeAsync_RejectsAPlanForAnotherBackendOrProvider()
    {
        string directory = Path.Join(Path.GetTempPath(), $"whispercpp-engine-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        try
        {
            string audioPath = WriteWav(directory);
            string modelPath = Path.Join(directory, "model.bin");
            File.WriteAllBytes(modelPath, []);
            FakeRuntime runtime = new(new ScriptedSession([
                new WhisperCppTranscript("en", [
                    new WhisperCppSegment(0, 100, "rejected plans must not transcribe", [])
                ]),
            ]));
            WhisperCppAudioTranscriptionEngine engine = CreateEngine(runtime);

            StageRuntimePlan wrongBackend = CreatePlan(modelPath) with { BackendId = RuntimeBackendIds.Onnx };
            await Assert.ThrowsAsync<InvalidOperationException>(() => engine.TranscribeAsync(
                new AudioTranscriptionRequest(audioPath, [new SpeechRegion(0, 0, 1)]),
                wrongBackend,
                CancellationToken.None));

            StageRuntimePlan wrongProvider = CreatePlan(modelPath) with { ExecutionProvider = ExecutionProviderKind.Cpu };
            await Assert.ThrowsAsync<InvalidOperationException>(() => engine.TranscribeAsync(
                new AudioTranscriptionRequest(audioPath, [new SpeechRegion(0, 0, 1)]),
                wrongProvider,
                CancellationToken.None));
            Assert.Null(runtime.ModelPath);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task TranscribeAsync_NoRegionsInShortAudio_TranscribesTheWholeFileAsOneFallbackRegion()
    {
        string directory = Path.Join(Path.GetTempPath(), $"whispercpp-engine-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        try
        {
            string audioPath = WriteWav(directory, seconds: 1);
            string modelPath = Path.Join(directory, "model.bin");
            File.WriteAllBytes(modelPath, []);
            ScriptedSession session = new([
                new WhisperCppTranscript("en", [
                    new WhisperCppSegment(0, 100, "hello", [])
                ]),
            ]);
            FakeRuntime runtime = new(session);
            WhisperCppAudioTranscriptionEngine engine = CreateEngine(runtime);

            IReadOnlyList<RecognizedTranscriptSegment> result = await engine.TranscribeAsync(
                new AudioTranscriptionRequest(audioPath, []),
                CreatePlan(modelPath),
                CancellationToken.None);

            RecognizedTranscriptSegment segment = Assert.Single(result);
            Assert.Equal(0, segment.Index);
            Assert.Equal(0.0, segment.StartSeconds, 3);
            Assert.Equal(1.0, segment.EndSeconds, 3);
            Assert.Equal("hello", segment.Text);
            Assert.Equal(modelPath, runtime.ModelPath);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task TranscribeAsync_NoSpeechInLongAudio_DoesNotOpenTheModel()
    {
        string directory = Path.Join(Path.GetTempPath(), $"whispercpp-engine-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        try
        {
            string audioPath = WriteWav(directory, seconds: 30, sample: 0);
            string modelPath = Path.Join(directory, "model.bin");
            File.WriteAllBytes(modelPath, []);
            FakeRuntime runtime = new(new ScriptedSession([]));
            WhisperCppAudioTranscriptionEngine engine = CreateEngine(runtime);

            IReadOnlyList<RecognizedTranscriptSegment> result = await engine.TranscribeAsync(
                new AudioTranscriptionRequest(audioPath, []),
                CreatePlan(modelPath),
                CancellationToken.None);

            Assert.Empty(result);
            Assert.Null(runtime.ModelPath);
            Assert.Equal("not-run", engine.LastExecutionSummary!.SelectedProvider);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
}
