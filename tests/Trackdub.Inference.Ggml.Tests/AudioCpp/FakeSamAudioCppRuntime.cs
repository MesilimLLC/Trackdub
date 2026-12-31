
using Trackdub.Inference.Ggml.AudioCpp;

namespace Trackdub.Inference.Ggml.Tests.AudioCpp;

/// <summary>Stands in for the native library. By default speech is the input and the bed is its negation.</summary>
internal sealed class FakeSamAudioCppRuntime : ISamAudioCppRuntime
{
    public Func<float[], SamAudioCppStems> Separate { get; init; } =
        static samples => new SamAudioCppStems([.. samples, .. new float[1920]], [.. samples.Select(static v => -v), .. new float[1920]]);

    public Exception? OpenFailure { get; init; }

    public Action? Opening { get; init; }

    public List<string> OpenedModels { get; } = [];

    public List<int?> PlannedDevices { get; } = [];

    public List<SamAudioCppSettings> Runs { get; } = [];

    public List<float[]> Inputs { get; } = [];

    public int Disposed { get; private set; }

    public Task<ISamAudioCppSession> OpenAsync(string modelPath, int? plannedDeviceIndex, bool strictAdmission, CancellationToken cancellationToken)
    {
        PlannedDevices.Add(plannedDeviceIndex);
        OpenedModels.Add(modelPath);
        Opening?.Invoke();
        return OpenFailure is null ? Task.FromResult<ISamAudioCppSession>(new Session(this)) : throw OpenFailure;
    }

    private sealed class Session(FakeSamAudioCppRuntime runtime) : ISamAudioCppSession
    {
        public string DeviceDescription => "Test Radeon";

        public string LibraryVersion => "0.9.9";

        public SamAudioCppStems Separate(float[] samples, SamAudioCppSettings settings)
        {
            runtime.Runs.Add(settings);
            runtime.Inputs.Add([.. samples]);
            return runtime.Separate(samples);
        }

        public void Dispose() => runtime.Disposed++;
    }
}
