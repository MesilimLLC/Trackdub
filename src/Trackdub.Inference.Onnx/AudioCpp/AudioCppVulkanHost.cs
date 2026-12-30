using System.Globalization;
using System.Runtime.InteropServices;
using Trackdub.Inference.Ggml.AudioCpp;
using Trackdub.Inference.Ggml.Vulkan;
using Trackdub.Inference.Onnx.SamAudio;

namespace Trackdub.Inference.Onnx.AudioCpp;

/// <summary>The machine's Vulkan devices, and SAM-Audio through the audio.cpp C API on one of them.</summary>
internal sealed class AudioCppVulkanHost(AudioCppLibraryLocator locator) : IAudioCppVulkanHost
{
    public static AudioCppVulkanHost FromComponentDirectory(string? managedDirectory) =>
        new(AudioCppLibraryLocator.FromEnvironment(managedDirectory));

    private const string VulkanBackend = "vulkan";
    private const string ModelFamily = "sam_audio";

    // SAM-Audio is registered as offline speech-to-speech, not as the "sep" task.
    private const string TaskName = "s2s";
    private const string ModeName = "offline";
    private const string TargetOutput = "target";
    private const string ResidualOutput = "residual";

    public IReadOnlyList<VulkanDevice> Devices() => VulkanDevices.Enumerate();

    public ISamAudioCppSession Open(string modelPath, VulkanDeviceChoice device)
    {
        string libraryPath = locator.Find() ?? throw new InvalidOperationException(locator.DescribeMissing());
        Session session = new(AudioCppNative.Load(libraryPath));
        try
        {
            session.Open(modelPath, device);
            return session;
        }
        catch
        {
            session.Dispose();
            throw;
        }
    }

    private sealed class Session(AudioCppNative native) : ISamAudioCppSession
    {
        private nint registry;
        private nint model;
        private nint session;

        public string DeviceDescription { get; private set; } = string.Empty;

        public string LibraryVersion => native.BuildVersion;

        public void Open(string modelPath, VulkanDeviceChoice device)
        {
            native.Check(native.RegistryCreate(0, out registry), "create its model registry");
            LoadModel(modelPath);

            AudioCppNative.BackendConfig backend = new()
            {
                Backend = VulkanBackend,
                Device = device.Index,
                Threads = Math.Clamp(Environment.ProcessorCount / 2, 1, 8),
            };
            native.Check(native.SessionCreate(model, TaskName, ModeName, in backend, 0, out session), "start SAM-Audio on Vulkan");
            VerifyDevice(device);
        }

        public SamAudioCppStems Separate(float[] samples, SamAudioCppSettings settings)
        {
            nint request = native.RequestCreate();
            if (request == 0)
            {
                throw new InvalidOperationException("audio.cpp could not create a request.");
            }

            nint result = 0;
            try
            {
                native.Check(native.RequestSetText(request, settings.Prompt, 0), "set the prompt");
                native.Check(
                    native.RequestSetAudio(request, samples, (nuint)samples.Length, SamAudioModelConstants.SampleRate, 1),
                    "accept the audio");
                SetOption(request, "seed", settings.Seed);
                SetOption(request, "num_inference_steps", settings.Steps);
                native.Check(native.SessionRun(session, request, out result), "separate the audio");
                return ReadStems(result);
            }
            finally
            {
                // The C API defines freeing a null handle as a no-op.
                native.ResultFree(result);
                native.RequestFree(request);
            }
        }

        public void Dispose()
        {
            native.SessionFree(session);
            native.ModelFree(model);
            native.RegistryFree(registry);
            session = model = registry = 0;
        }

        private void LoadModel(string modelPath)
        {
            nint nativePath = AllocateNativePath(modelPath);
            try
            {
                AudioCppNative.ModelConfig config = new() { FamilyHint = ModelFamily };
                native.Check(native.ModelLoad(registry, nativePath, in config, 0, out model), "load the SAM-Audio model");
            }
            finally
            {
                Marshal.FreeCoTaskMem(nativePath);
            }
        }

        private void VerifyDevice(VulkanDeviceChoice device)
        {
            native.Check(
                native.SessionBackend(session, out nint backend, out int index, out _, out nint description),
                "report its device");
            string actual = AudioCppNative.Text(backend);
            if (!string.Equals(actual, VulkanBackend, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException($"audio.cpp ran SAM-Audio on '{actual}' instead of Vulkan.");
            }

            DeviceDescription = AudioCppNative.Text(description);
            if (index != device.Index)
            {
                throw new InvalidOperationException(
                    $"audio.cpp ran SAM-Audio on Vulkan device {index} '{DeviceDescription}' instead of device {device.Index}. " +
                    $"Set {VulkanDevices.DeviceVariable} to the device number to use.");
            }

            if (device.ExpectedName is { } expected && !string.Equals(expected, DeviceDescription, StringComparison.Ordinal))
            {
                throw new InvalidOperationException(
                    $"audio.cpp picked Vulkan device {index} '{DeviceDescription}' where '{expected}' was expected. " +
                    $"Set {VulkanDevices.DeviceVariable} to the device number to use.");
            }
        }

        private void SetOption(nint request, string key, int value) =>
            native.Check(
                native.RequestSetOption(request, key, value.ToString(CultureInfo.InvariantCulture)), $"set the option '{key}'");

        private SamAudioCppStems ReadStems(nint result)
        {
            Dictionary<string, float[]> outputs = new(StringComparer.Ordinal);
            nuint count = native.ResultNamedAudioCount(result);
            for (nuint i = 0; i < count; i++)
            {
                native.Check(
                    native.ResultNamedAudio(result, i, out nint id, out nint data, out nuint frames, out int rate, out int channels),
                    "return its audio");
                if (rate != SamAudioModelConstants.SampleRate || channels != 1)
                {
                    throw new InvalidOperationException($"audio.cpp returned {channels}-channel audio at {rate} Hz; mono 48 kHz was expected.");
                }

                float[] samples = new float[checked((int)frames)];
                Marshal.Copy(data, samples, 0, samples.Length);
                outputs[AudioCppNative.Text(id)] = samples;
            }

            return outputs.TryGetValue(TargetOutput, out float[]? target) && outputs.TryGetValue(ResidualOutput, out float[]? residual)
                ? new SamAudioCppStems(target, residual)
                : throw new InvalidOperationException(
                    $"audio.cpp returned [{string.Join(", ", outputs.Keys)}] instead of '{TargetOutput}' and '{ResidualOutput}'.");
        }

        /// <summary>
        /// audio.cpp builds a <c>std::filesystem::path</c> from the narrow string, which Windows reads in the process's
        /// ANSI code page, not as UTF-8.
        /// </summary>
        private static nint AllocateNativePath(string path)
        {
            if (!OperatingSystem.IsWindows())
            {
                return Marshal.StringToCoTaskMemUTF8(path);
            }

            nint ansi = Marshal.StringToCoTaskMemAnsi(path);
            if (string.Equals(Marshal.PtrToStringAnsi(ansi), path, StringComparison.Ordinal))
            {
                return ansi;
            }

            Marshal.FreeCoTaskMem(ansi);
            throw new InvalidOperationException(
                $"The model path '{path}' has characters that audio.cpp cannot open on this system. Use a model folder without them.");
        }
    }
}
