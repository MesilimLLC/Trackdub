using System.Diagnostics;
using Trackdub.Composition.NvidiaAfx;
using Trackdub.Contracts;
using Trackdub.Infrastructure.Components.NvidiaAfx;

namespace Trackdub.Composition.Tests;

public sealed class NvidiaAfxWorkerIsolationLiveTests
{
    [Fact]
    public async Task Studio_voice_runs_out_of_process_at_48k_for_44_1k_input_without_loading_afx_in_host()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        string? runtimeRoot = Environment.GetEnvironmentVariable(NvidiaAfxRuntimePathResolver.RuntimeRootEnvironmentVariable);
        if (string.IsNullOrWhiteSpace(runtimeRoot) || !Directory.Exists(runtimeRoot))
        {
            return;
        }

        string? workerExe = NvidiaAfxWorkerClient.ResolveWorkerExecutablePath();
        Assert.NotNull(workerExe);
        Assert.True(NvidiaAfxWorkerClient.ShouldUseOutOfProcessWorker());

        string architectureBucket = new NvidiaAfxArchitectureDetector().DetectArchitectureBucket();
        NvidiaAfxWorkerResponse probe = await NvidiaAfxWorkerClient.ExecuteAsync(
            new NvidiaAfxWorkerRequest(
                NvidiaAfxWorkerCommands.Probe,
                runtimeRoot,
                NvidiaAfxProfile.StudioVoice,
                ArchitectureBucket: architectureBucket,
                SampleRate: 48000),
            CancellationToken.None);
        Assert.True(probe.Succeeded, probe.FailureReason);
        Assert.Equal(48000, probe.OutputSampleRate);

        string tempDir = Path.Join(Path.GetTempPath(), $"trackdub-afx-worker-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string sourcePath = Path.Join(tempDir, "input_44k.wav");
            string destPath = Path.Join(tempDir, "output.wav");
            WriteToneMonoPcm16Wav(sourcePath, sampleRate: 44100, sampleFrames: 44100);

            NvidiaAfxWorkerResponse enhanced = await NvidiaAfxWorkerClient.ExecuteAsync(
                new NvidiaAfxWorkerRequest(
                    NvidiaAfxWorkerCommands.Enhance,
                    runtimeRoot,
                    NvidiaAfxProfile.StudioVoice,
                    ArchitectureBucket: architectureBucket,
                    SourceAudioPath: sourcePath,
                    DestinationPath: destPath,
                    IntensityRatio: 1.0f),
                CancellationToken.None);

            Assert.True(enhanced.Succeeded, enhanced.FailureReason);
            Assert.Equal(48000, enhanced.OutputSampleRate);
            Assert.Equal(NvidiaAfxIntegration.StudioVoiceHighQualitySelector, enhanced.BackendProfile);
            Assert.True(File.Exists(destPath));
            Assert.True(enhanced.SampleFrames >= 47000);

            // Prove NVAudioEffects.dll was never loaded into this host process.
            using Process current = Process.GetCurrentProcess();
            bool hostLoadedAfx = current.Modules
                .Cast<ProcessModule>()
                .Any(m => string.Equals(Path.GetFileName(m.FileName), "NVAudioEffects.dll", StringComparison.OrdinalIgnoreCase));
            Assert.False(hostLoadedAfx, "NVAudioEffects.dll should stay isolated inside Trackdub.AfxWorker.exe.");
        }
        finally
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }

    private static void WriteToneMonoPcm16Wav(string path, int sampleRate, int sampleFrames)
    {
        int dataBytes = sampleFrames * sizeof(short);
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);
        writer.Write("RIFF"u8);
        writer.Write(36 + dataBytes);
        writer.Write("WAVEfmt "u8);
        writer.Write(16);
        writer.Write((short)1);
        writer.Write((short)1);
        writer.Write(sampleRate);
        writer.Write(sampleRate * sizeof(short));
        writer.Write((short)sizeof(short));
        writer.Write((short)16);
        writer.Write("data"u8);
        writer.Write(dataBytes);
        for (int i = 0; i < sampleFrames; i++)
        {
            short sample = (short)(MathF.Sin(2f * MathF.PI * 220f * i / sampleRate) * 6000f);
            writer.Write(sample);
        }
    }
}
