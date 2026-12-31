using Trackdub.Contracts;
using Trackdub.Contracts.Licensing;
using Trackdub.Domain;
using Trackdub.Inference.Audio;
using Trackdub.Inference.Onnx;
using Trackdub.Inference.Onnx.Audio;
using Trackdub.Inference.Onnx.DeepFilterNet;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Composition.DeepFilterNet;

public sealed class DeepFilterNetEnhancementEngine : ISpeechAudioEnhancementService
{
    // Upstream enhance(atten_lim_db): cap noise suppression so some of the source stays in.
    // Unlimited suppression smeared speech enough to cost ASR words on real clips; 6 dB kept
    // transcripts on par with the unprocessed audio.
    public const double DefaultAttenuationLimitDb = 6;

    private readonly DeepFilterNetModelPaths modelPaths;
    private readonly double attenuationLimitDb;
    private readonly ExecutionProviderKind provider;
    private readonly bool requirePreferredProvider;
    private readonly bool hasExplicitProviderPreference;

    public DeepFilterNetEnhancementEngine(
        DeepFilterNetModelPaths modelPaths,
        double attenuationLimitDb = DefaultAttenuationLimitDb,
        ExecutionProviderKind provider = ExecutionProviderKind.Cpu,
        bool requirePreferredProvider = false,
        bool hasExplicitProviderPreference = false)
    {
        this.modelPaths = modelPaths ?? throw new ArgumentNullException(nameof(modelPaths));
        ArgumentOutOfRangeException.ThrowIfNegative(attenuationLimitDb);
        if (!Enum.IsDefined(provider))
        {
            throw new ArgumentOutOfRangeException(nameof(provider), provider, "Unknown execution provider kind.");
        }
        this.attenuationLimitDb = attenuationLimitDb;
        this.provider = provider;
        this.requirePreferredProvider = requirePreferredProvider;
        this.hasExplicitProviderPreference = hasExplicitProviderPreference;
    }

    public async Task<SpeechAudioEnhancementResult> EnhanceAsync(
        SpeechAudioEnhancementRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentException.ThrowIfNullOrWhiteSpace(request.SourceAudioPath);
        ArgumentException.ThrowIfNullOrWhiteSpace(request.DestinationPath);
        cancellationToken.ThrowIfCancellationRequested();

        if (!modelPaths.AllFilesExist())
        {
            throw new RequiredModelNotAvailableException(
                "Rikorose/DeepFilterNet3",
                modelPaths.RootDirectory);
        }

        string fullSourcePath = Path.GetFullPath(request.SourceAudioPath);
        if (!File.Exists(fullSourcePath))
        {
            throw new FileNotFoundException("Source speech audio file was not found.", fullSourcePath);
        }

        string fullDestinationPath = Path.GetFullPath(request.DestinationPath);
        Directory.CreateDirectory(Path.GetDirectoryName(fullDestinationPath)!);
        if (File.Exists(fullDestinationPath))
        {
            File.Delete(fullDestinationPath);
        }

        using IAudioSamples audio = await WaveAudioReader
            .ReadMonoPcm16Async(fullSourcePath, cancellationToken)
            .ConfigureAwait(false);
        using IAudioSamples resampled = AudioResampler.CreateResampledStream(
            audio, DeepFilterNetSignalProcessor.SampleRate);

        using DeepFilterNetModelSessions sessions = await DeepFilterNetModelSessions
            .CreateAsync(
                modelPaths,
                provider,
                cancellationToken,
                hasExplicitProviderPreference,
                allowTrtInitFallback: !requirePreferredProvider)
            .ConfigureAwait(false);

        EnsureRequiredProvider(provider, sessions.Enc.SelectedProvider, requirePreferredProvider);

        string partialPath = fullDestinationPath + ".partial";
        long sampleFrames;
        try
        {
            await using (var destination = new FileStream(
                partialPath, FileMode.Create, FileAccess.Write, FileShare.None,
                bufferSize: 8192, FileOptions.Asynchronous | FileOptions.SequentialScan))
            {
                var writer = await StreamingMonoPcm16WaveWriter.CreateAsync(
                    destination,
                    DeepFilterNetStreamingEnhancer.GetOutputSampleCount(resampled.SampleFrameCount),
                    DeepFilterNetSignalProcessor.SampleRate,
                    cancellationToken).ConfigureAwait(false);
                sampleFrames = await DeepFilterNetStreamingEnhancer
                    .EnhanceAsync(resampled, sessions, ToLinearLimit(attenuationLimitDb),
                        writer.WriteAsync, cancellationToken)
                    .ConfigureAwait(false);
                await writer.CompleteAsync(cancellationToken).ConfigureAwait(false);
            }

            File.Move(partialPath, fullDestinationPath, overwrite: true);
        }
        catch
        {
            if (File.Exists(partialPath))
            {
                File.Delete(partialPath);
            }

            throw;
        }

        double durationSeconds = (double)sampleFrames / DeepFilterNetSignalProcessor.SampleRate;

        return new SpeechAudioEnhancementResult(
            fullDestinationPath,
            durationSeconds,
            DeepFilterNetSignalProcessor.SampleRate,
            ChannelCount: 1,
            SampleFrames: sampleFrames,
            Backend: SpeechAudioEnhancementBackend.DeepFilterNet,
            BackendProfile: BuildBackendProfile(
                attenuationLimitDb,
                provider == ExecutionProviderKind.Cpu ? null : sessions.Enc.SelectedProvider),
            SelectedExecutionProvider: sessions.Enc.SelectedProvider);
    }

    // CPU runs keep the historical profile byte-identical; GPU runs append the
    // encoder lease's effective provider label so provenance/resume can tell
    // which provider actually produced the enhanced audio (including fallbacks).
    internal static string BuildBackendProfile(double attenuationLimitDb, string? selectedProviderTag)
    {
        string profile = attenuationLimitDb > 0
            ? FormattableString.Invariant($"atten-lim-{attenuationLimitDb:0.#}db")
            : "unlimited";
        return string.IsNullOrWhiteSpace(selectedProviderTag)
            ? profile
            : $"{profile}/{selectedProviderTag}";
    }

    // AllowTrtInitFallback only disables TensorRT's own init fallback; bootstrap and
    // session-options fallbacks can still resolve a different provider (for example
    // CPU when CUDA has no driver). Hard-pinned runs must reject that mismatch instead
    // of silently enhancing audio on a provider the caller forbade.
    internal static void EnsureRequiredProvider(
        ExecutionProviderKind requestedProvider,
        string selectedProvider,
        bool requirePreferredProvider)
    {
        if (!requirePreferredProvider)
        {
            return;
        }

        string requestedLabel = ProviderNames.FormatProviderLabel(requestedProvider);
        if (!string.Equals(selectedProvider, requestedLabel, StringComparison.Ordinal))
        {
            throw new InvalidOperationException(
                $"DeepFilterNet speech enhancement requires execution provider '{requestedLabel}', "
                + $"but the encoder session selected '{selectedProvider}'.");
        }
    }

    internal static float ToLinearLimit(double attenuationLimitDb) =>
        attenuationLimitDb > 0 ? (float)Math.Pow(10, -attenuationLimitDb / 20) : 0f;
}
