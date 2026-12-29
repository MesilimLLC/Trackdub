using System.Text;
using System.Text.Json;
using Trackdub.Composition.NvidiaAfx;
using Trackdub.Inference.Onnx.Audio;

var utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
Console.InputEncoding = utf8NoBom;
Console.OutputEncoding = utf8NoBom;

NvidiaAfxWorkerResponse response;
try
{
    string raw = await Console.In.ReadToEndAsync().ConfigureAwait(false);
    NvidiaAfxWorkerRequest? request = JsonSerializer.Deserialize<NvidiaAfxWorkerRequest>(
        raw,
        NvidiaAfxWorkerProtocol.JsonOptions);
    response = request is null
        ? new NvidiaAfxWorkerResponse(false, "Empty NVIDIA AFX worker request.")
        : request.Command switch
        {
            NvidiaAfxWorkerCommands.Probe => RunProbe(request),
            NvidiaAfxWorkerCommands.Enhance => await RunEnhanceAsync(request).ConfigureAwait(false),
            _ => new NvidiaAfxWorkerResponse(false, $"Unknown NVIDIA AFX worker command '{request.Command}'."),
        };
}
catch (JsonException ex)
{
    Console.Error.WriteLine($"[afx-worker] invalid request JSON: {ex}");
    response = new NvidiaAfxWorkerResponse(false, ex.Message);
}
catch (NotSupportedException ex)
{
    Console.Error.WriteLine($"[afx-worker] unsupported request: {ex}");
    response = new NvidiaAfxWorkerResponse(false, ex.Message);
}
catch (ArgumentException ex)
{
    Console.Error.WriteLine($"[afx-worker] invalid argument: {ex}");
    response = new NvidiaAfxWorkerResponse(false, ex.Message);
}
catch (InvalidOperationException ex)
{
    Console.Error.WriteLine($"[afx-worker] invalid operation: {ex}");
    response = new NvidiaAfxWorkerResponse(false, ex.Message);
}
catch (Exception ex)
{
    Console.Error.WriteLine($"[afx-worker] unhandled error: {ex}");
    response = new NvidiaAfxWorkerResponse(false, ex.Message);
}

Console.Out.Write(JsonSerializer.Serialize(response, NvidiaAfxWorkerProtocol.JsonOptions));
await Console.Out.FlushAsync().ConfigureAwait(false);
return response.Succeeded ? 0 : 1;

static NvidiaAfxWorkerResponse RunProbe(NvidiaAfxWorkerRequest request)
{
    if (request.SampleRate <= 0)
    {
        return new NvidiaAfxWorkerResponse(
            false,
            $"Probe requires a positive SampleRate; received {request.SampleRate}.");
    }

    NvidiaAfxProfileDefinition profile = NvidiaAfxProfileCatalog.GetDefinition(request.Profile);
    using NvidiaAfxSession session = NvidiaAfxSession.Create(
        profile,
        request.RuntimeRoot,
        request.SampleRate,
        intensityRatio: profile.SupportsIntensityRatio ? 1.0f : 0f,
        request.ArchitectureBucket);

    int frameSamples = checked((int)session.NumInputSamplesPerFrame);
    float[] frame = new float[frameSamples];
    float[]? farEnd = profile.RequiresFarEndReference ? new float[frameSamples] : null;
    for (int frameIndex = 0; frameIndex < profile.ReadinessProbeFrameCount; frameIndex++)
    {
        for (int index = 0; index < frame.Length; index++)
        {
            int sample = (frameIndex * frameSamples) + index;
            frame[index] = 0.1f * MathF.Sin(2f * MathF.PI * 220f * sample / request.SampleRate);
        }

        session.Process(frame, farEnd);
    }

    return new NvidiaAfxWorkerResponse(
        Succeeded: true,
        OutputSampleRate: session.OutputSampleRate,
        BackendProfile: profile.Selector);
}

static async Task<NvidiaAfxWorkerResponse> RunEnhanceAsync(NvidiaAfxWorkerRequest request)
{
    if (string.IsNullOrWhiteSpace(request.SourceAudioPath) || string.IsNullOrWhiteSpace(request.DestinationPath))
    {
        return new NvidiaAfxWorkerResponse(false, "SourceAudioPath and DestinationPath are required.");
    }

    NvidiaAfxProfileDefinition definition = NvidiaAfxProfileCatalog.GetDefinition(request.Profile);
    string fullDestinationPath = Path.GetFullPath(request.DestinationPath);
    string partialPath = $"{fullDestinationPath}.{Guid.NewGuid():N}.partial";

    try
    {
        using IAudioSamples source = await WaveAudioReader
            .ReadMonoPcm16Async(request.SourceAudioPath, CancellationToken.None)
            .ConfigureAwait(false);

        int targetSampleRate = NvidiaAfxWorkerProtocol.SelectTargetSampleRate(
            source.SampleRate,
            definition.SupportedSampleRates);

        using IAudioSamples? nearResampled = source.SampleRate == targetSampleRate
            ? null
            : AudioResampler.CreateResampledStream(source, targetSampleRate);
        IAudioSamples nearEnd = nearResampled ?? source;

        using IAudioSamples? farEndSource = definition.RequiresFarEndReference
            ? await WaveAudioReader
                .ReadMonoPcm16Async(request.FarEndReferenceAudioPath!, CancellationToken.None)
                .ConfigureAwait(false)
            : null;
        using IAudioSamples? farResampled = farEndSource is null || farEndSource.SampleRate == targetSampleRate
            ? null
            : AudioResampler.CreateResampledStream(farEndSource, targetSampleRate);
        IAudioSamples? farEnd = farResampled ?? farEndSource;

        using NvidiaAfxSession session = NvidiaAfxSession.Create(
            definition,
            request.RuntimeRoot,
            targetSampleRate,
            request.IntensityRatio,
            request.ArchitectureBucket);

        int outputSampleRate = session.OutputSampleRate > 0
            ? session.OutputSampleRate
            : definition.ResolveOutputSampleRate(targetSampleRate);

        Directory.CreateDirectory(Path.GetDirectoryName(fullDestinationPath)!);
        long sampleFrames;
        await using (var destination = new FileStream(
            partialPath, FileMode.Create, FileAccess.Write, FileShare.None,
            bufferSize: 8192, FileOptions.Asynchronous | FileOptions.SequentialScan))
        {
            var writer = await StreamingMonoPcm16WaveWriter.CreateAsync(
                destination,
                session.GetOutputSampleCount(nearEnd.SampleFrameCount),
                outputSampleRate,
                CancellationToken.None).ConfigureAwait(false);
            sampleFrames = await session
                .ProcessStreamAsync(nearEnd, farEnd, writer.WriteAsync, CancellationToken.None)
                .ConfigureAwait(false);
            await writer.CompleteAsync(CancellationToken.None).ConfigureAwait(false);
        }

        File.Move(partialPath, fullDestinationPath, overwrite: true);

        return new NvidiaAfxWorkerResponse(
            Succeeded: true,
            OutputSampleRate: outputSampleRate,
            DurationSeconds: (double)sampleFrames / outputSampleRate,
            ChannelCount: 1,
            SampleFrames: sampleFrames,
            BackendProfile: definition.Selector);
    }
    finally
    {
        if (File.Exists(partialPath))
        {
            File.Delete(partialPath);
        }
    }
}
