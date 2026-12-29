using System.Diagnostics;
using System.Numerics;
using Microsoft.ML.OnnxRuntime;
using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.FaceAnalysis;

namespace Trackdub.Inference.Onnx.LipSynthesis;

/// <summary>Conservative tracked, fixed-rate video repair. All face checks run before any
/// diffusion session opens. Output files belong to caller-owned private staging; only a
/// complete successful result authorizes assembly. This class is not a release gate.</summary>
internal static class LatentSyncVideoTurnPipeline
{
    internal sealed record Result(string? SkipReason, int Frames, double TrackingSeconds,
        double WhisperSeconds, LatentSyncTemporalTurnRunner.Result? Synthesis,
        IReadOnlyList<LatentSyncTemporalFaceTrack.Observation> Observations)
    {
        internal bool Completed => SkipReason is null && Synthesis?.Frames == Frames;
    }

    internal static async Task<Result> RunAsync(
        FrameExtractionResult frames, float[] audio, float[] keepMask, int resolution, int fixedFrames,
        BlazeFaceOnnxFaceDetector detector, MediaPipeFaceLandmarkProvider landmarker,
        Func<InferenceSession> openWhisper, Func<LatentSyncTemporalTurnRunner.Phase, InferenceSession> openPhase,
        string stagedFramesDirectory, int audioStartFrame, int seed, CancellationToken cancellationToken,
        LipSynthesisFaceAnchor? approvedFaceAnchor = null, LipSynthesisOptions? options = null)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (frames.FrameCount is < 1 or > LatentSyncTemporalTurnRunner.MaxFrames ||
            frames.FrameWidth <= 0 || frames.FrameHeight <= 0 ||
            (long)frames.FrameWidth * frames.FrameHeight > int.MaxValue / 4 ||
            !LatentSyncTemporalTurnRunner.IsFixedFrameRate(frames.FrameRate) || audioStartFrame < 0)
            throw new InvalidDataException("LatentSync requires a bounded, fixed 25 fps input.");
        if (resolution is not (256 or 512) || fixedFrames is < 1 or > 16 ||
            keepMask.Length != resolution * resolution ||
            keepMask.Any(x => !float.IsFinite(x) || x is < 0 or > 1))
            throw new InvalidDataException("LatentSync requires a versioned face resolution, group and mask.");
        // Permit only a one-frame end rounding difference; avoid generating a long
        // mouth sequence from an accidentally truncated dubbed audio take.
        long minimumSamples = ((long)audioStartFrame + frames.FrameCount - 1) * 640;
        if (audio.Length < minimumSamples || audio.Length == 0 || audio.Length > (LatentSyncTemporalTurnRunner.MaxFrames + 25) * 640 || audio.Any(x => !float.IsFinite(x)))
            return new Result("Dubbed audio does not cover the repair window.", frames.FrameCount, 0, 0, null, []);
        if (Directory.Exists(stagedFramesDirectory) || File.Exists(stagedFramesDirectory))
            throw new IOException("LatentSync requires new private output staging.");

        string[] source = Enumerable.Range(1, frames.FrameCount)
            .Select(i => Path.Join(frames.FramesDirectory, $"frame_{i:D6}.rgba"))
            .ToArray();
        int frameBytes = checked(frames.FrameWidth * frames.FrameHeight * 4);
        if (source.Any(path => !File.Exists(path) || new FileInfo(path).Length != frameBytes) ||
            Directory.EnumerateFiles(frames.FramesDirectory, "frame_*.rgba").Count() != frames.FrameCount)
            throw new InvalidDataException("LatentSync input frames are missing, oversized or noncontiguous.");

        var tracker = new LatentSyncTemporalFaceTrack();
        var approvedTrack = new LatentSyncApprovedFaceTrack();
        var observations = new List<LatentSyncTemporalFaceTrack.Observation>(frames.FrameCount);
        var sw = Stopwatch.StartNew();
        foreach (string path in source)
        {
            cancellationToken.ThrowIfCancellationRequested();
            byte[] rgba = await File.ReadAllBytesAsync(path, cancellationToken).ConfigureAwait(false);
            var frame = new TurnFrame(rgba, frames.FrameWidth, frames.FrameHeight);
            IReadOnlyList<FaceDetectionResult> candidates = [];
            FaceDetectionResult face;
            if (approvedFaceAnchor is null)
            {
                face = await detector.DetectFrameAsync(frame, cancellationToken, requireSingleFace: true)
                    .ConfigureAwait(false);
            }
            else
            {
                candidates = await detector.DetectCandidatesAsync(frame, cancellationToken).ConfigureAwait(false);
                if (!approvedTrack.TrySelect(frame, candidates, approvedFaceAnchor, out face, out string selectionReason))
                    return new Result($"Frame {observations.Count + 1}: {selectionReason}", frames.FrameCount,
                        sw.Elapsed.TotalSeconds, 0, null, observations);
            }
            var mesh = await landmarker.DetectFrameAsync(frame, face, cancellationToken).ConfigureAwait(false);
            if (!tracker.TryAccept(face, mesh, resolution, keepMask, out var observation, out string reason, options))
                return new Result($"Frame {observations.Count + 1}: {reason}", frames.FrameCount,
                    sw.Elapsed.TotalSeconds, 0, null, observations);
            if (approvedFaceAnchor is not null &&
                !LatentSyncApprovedFaceTrack.OtherFacesProtected(candidates, face, observation.Transform, resolution, keepMask))
                return new Result($"Frame {observations.Count + 1}: Another face intersects the repair mask.", frames.FrameCount,
                    sw.Elapsed.TotalSeconds, 0, null, observations);
            observations.Add(observation);
        }
        double trackingSeconds = sw.Elapsed.TotalSeconds;
        sw.Restart();
        int audioValues = LatentSyncWhisperConditioning.ContextTokens * LatentSyncWhisperConditioning.HiddenSize;
        int stride = LatentSyncWhisperConditioning.EncoderStates * LatentSyncWhisperConditioning.HiddenSize;
        var contexts = new float[checked(frames.FrameCount * audioValues)];
        cancellationToken.ThrowIfCancellationRequested();
        using (InferenceSession whisper = openWhisper())
        {
            float[] timeline = LatentSyncTemporalGraphRunner.EncodeWhisperTimeline(whisper, audio, cancellationToken);
            for (int frame = 0; frame < frames.FrameCount; frame++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                LatentSyncWhisperConditioning.SliceFrame(timeline, timeline.Length / stride,
                    checked(audioStartFrame + frame), LatentSyncTemporalTurnRunner.FrameRate)
                    .CopyTo(contexts, frame * audioValues);
            }
        }
        double whisperSeconds = sw.Elapsed.TotalSeconds;

        // The only writer is this turn. A crash/cancellation may leave staging files,
        // never a final patched video. The application must clean its private directory.
        Directory.CreateDirectory(stagedFramesDirectory);
        var synthesis = LatentSyncTemporalTurnRunner.Run(frames.FrameCount, fixedFrames, resolution, contexts,
            frame =>
            {
                var p = LatentSyncFaceAlignment.Prepare(File.ReadAllBytes(source[frame]), frames.FrameWidth,
                    frames.FrameHeight, resolution, resolution / 8, observations[frame].Transform, keepMask);
                return new LatentSyncTemporalTurnRunner.PreparedFace(p.Reference, p.Masked, p.LatentKeepMask);
            },
            (frame, rgb) =>
            {
                byte[] rgba = File.ReadAllBytes(source[frame]);
                LatentSyncFaceComposite.Paste(rgba, frames.FrameWidth, frames.FrameHeight, rgb, keepMask,
                    resolution, observations[frame].Transform);
                cancellationToken.ThrowIfCancellationRequested();
                using var stream = new FileStream(Path.Join(stagedFramesDirectory, $"frame_{frame + 1:D6}.rgba"),
                    FileMode.CreateNew);
                stream.Write(rgba);
            }, openPhase, seed, cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        return new Result(null, frames.FrameCount, trackingSeconds, whisperSeconds, synthesis, observations);
    }
}
