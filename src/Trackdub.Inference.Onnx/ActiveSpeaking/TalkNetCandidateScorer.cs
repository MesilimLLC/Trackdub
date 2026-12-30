using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Trackdub.Inference.Onnx.ActiveSpeaking;

/// <summary>Unqualified developer candidate execution for the TalkNet input/output profile.
/// Callers supply an independently hash-verified, authorized session and contiguous verified
/// 112x112 grayscale full-face frames on the exact source-aligned 25 fps grid.
/// No registration, model acquisition, identity association or edit authorization is performed.</summary>
internal static class TalkNetCandidateScorer
{
    internal const int FaceSize = 112;
    private const int FacePixels = FaceSize * FaceSize;

    internal static TalkNetPreparedInput Prepare(ReadOnlySpan<short> pcm16, ReadOnlySpan<byte> grayscaleFaces,
        int faceFrames, CancellationToken cancellationToken = default)
    {
        if (faceFrames is < 2 or > 2500 || grayscaleFaces.Length != faceFrames * FacePixels)
        {
            throw new ArgumentException("Expected contiguous bounded 112x112 grayscale full-face frames.");
        }

        var mfcc = TalkNetMfccExtractor.Extract(pcm16, faceFrames, cancellationToken);
        float[] video = new float[checked(mfcc.UsableVideoFrames * FacePixels)];
        for (int i = 0; i < video.Length; i++)
        {
            if (i % FacePixels == 0)
            {
                cancellationToken.ThrowIfCancellationRequested();
            }
            video[i] = grayscaleFaces[i];
        }
        return new(mfcc, video);
    }

    internal static TalkNetCandidateScores Score(InferenceSession session, ReadOnlySpan<short> pcm16,
        ReadOnlySpan<byte> grayscaleFaces, int faceFrames, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(session);
        if (session.InputMetadata.Count != 2 || session.OutputMetadata.Count != 1 ||
            !Matches(session.InputMetadata, "inputA", [1, -1, 13]) ||
            !Matches(session.InputMetadata, "inputV", [1, -1, FaceSize, FaceSize]) ||
            !Matches(session.OutputMetadata, "scores", [-1]))
        {
            throw new InvalidDataException("Unexpected TalkNet graph signature.");
        }

        var prepared = Prepare(pcm16, grayscaleFaces, faceFrames, cancellationToken);
        var mfcc = prepared.Mfcc;
        var inputs = new[]
        {
            NamedOnnxValue.CreateFromTensor("inputA",
                new DenseTensor<float>(mfcc.Values, [1, mfcc.AudioFrames, TalkNetMfccExtractor.CoefficientCount])),
            NamedOnnxValue.CreateFromTensor("inputV",
                new DenseTensor<float>(prepared.FacePixels, [1, mfcc.UsableVideoFrames, FaceSize, FaceSize]))
        };
        cancellationToken.ThrowIfCancellationRequested();
        using var output = session.Run(inputs);
        cancellationToken.ThrowIfCancellationRequested();
        var rawValue = output.FirstOrDefault(o => o.Name == "scores");
        if (rawValue is null)
        {
            throw new InvalidDataException("TalkNet score output is missing.");
        }
        var raw = rawValue.AsTensor<float>();
        if (raw.Rank != 1 || raw.Length != mfcc.UsableVideoFrames)
        {
            throw new InvalidDataException("TalkNet score count does not match the usable source grid.");
        }
        float[] scores = raw.ToArray();
        if (!scores.All(float.IsFinite))
        {
            throw new InvalidDataException("Non-finite TalkNet candidate scores.");
        }
        return new(scores, mfcc.UnscoredTrailingVideoFrames);
    }

    private static bool Matches(IReadOnlyDictionary<string, NodeMetadata> metadata, string name, int[] shape) =>
        metadata.TryGetValue(name, out var node) && node.IsTensor &&
        node.ElementType == typeof(float) && node.Dimensions.SequenceEqual(shape);
}

internal sealed record TalkNetPreparedInput(TalkNetMfccBatch Mfcc, float[] FacePixels);

/// <summary>Raw model evidence only; unscored frames are unknown, not non-speaking.</summary>
internal sealed record TalkNetCandidateScores(float[] RawScores, int UnscoredTrailingVideoFrames);
