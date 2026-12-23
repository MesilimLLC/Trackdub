using Microsoft.ML.OnnxRuntime;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.EpContext;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.SortFormer;

/// <summary>The CPU pre-encoder and RTX tail for the bundled v2.1 graph.</summary>
internal sealed record SortFormerRtxSplit(string PreEncoderPath, string TailPath)
{
    private const string SourceHash = "82b9c735e1cfc6b36b4ff8a994d9a0573e922d0e80a58a8553b2c58f7aff0c00";
    private const string PreEncoderHash = "3ec27796480ef7526fa1fe81195eeac147abdf21d6ad874f38e3527cb7b4ca7f";
    private const string TailHash = "f988ccfeaf36b1da0b6bb1789e6366cb2ee62a665952528675a119b9076bcaa8";
    internal const string EmbeddingsName = "chunk_pre_encode_embs";
    internal const string LengthsName = "chunk_pre_encode_lengths";

    internal static bool IsTailInputSet(IReadOnlySet<string> inputNames) =>
        inputNames.Contains(EmbeddingsName) && inputNames.Contains("spkcache") && inputNames.Contains("fifo");

    internal static SortFormerRtxSplit? Resolve(string sourcePath, ExecutionProviderKind provider)
    {
        if (!OperatingSystem.IsWindows() || provider != ExecutionProviderKind.TensorRTRtx ||
            EpContextArtifact.ComputeSha256(sourcePath) != SourceHash)
        {
            return null;
        }

        string directory = Path.Join(Path.GetDirectoryName(sourcePath), "sortformer-rtx-split");
        string preEncoder = Path.Join(directory, "pre.onnx");
        string tail = Path.Join(directory, "tail.onnx");
        if (File.Exists(preEncoder) && File.Exists(tail) &&
            EpContextArtifact.ComputeSha256(preEncoder) == PreEncoderHash &&
            EpContextArtifact.ComputeSha256(tail) == TailHash)
        {
            return new SortFormerRtxSplit(preEncoder, tail);
        }

        throw new InvalidOperationException(
            "TensorRT RTX on Windows requires the qualified SortFormer v2.1 graph split. " +
            "Repair the package with 'trackdub models download sortformer-4spk --variant windows-rtx'.");
    }

    internal static Task<OnnxExecutionSessionFactory.SingleSessionLease> AcquirePreEncoderAsync(
        string path,
        CancellationToken cancellationToken) =>
        OnnxExecutionSessionFactory.CreatePooledSingleAsync(
            new OnnxExecutionSessionFactory.PooledSessionRequest
            {
                EngineFamily = SortFormerDiarizationEngine.EngineFamilyName,
                Provider = ExecutionProviderKind.Cpu,
                CancellationToken = cancellationToken,
            }, path);

    internal static IDisposableReadOnlyCollection<DisposableNamedOnnxValue> RunPreEncoder(
        InferenceSession preEncoder,
        IReadOnlyList<NamedOnnxValue> inputs,
        CancellationToken cancellationToken) =>
        preEncoder.RunWithRetry(inputs.Where(input => input.Name is "chunk" or "chunk_lengths").ToArray(),
            cancellationToken: cancellationToken);

    internal static NamedOnnxValue[] CreateTailInputs(
        IReadOnlyList<NamedOnnxValue> input,
        IDisposableReadOnlyCollection<DisposableNamedOnnxValue> preEncoderOutput) =>
        [
            NamedOnnxValue.CreateFromTensor(EmbeddingsName, preEncoderOutput.First(output => output.Name == EmbeddingsName).AsTensor<float>()),
            NamedOnnxValue.CreateFromTensor(LengthsName, preEncoderOutput.First(output => output.Name == LengthsName).AsTensor<long>()),
            .. input.Where(value => value.Name is not ("chunk" or "chunk_lengths")),
        ];
}
