using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.SamAudio;

/// <summary>SAM-Audio separation on ONNX Runtime (CUDA or CPU).</summary>
public sealed class SamAudioStemSeparationEngine : SamAudioStemSeparationEngineBase
{
    public const string EngineFamilyName = SamAudioModelConstants.EngineFamilyName;

    private static readonly SamAudioLane OnnxLane = new(EngineFamilyName, "onnx", "SAM-Audio ONNX");

    public SamAudioStemSeparationEngine(IRuntimePlanner runtimePlanner, IRuntimePlanningPreferences? runtimePlanningPreferences = null)
        : base(OnnxLane, new SamAudioOnnxSeparator(), runtimePlanner, runtimePlanningPreferences)
    {
    }

    internal SamAudioStemSeparationEngine(ISamAudioSeparator separator)
        : base(OnnxLane, separator, runtimePlanner: null, runtimePlanningPreferences: null)
    {
    }
}
