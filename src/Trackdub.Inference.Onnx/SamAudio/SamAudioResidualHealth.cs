using Trackdub.Inference.SamAudio;

namespace Trackdub.Inference.Onnx.SamAudio;

/// <summary>Detects the SAM-Audio failure mode where the native residual collapses to the codec noise floor.
/// The target can remain healthy while the bed is effectively silent; retrying the flow with a different seed or
/// falling back to text-only conditioning is only considered for that specific anomaly.</summary>
internal static class SamAudioResidualHealth
{
    /// <summary>A residual more than 45 dB below a non-silent target is the measured collapse region.</summary>
    public const double CollapseRatio = 0.005623413251903491d; // 10^(-45/20)

    /// <summary>RMS of a finite sample buffer; silence returns zero.</summary>
    public static double Rms(float[] samples)
    {
        ArgumentNullException.ThrowIfNull(samples);
        if (samples.Length == 0)
        {
            return 0d;
        }

        double sum = 0d;
        foreach (float sample in samples)
        {
            sum += (double)sample * sample;
        }
        return Math.Sqrt(sum / samples.Length);
    }

    /// <summary>Whether a non-silent target has an anomalously silent native residual.</summary>
    public static bool IsAnomalouslySilent(float[] target, float[] residual)
    {
        ArgumentNullException.ThrowIfNull(target);
        ArgumentNullException.ThrowIfNull(residual);
        double targetRms = Rms(target);
        return targetRms >= 1e-4d && Rms(residual) < targetRms * CollapseRatio;
    }

    public static bool IsAnomalouslySilent(SamAudioSeparation separation)
    {
        ArgumentNullException.ThrowIfNull(separation);
        return separation.Speech.Length == 1 && separation.Bed.Length == 1 &&
            IsAnomalouslySilent(separation.Speech[0], separation.Bed[0]);
    }
}
