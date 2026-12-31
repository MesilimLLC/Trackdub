namespace Trackdub.Inference.SamAudio;

/// <summary>Properties of SAM-Audio that every runtime of the model shares.</summary>
internal static class SamAudioConstants
{
    public const int SampleRate = 48000;

    /// <summary>Explicit midpoint steps over t in [0, 1]; the model's default of 2/32 step size.</summary>
    public const int OdeSteps = 16;

    public const int Seed = 1234;
}
