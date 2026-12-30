using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Onnx.SamAudio;

/// <summary>
/// Maps every separation attempt into a fixed slice of one overall progress range so retries and
/// conditioning fallbacks never move the reported progress backwards.
/// </summary>
internal sealed class SamAudioProgressTracker
{
    private readonly IProgress<StemSeparationProgress>? progress;
    private readonly int stepsPerAttempt;
    private readonly int totalAttempts;
    private readonly int totalSteps;
    private int attempt = -1;
    private int doneInAttempt;
    private int lastReportedDone = -1;

    public SamAudioProgressTracker(
        IProgress<StemSeparationProgress>? progress,
        int stepsPerAttempt,
        int totalAttempts)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(stepsPerAttempt);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(totalAttempts);
        this.progress = progress;
        this.stepsPerAttempt = stepsPerAttempt;
        this.totalAttempts = totalAttempts;
        totalSteps = checked(stepsPerAttempt * totalAttempts);
    }

    public void BeginAttempt()
    {
        if (attempt + 1 >= totalAttempts)
        {
            throw new InvalidOperationException(
                $"SAM-Audio progress was allocated for {totalAttempts} attempts.");
        }

        attempt++;
        doneInAttempt = 0;
        if (attempt == 0)
        {
            Report();
        }
    }

    public void ReportStep()
    {
        doneInAttempt++;
        Report();
    }

    public void Complete()
    {
        if (progress is null || lastReportedDone == totalSteps)
        {
            return;
        }

        progress.Report(new StemSeparationProgress(totalSteps, totalSteps, 1d, 1d));
    }

    private void Report()
    {
        if (progress is null)
        {
            return;
        }

        int done = (attempt * stepsPerAttempt) + doneInAttempt;
        lastReportedDone = done;
        progress.Report(new StemSeparationProgress(done, totalSteps, (double)done / totalSteps, 1d));
    }
}
