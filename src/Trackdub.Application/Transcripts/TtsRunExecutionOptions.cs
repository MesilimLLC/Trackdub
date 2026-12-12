using Trackdub.Contracts;

namespace Trackdub.Application.Transcripts;

/// <summary>
/// Rebuilds the TTS execution options for one run from the current workspace settings, so a
/// concurrency change applies to the next run in an open project without reopening it.
/// </summary>
internal static class TtsRunExecutionOptions
{
    public static TtsExecutionOptions Rebuild(
        TtsExecutionOptions baseline,
        ITranscriptWorkspaceContext? workspaceContext)
    {
        if (workspaceContext is null)
        {
            return baseline;
        }

        int? configured = workspaceContext.Settings.TtsMaxConcurrency;
        return baseline with
        {
            ConfiguredMaxConcurrency = configured is int value && value >= TtsExecutionOptions.MinConcurrency
                ? Math.Min(value, TtsExecutionOptions.AbsoluteMaxConcurrency)
                : null
        };
    }
}
