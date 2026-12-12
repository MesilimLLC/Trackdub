using Trackdub.Contracts;

namespace Trackdub.Application.Transcripts;

/// <summary>
/// Returns the TTS execution options captured when the workspace opened.
/// </summary>
/// <remarks>
/// TTS concurrency stays at the captured value for the open project. A settings change applies
/// only after the project is reopened, so live workspace settings do not replace the baseline.
/// </remarks>
internal static class TtsRunExecutionOptions
{
    public static TtsExecutionOptions Rebuild(
        TtsExecutionOptions baseline,
        ITranscriptWorkspaceContext? workspaceContext)
    {
        // Keep the open-workspace snapshot. Do not rebuild from live settings during a run.
        _ = workspaceContext;
        return baseline;
    }
}
