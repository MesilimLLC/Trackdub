using Microsoft.Extensions.DependencyInjection;
using Trackdub.Application.Transcripts;
using Trackdub.Contracts;
using Trackdub.Contracts.Dubbing;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.StageRuns;

namespace Trackdub.Application.Dubbing;

public sealed partial class DubbingPipelineEngine
{
    /// <summary>
    /// Per-run artifact-resume assessment. Verdicts are memoized per stage and share one lean
    /// project state plus one evaluator index cache until the project state or the execution
    /// snapshot changes, so pre-flight and stage gates evaluate every stage once.
    /// </summary>
    internal sealed class ResumeAssessment
    {
        private readonly IDubbingSession _session;
        private readonly DubbingSessionOptions _options;
        private readonly Dictionary<string, string> _executionSnapshot;
        private readonly IArtifactStore? _artifactStore;
        private readonly Dictionary<string, bool> _verdicts = new(StringComparer.OrdinalIgnoreCase);
        private Dictionary<string, string> _snapshotAtEvaluation;
        private TranscriptProjectState? _state;
        private StageResumeEvaluationContext? _evaluationContext;

        public ResumeAssessment(
            IDubbingSession session,
            DubbingSessionOptions options,
            Dictionary<string, string> executionSnapshot,
            TranscriptProjectState? initialState)
        {
            ArgumentNullException.ThrowIfNull(session);
            ArgumentNullException.ThrowIfNull(options);
            ArgumentNullException.ThrowIfNull(executionSnapshot);

            _session = session;
            _options = options;
            _executionSnapshot = executionSnapshot;
            _artifactStore = session.Services?.GetService<IArtifactStore>();
            _state = initialState;
            _snapshotAtEvaluation = CopySnapshot(executionSnapshot);
        }

        public async Task<bool> IsResumableAsync(string stageName, CancellationToken cancellationToken)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(stageName);

            if (_options.ForceRerun || _artifactStore is null)
            {
                return false;
            }

            if (!SnapshotMatches(_snapshotAtEvaluation))
            {
                _verdicts.Clear();
                _evaluationContext = null;
                _snapshotAtEvaluation = CopySnapshot(_executionSnapshot);
            }

            if (_verdicts.TryGetValue(stageName, out bool cached))
            {
                return cached;
            }

            TranscriptProjectState? state = _state;
            if (state is null)
            {
                state = await TryOpenProjectStateAsync(_session, cancellationToken).ConfigureAwait(false);
                _state = state;
            }

            if (state is null)
            {
                _verdicts[stageName] = false;
                return false;
            }

            if (_evaluationContext is null)
            {
                var resumeContext = new ArtifactResumeContext(_session, _options, _executionSnapshot);
                _evaluationContext = new StageResumeEvaluationContext(
                    state,
                    _artifactStore,
                    _executionSnapshot,
                    _session.ProjectRootPath,
                    _options.TargetLanguageCode,
                    ResolveExportResumePath(resumeContext, StageNames.Export));
            }

            bool resumable = await StageArtifactResumeEvaluator
                .CanResumeStageAsync(_evaluationContext, stageName, cancellationToken)
                .ConfigureAwait(false);
            _verdicts[stageName] = resumable;
            return resumable;
        }

        public void InvalidateAfterStateChange()
        {
            _verdicts.Clear();
            _evaluationContext = null;
            _state = null;
            _snapshotAtEvaluation = CopySnapshot(_executionSnapshot);
        }

        private static Dictionary<string, string> CopySnapshot(Dictionary<string, string> snapshot) =>
            new(snapshot, StringComparer.OrdinalIgnoreCase);

        private bool SnapshotMatches(Dictionary<string, string> snapshot)
        {
            if (snapshot.Count != _executionSnapshot.Count)
            {
                return false;
            }

            foreach ((string key, string value) in _executionSnapshot)
            {
                if (!snapshot.TryGetValue(key, out string? expected) ||
                    !string.Equals(expected, value, StringComparison.Ordinal))
                {
                    return false;
                }
            }

            return true;
        }
    }
}
