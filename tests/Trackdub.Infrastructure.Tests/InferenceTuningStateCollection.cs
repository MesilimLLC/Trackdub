namespace Trackdub.Infrastructure.Tests;

/// <summary>
/// Serializes tests that publish or assert the process-wide <c>InferenceTuning.Current</c> snapshot
/// (every test that saves or loads settings through <c>JsonStudioSettingsService</c>).
/// </summary>
[CollectionDefinition(nameof(InferenceTuningStateCollection), DisableParallelization = true)]
public sealed class InferenceTuningStateCollection;
