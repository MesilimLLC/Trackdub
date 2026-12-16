namespace Trackdub.Inference.Onnx.Tests;

/// <summary>
/// EP-context tests read and write <see cref="EpContext.EpContextLoadPathResolver"/>'s
/// process-wide hardware identity, so they must not run in parallel with each other or with
/// any other test that observes that identity.
/// </summary>
[CollectionDefinition(nameof(EpContextStateCollection), DisableParallelization = true)]
public sealed class EpContextStateCollection;
