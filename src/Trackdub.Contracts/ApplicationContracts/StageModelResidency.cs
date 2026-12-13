using Trackdub.Domain;

namespace Trackdub.Contracts.ApplicationContracts;

/// <summary>Identity shared by pooled ONNX sessions and external model residents.</summary>
public sealed record StageModelResidency(
    string EngineFamily,
    string ModelId,
    string Variant,
    ExecutionProviderKind ExecutionProvider);
