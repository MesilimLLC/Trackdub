using Trackdub.Domain;

namespace Trackdub.Contracts.Pipeline;

public sealed record StageRuntimeExecutionSummary(
    string RequestedProvider,
    string SelectedProvider,
    string? ModelId = null,
    string? ModelAlias = null,
    string? ModelVariant = null,
    string? BootstrapDetail = null,
    string? BackendId = null,
    string? BackendVersion = null,
    RuntimeAccelerationKind? RequestedAcceleration = null,
    RuntimeAccelerationKind? PlannedAcceleration = null,
    RuntimeAccelerationKind? VerifiedAcceleration = null,
    string? ExecutionVerificationLevel = null);

public interface IStageRuntimeExecutionReporter
{
    StageRuntimeExecutionSummary? LastExecutionSummary { get; }
}
