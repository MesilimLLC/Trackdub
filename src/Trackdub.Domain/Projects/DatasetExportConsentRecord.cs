namespace Trackdub.Domain.Projects;

/// <summary>
/// Project-scoped consent for exporting the project's correction dataset off-machine.
/// Mirrors VoiceCloneConsentRecord; the export policy itself lives in the consuming product.
/// </summary>
public sealed record DatasetExportConsentRecord(
    Guid Id,
    Guid ProjectId,
    DateTimeOffset GrantedAtUtc,
    string ConsentVersion,
    string? Notes,
    DateTimeOffset? ExpiresAtUtc,
    DateTimeOffset? RevokedAtUtc)
{
    public const string CurrentVersion = "v1";

    public bool IsActive =>
        RevokedAtUtc is null &&
        (ExpiresAtUtc is null || ExpiresAtUtc.Value > DateTimeOffset.UtcNow);

    public static DatasetExportConsentRecord Create(
        Guid projectId,
        string? notes) =>
        new(
            Guid.NewGuid(),
            projectId,
            DateTimeOffset.UtcNow,
            CurrentVersion,
            notes,
            ExpiresAtUtc: null,
            RevokedAtUtc: null);
}
