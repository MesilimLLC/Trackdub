using Trackdub.Domain.Projects;
using Trackdub.Infrastructure.Persistence.Sqlite;

namespace Trackdub.Infrastructure.Tests;

public sealed class SqliteDatasetExportConsentServiceTests
{
    [Fact]
    public async Task RecordConsentAsync_persists_and_round_trips()
    {
        string projectRoot = Path.Join(Path.GetTempPath(), "Trackdub.Infrastructure.Tests", Guid.NewGuid().ToString("N"), "DatasetConsent.trackdub");
        try
        {
            var database = new SqliteProjectDatabase(projectRoot);
            var projectRepository = new SqliteProjectRepository(database);
            var consentService = new SqliteDatasetExportConsentService(database);
            DateTimeOffset now = DateTimeOffset.UtcNow;
            var project = new TrackdubProject(Guid.NewGuid(), "DatasetConsent-RoundTrip", now, now);

            await projectRepository.InitializeAsync(project, TestContext.Current.CancellationToken);
            DatasetExportConsentRecord recorded = await consentService.RecordConsentAsync(
                project.Id, "Export allowed for eval research", TestContext.Current.CancellationToken);

            Assert.NotEqual(Guid.Empty, recorded.Id);
            Assert.Equal(project.Id, recorded.ProjectId);
            Assert.Equal(DatasetExportConsentRecord.CurrentVersion, recorded.ConsentVersion);
            Assert.Equal("Export allowed for eval research", recorded.Notes);
            Assert.True(recorded.IsActive);

            DatasetExportConsentRecord? reloaded = await consentService.GetConsentAsync(project.Id, TestContext.Current.CancellationToken);
            Assert.NotNull(reloaded);
            Assert.Equal(recorded.Id, reloaded.Id);
            Assert.Equal(recorded.GrantedAtUtc, reloaded.GrantedAtUtc);
            Assert.Equal(recorded.Notes, reloaded.Notes);
            Assert.True(reloaded.IsActive);
            Assert.True(await consentService.IsConsentGrantedAsync(project.Id, TestContext.Current.CancellationToken));
        }
        finally
        {
            if (Directory.Exists(projectRoot))
            {
                Directory.Delete(projectRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task RevokeConsentAsync_makes_consent_inactive()
    {
        string projectRoot = Path.Join(Path.GetTempPath(), "Trackdub.Infrastructure.Tests", Guid.NewGuid().ToString("N"), "DatasetConsent-Revoke.trackdub");
        try
        {
            var database = new SqliteProjectDatabase(projectRoot);
            var projectRepository = new SqliteProjectRepository(database);
            var consentService = new SqliteDatasetExportConsentService(database);
            DateTimeOffset now = DateTimeOffset.UtcNow;
            var project = new TrackdubProject(Guid.NewGuid(), "DatasetConsent-Revoke", now, now);

            await projectRepository.InitializeAsync(project, TestContext.Current.CancellationToken);
            await consentService.RecordConsentAsync(project.Id, notes: null, TestContext.Current.CancellationToken);
            Assert.True(await consentService.IsConsentGrantedAsync(project.Id, TestContext.Current.CancellationToken));

            await consentService.RevokeConsentAsync(project.Id, TestContext.Current.CancellationToken);

            Assert.False(await consentService.IsConsentGrantedAsync(project.Id, TestContext.Current.CancellationToken));
            DatasetExportConsentRecord? reloaded = await consentService.GetConsentAsync(project.Id, TestContext.Current.CancellationToken);
            Assert.NotNull(reloaded);
            Assert.NotNull(reloaded.RevokedAtUtc);
            Assert.False(reloaded.IsActive);
        }
        finally
        {
            if (Directory.Exists(projectRoot))
            {
                Directory.Delete(projectRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task RecordConsentAsync_regrant_preserves_record_identity_and_original_grant_time()
    {
        string projectRoot = Path.Join(Path.GetTempPath(), "Trackdub.Infrastructure.Tests", Guid.NewGuid().ToString("N"), "DatasetConsent-Regrant.trackdub");
        try
        {
            var database = new SqliteProjectDatabase(projectRoot);
            var projectRepository = new SqliteProjectRepository(database);
            var consentService = new SqliteDatasetExportConsentService(database);
            DateTimeOffset now = DateTimeOffset.UtcNow;
            var project = new TrackdubProject(Guid.NewGuid(), "DatasetConsent-Regrant", now, now);

            await projectRepository.InitializeAsync(project, TestContext.Current.CancellationToken);
            DatasetExportConsentRecord first = await consentService.RecordConsentAsync(
                project.Id, "Initial consent", TestContext.Current.CancellationToken);
            await consentService.RevokeConsentAsync(project.Id, TestContext.Current.CancellationToken);

            DatasetExportConsentRecord regranted = await consentService.RecordConsentAsync(
                project.Id, "Reaffirmed consent", TestContext.Current.CancellationToken);
            DatasetExportConsentRecord? stored = await consentService.GetConsentAsync(
                project.Id, TestContext.Current.CancellationToken);

            Assert.NotNull(stored);
            Assert.Equal(first.Id, regranted.Id);
            Assert.Equal(first.GrantedAtUtc, regranted.GrantedAtUtc);
            Assert.Equal("Reaffirmed consent", regranted.Notes);
            Assert.Null(regranted.RevokedAtUtc);
            Assert.Equal(regranted, stored);
            Assert.True(regranted.IsActive);
        }
        finally
        {
            if (Directory.Exists(projectRoot))
            {
                Directory.Delete(projectRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task RecordConsentAsync_missing_project_throws()
    {
        string projectRoot = Path.Join(Path.GetTempPath(), "Trackdub.Infrastructure.Tests", Guid.NewGuid().ToString("N"), "DatasetConsent-Missing.trackdub");
        try
        {
            var database = new SqliteProjectDatabase(projectRoot);
            var consentService = new SqliteDatasetExportConsentService(database);

            await Assert.ThrowsAsync<InvalidOperationException>(() =>
                consentService.RecordConsentAsync(Guid.NewGuid(), notes: null, TestContext.Current.CancellationToken));
        }
        finally
        {
            if (Directory.Exists(projectRoot))
            {
                Directory.Delete(projectRoot, recursive: true);
            }
        }
    }
}
