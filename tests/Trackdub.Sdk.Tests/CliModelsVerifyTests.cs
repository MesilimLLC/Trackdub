using System.Text.Json;

using Trackdub.Cli;
using Trackdub.Cli.Handlers;
using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Sdk;
using Trackdub.Sdk.Composition;

namespace Trackdub.Sdk.Tests;

/// <summary>
/// End-to-end checks for `trackdub models verify`: a worker-managed (Apple) model must be
/// reported as skipped (never as a passing checksum), and the bulk path must ignore skipped
/// entries when computing its exit status.
/// </summary>
public sealed class CliModelsVerifyTests : IDisposable
{
    private readonly string _emptyModelDirectory = Path.Join(
        Path.GetTempPath(),
        "TrackdubTests",
        Guid.NewGuid().ToString("N"),
        "models");

    public CliModelsVerifyTests()
    {
        Directory.CreateDirectory(_emptyModelDirectory);
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_emptyModelDirectory))
            {
                Directory.Delete(_emptyModelDirectory, recursive: true);
            }
        }
        catch (IOException exception)
        {
            Console.Error.WriteLine(
                $"Could not delete test model directory '{_emptyModelDirectory}': {exception.Message}");
        }
        catch (UnauthorizedAccessException exception)
        {
            Console.Error.WriteLine(
                $"Could not delete test model directory '{_emptyModelDirectory}': {exception.Message}");
        }
    }

    [Fact]
    public async Task VerifyAsync_WorkerManagedModel_ReportsSkippedAndDoesNotClaimSuccess()
    {
        using TrackdubSessionFactory factory = new TrackdubBuilder()
            .WithModelDirectory(_emptyModelDirectory)
            .WithModelCacheDirectory(_emptyModelDirectory)
            .Build();
        using var output = new StringWriter();

        int exitCode = await ModelsHandler.VerifyAsync(
            factory,
            "fluid-inference/speaker-diarization-coreml",
            output,
            CancellationToken.None);

        // The Apple worker verifies this asset; the generic CLI must not claim a checksum pass.
        Assert.Equal(Program.ExitPipelineFailure, exitCode);

        using JsonDocument document = JsonDocument.Parse(output.ToString());
        JsonElement row = document.RootElement;
        Assert.Equal("fluid-inference/speaker-diarization-coreml", row.GetProperty("modelId").GetString());
        Assert.True(row.GetProperty("skipped").GetBoolean());
        Assert.False(row.GetProperty("hashMatch").GetBoolean());
        Assert.Contains("no checksum", row.GetProperty("failureReason").GetString() ?? string.Empty, StringComparison.OrdinalIgnoreCase);
    }

    [Theory]
    [InlineData(new[] { true, true }, true)]
    [InlineData(new[] { true, false }, false)]
    [InlineData(new[] { false, false }, false)]
    [InlineData(new[] { true, true, false }, false)]
    public void AllVerified_ExcludesSkippedEntriesFromExitStatus(bool[] hashMatches, bool expected)
    {
        List<ModelsHandler.ModelVerifyRow> rows = hashMatches
            .Select(match => new ModelsHandler.ModelVerifyRow
            {
                NewState = ModelCacheState.Missing,
                PreviousState = ModelCacheState.Missing,
                HashMatch = match,
                Skipped = false,
            })
            .ToList();

        Assert.Equal(expected, ModelsHandler.AllVerified(rows));
    }

    [Fact]
    public void AllVerified_AllSkippedEntries_YieldSuccess()
    {
        List<ModelsHandler.ModelVerifyRow> rows = Enumerable.Range(0, 3)
            .Select(_ => new ModelsHandler.ModelVerifyRow
            {
                NewState = ModelCacheState.Missing,
                PreviousState = ModelCacheState.Missing,
                HashMatch = false,
                Skipped = true,
            })
            .ToList();

        Assert.True(ModelsHandler.AllVerified(rows));
    }

    [Fact]
    public void AllVerified_SkippedEntriesDoNotMaskFailures()
    {
        List<ModelsHandler.ModelVerifyRow> rows =
        [
            new() { NewState = ModelCacheState.Missing, PreviousState = ModelCacheState.Missing, HashMatch = false, Skipped = true },
            new() { NewState = ModelCacheState.Corrupt, PreviousState = ModelCacheState.Installed, HashMatch = false, Skipped = false },
        ];

        Assert.False(ModelsHandler.AllVerified(rows));
    }
}
