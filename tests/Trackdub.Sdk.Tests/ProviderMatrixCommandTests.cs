using System.CommandLine;
using System.CommandLine.Parsing;
using System.Text.Json;

using Trackdub.Cli;

namespace Trackdub.Sdk.Tests;

[Collection(nameof(CliStdoutCaptureCollection))]
public sealed class ProviderMatrixCommandTests : IDisposable
{
    private readonly string _emptyModelDirectory = Path.Join(
        Path.GetTempPath(),
        "TrackdubTests",
        Guid.NewGuid().ToString("N"),
        "models");

    public ProviderMatrixCommandTests()
    {
        Directory.CreateDirectory(_emptyModelDirectory);
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_emptyModelDirectory))
            {
                string? parent = Path.GetDirectoryName(_emptyModelDirectory);
                if (!string.IsNullOrEmpty(parent) && Directory.Exists(parent))
                {
                    Directory.Delete(parent, recursive: true);
                }
            }
        }
        catch
        {
            // Best-effort temp cleanup.
        }
    }

    [Fact]
    public async Task MatrixListTargets_WithEmptyCache_EmitsTargetArray()
    {
        using var stdout = new StringWriter();
        int exitCode = await InvokeCliAsync(
            _emptyModelDirectory,
            ["providers", "matrix", "--list-targets"],
            stdout);

        Assert.Equal(Program.ExitSuccess, exitCode);

        using JsonDocument document = JsonDocument.Parse(stdout.ToString());
        JsonElement root = document.RootElement;
        Assert.Equal(JsonValueKind.Array, root.GetProperty("targets").ValueKind);
    }

    [Fact]
    public async Task MatrixCommand_WithoutProvider_ReturnsArgumentError()
    {
        using var stdout = new StringWriter();
        int exitCode = await InvokeCliAsync(
            _emptyModelDirectory,
            ["providers", "matrix"],
            stdout);

        Assert.Equal(Program.ExitArgumentError, exitCode);
    }

    [Fact]
    public async Task MatrixCommand_WithUnknownProvider_ReturnsArgumentError()
    {
        using var stdout = new StringWriter();
        int exitCode = await InvokeCliAsync(
            _emptyModelDirectory,
            ["providers", "matrix", "--provider", "not-a-real-provider"],
            stdout);

        Assert.Equal(Program.ExitArgumentError, exitCode);
    }

    [Fact]
    public async Task PrepareCommand_WithoutLicenseAcceptance_DoesNotInstall()
    {
        using var stdout = new StringWriter();
        int exitCode = await InvokeCliAsync(
            _emptyModelDirectory,
            ["providers", "prepare", "--provider", "qnn"],
            stdout);

        Assert.Equal(Program.ExitPipelineFailure, exitCode);

        using JsonDocument document = JsonDocument.Parse(stdout.ToString());
        JsonElement root = document.RootElement;
        Assert.False(root.GetProperty("succeeded").GetBoolean());
        Assert.False(root.GetProperty("licenseAccepted").GetBoolean());
        Assert.Contains("license", root.GetProperty("failureDetail").GetString(), StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task PrepareCommand_WithUnknownProvider_ReturnsArgumentError()
    {
        using var stdout = new StringWriter();
        int exitCode = await InvokeCliAsync(
            _emptyModelDirectory,
            ["providers", "prepare", "--provider", "not-a-real-provider", "--accept-license"],
            stdout);

        Assert.Equal(Program.ExitArgumentError, exitCode);
    }

    private static async Task<int> InvokeCliAsync(string modelDirectory, string[] args, TextWriter stdout)
    {
        TextWriter originalOut = Console.Out;
        Console.SetOut(stdout);
        try
        {
            RootCommand rootCommand = Program.BuildRootCommand(isSetupInteractive: () => false);
            string[] effectiveArgs = ["--model-directory", modelDirectory, .. args];
            ParseResult parseResult = rootCommand.Parse(effectiveArgs);
            return await parseResult.InvokeAsync();
        }
        finally
        {
            Console.SetOut(originalOut);
        }
    }
}
