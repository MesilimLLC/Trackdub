using System.CommandLine;
using System.CommandLine.Parsing;
using System.Text.Json;

using Trackdub.Cli;

namespace Trackdub.Sdk.Tests;

[Collection(nameof(CliStdoutCaptureCollection))]
public sealed class NvidiaRuntimeProvidersCommandTests : IDisposable
{
    private const string ExpectedLicenseReference = "https://docs.nvidia.com/cuda/eula/index.html";

    private readonly string _emptyModelDirectory = Path.Join(
        Path.GetTempPath(),
        "TrackdubTests",
        Guid.NewGuid().ToString("N"),
        "models");

    public NvidiaRuntimeProvidersCommandTests()
    {
        Directory.CreateDirectory(_emptyModelDirectory);
    }

    public void Dispose()
    {
        try
        {
            string? parent = Path.GetDirectoryName(_emptyModelDirectory);
            if (!string.IsNullOrEmpty(parent) && Directory.Exists(parent))
            {
                Directory.Delete(parent, recursive: true);
            }
        }
        catch
        {
            // Best-effort temp cleanup.
        }
    }

    [Fact]
    public async Task NvidiaRuntimeStatusCommand_EmitsJson()
    {
        using var stdout = new StringWriter();
        int exitCode = await InvokeCliAsync(_emptyModelDirectory, ["providers", "nvidia-runtime", "status"], stdout);

        Assert.True(exitCode is Program.ExitSuccess or Program.ExitPipelineFailure);

        using JsonDocument document = JsonDocument.Parse(stdout.ToString());
        JsonElement root = document.RootElement;
        foreach (string field in new[]
                 {
                     "isSupported", "licenseAccepted", "cudaRuntimeInstalled", "cuDnnInstalled",
                     "tensorRtInstalled", "installRoot", "detail",
                 })
        {
            Assert.True(root.TryGetProperty(field, out _), $"missing field {field}");
        }

        Assert.True(root.GetProperty("licenseAccepted").ValueKind is JsonValueKind.True or JsonValueKind.False);
    }

    [Fact]
    public async Task NvidiaRuntimeInstallCommand_WithoutLicenseAcceptance_ReturnsPipelineFailure()
    {
        using var stdout = new StringWriter();
        int exitCode = await InvokeCliAsync(_emptyModelDirectory, ["providers", "nvidia-runtime", "install"], stdout);

        Assert.Equal(Program.ExitPipelineFailure, exitCode);

        using JsonDocument document = JsonDocument.Parse(stdout.ToString());
        JsonElement root = document.RootElement;
        Assert.False(root.GetProperty("succeeded").GetBoolean());
        Assert.Contains("license", root.GetProperty("failureDetail").GetString(), StringComparison.OrdinalIgnoreCase);
        Assert.Equal(ExpectedLicenseReference, root.GetProperty("licenseReference").GetString());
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
