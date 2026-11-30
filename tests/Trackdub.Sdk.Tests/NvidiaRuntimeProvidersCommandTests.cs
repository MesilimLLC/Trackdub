using System.CommandLine;
using System.CommandLine.Parsing;
using System.Text.Json;

using Trackdub.Cli;
using Trackdub.Composition.Headless;
using Trackdub.Contracts;
using Trackdub.Infrastructure.Settings;

namespace Trackdub.Sdk.Tests;

[Collection(nameof(CliStdoutCaptureCollection))]
public sealed class NvidiaRuntimeProvidersCommandTests : IDisposable
{
    private const string ExpectedLicenseReference = "https://docs.nvidia.com/cuda/eula/index.html";

    private static readonly string[] IsolatedEnvironmentVariables =
    [
        TrackdubStoragePathResolver.DataRootEnvironmentVariable,
        TrackdubStoragePathResolver.CacheRootEnvironmentVariable,
        TrackdubStoragePathResolver.ToolCacheRootEnvironmentVariable,
        TrackdubStoragePathResolver.EngineCacheRootEnvironmentVariable,
        TrackdubStoragePathResolver.SharedAssetRootEnvironmentVariable,
        TrackdubStoragePathResolver.PortableEnvironmentVariable,
    ];

    private readonly string _emptyModelDirectory = Path.Join(
        Path.GetTempPath(),
        "TrackdubTests",
        Guid.NewGuid().ToString("N"),
        "models");

    private readonly Dictionary<string, string?> _savedEnvironment = [];

    public NvidiaRuntimeProvidersCommandTests()
    {
        Directory.CreateDirectory(_emptyModelDirectory);

        // An explicit model directory resolves settings without the data-root variables, so this
        // check runs before they are touched and a failure leaves the environment intact.
        StudioSettings isolated = HeadlessPersistedEpLicenses.Load(
            new HeadlessTrackdubOptions { ModelDirectory = _emptyModelDirectory });
        Assert.False(
            isolated.NvidiaRuntimeLicenseAccepted,
            "The isolated settings must start without NVIDIA runtime license acceptance.");

        // Point every storage root at the empty temp folder so the developer's real studio
        // settings are never read: a saved license acceptance would otherwise make
        // `install` skip the refusal and start a multi-GB NVIDIA download.
        foreach (string variable in IsolatedEnvironmentVariables)
        {
            _savedEnvironment[variable] = Environment.GetEnvironmentVariable(variable);
            Environment.SetEnvironmentVariable(variable, null);
        }

        Environment.SetEnvironmentVariable(
            TrackdubStoragePathResolver.DataRootEnvironmentVariable,
            _emptyModelDirectory);
        Environment.SetEnvironmentVariable(
            TrackdubStoragePathResolver.CacheRootEnvironmentVariable,
            _emptyModelDirectory);
    }

    public void Dispose()
    {
        foreach ((string variable, string? value) in _savedEnvironment)
        {
            Environment.SetEnvironmentVariable(variable, value);
        }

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
                     "tensorRtInstalled", "detail",
                 })
        {
            Assert.True(root.TryGetProperty(field, out _), $"missing field {field}");
        }

        if (root.GetProperty("isSupported").GetBoolean())
        {
            Assert.True(root.TryGetProperty("installRoot", out _), "missing field installRoot");
        }

        Assert.Equal(JsonValueKind.False, root.GetProperty("licenseAccepted").ValueKind);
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
        Assert.False(root.TryGetProperty("installRoot", out JsonElement installRoot) && installRoot.ValueKind == JsonValueKind.String);

        // The acquisition writes under LOCALAPPDATA (not the data root), so the refusal is proven
        // by the blocked JSON above plus the isolated, unaccepted settings; nothing was persisted.
        Assert.False(File.Exists(Path.Join(_emptyModelDirectory, "settings.json")));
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
