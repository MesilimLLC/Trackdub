using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Tests.PlanningGolden;

namespace Trackdub.PlanningGolden;

internal static class Program
{
    private const string Pr887HeadSha = "9af9a77fdef58a162378e8009e9b6ccd80cf11dd";
    private const string Pr887MergeSha = "2233e1af3e0aa98f2417d84e5bcc6f063100ca7f";
    private const string Pr887MergedAtUtc = "2026-12-26T06:56:08Z";

    public static async Task<int> Main(string[] args)
    {
        if (args.Any(argument => argument is "--help" or "-h"))
        {
            PrintUsage();
            return 0;
        }

        try
        {
            return await RunAsync(args).ConfigureAwait(false);
        }
        catch (ArgumentException exception)
        {
            Console.Error.WriteLine($"error: {exception.Message}");
            Console.Error.WriteLine("Use --help for usage.");
            return 2;
        }
    }

    private static async Task<int> RunAsync(string[] args)
    {
        string? casesPath = null;
        string? outputPath = null;
        string? repoRoot = null;
        string? testReport = null;
        string? testReportRoot = null;
        bool createCases = false;
        for (int index = 0; index < args.Length; index++)
        {
            switch (args[index])
            {
                case "--cases":
                    casesPath = RequireValue(args, ref index);
                    break;
                case "--create-cases":
                    createCases = true;
                    break;
                case "--output":
                    outputPath = RequireValue(args, ref index);
                    break;
                case "--repo-root":
                    repoRoot = RequireValue(args, ref index);
                    break;
                case "--test-report":
                    testReport = RequireValue(args, ref index);
                    break;
                case "--test-report-root":
                    testReportRoot = RequireValue(args, ref index);
                    break;
                default:
                    throw new ArgumentException($"Unknown argument '{args[index]}'.");
            }
        }

        if (casesPath is null)
        {
            throw new ArgumentException("--cases is required.");
        }

        if (outputPath is null)
        {
            throw new ArgumentException("--output is required.");
        }

        repoRoot ??= FindRepoRoot();
        repoRoot = Path.GetFullPath(repoRoot);
        casesPath = Path.GetFullPath(casesPath);
        outputPath = Path.GetFullPath(outputPath);
        if (testReport is not null)
        {
            testReport = Path.GetFullPath(testReport);
            if (!File.Exists(testReport))
            {
                throw new ArgumentException($"--test-report file '{testReport}' does not exist.");
            }
        }

        if (testReportRoot is not null)
        {
            testReportRoot = Path.GetFullPath(testReportRoot);
        }

        bool casesExist = File.Exists(casesPath);
        if (createCases && casesExist)
        {
            throw new ArgumentException($"--create-cases requires a new --cases path; '{casesPath}' already exists.");
        }

        if (!createCases && !casesExist)
        {
            throw new ArgumentException(
                $"--cases file '{casesPath}' does not exist. Use --create-cases only to intentionally create a new case matrix.");
        }

        string fixtureDirectory = Path.GetDirectoryName(outputPath)
            ?? throw new InvalidOperationException("The output path must have a parent directory.");
        StringComparer pathComparer = OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal;
        var generatedPaths = new HashSet<string>(pathComparer)
        {
            outputPath,
            Path.Join(fixtureDirectory, "translation-routes.json"),
            Path.Join(fixtureDirectory, "text-refinement.json"),
            Path.Join(fixtureDirectory, "smoke-verdict-keys.json"),
            Path.Join(fixtureDirectory, "worker-handshake.json"),
            Path.Join(fixtureDirectory, "public-api.txt"),
            Path.Join(fixtureDirectory, "baseline-metadata.json"),
            Path.Join(fixtureDirectory, "SHA256SUMS.txt"),
        };
        if (testReport is not null)
        {
            generatedPaths.Add(Path.Join(fixtureDirectory, "full-pre-refactor-test-report.txt"));
        }

        if (generatedPaths.Contains(casesPath))
        {
            throw new ArgumentException($"--cases path '{casesPath}' must not alias a generated output path.");
        }

        Directory.CreateDirectory(fixtureDirectory);

        BundledModelManifestRegistry registry = PlanningGoldenHarness.LoadRegistry(repoRoot);
        GoldenCaseSet cases;
        if (createCases)
        {
            cases = PlanningGoldenHarness.CreateCases(registry);
            WriteText(casesPath, PlanningGoldenHarness.CanonicalJson(cases));
        }
        else
        {
            cases = PlanningGoldenHarness.LoadCases(casesPath);
        }

        string plans = await PlanningGoldenHarness.RunRuntimePlansAsync(cases, repoRoot).ConfigureAwait(false);
        WriteText(outputPath, plans);

        if (testReport is not null)
        {
            CopyNormalizedReport(testReport, Path.Join(fixtureDirectory, "full-pre-refactor-test-report.txt"), repoRoot, testReportRoot);
        }

        WriteText(
            Path.Join(fixtureDirectory, "translation-routes.json"),
            await PlanningGoldenHarness.CaptureTranslationRoutesAsync(repoRoot).ConfigureAwait(false));
        WriteText(
            Path.Join(fixtureDirectory, "text-refinement.json"),
            await PlanningGoldenHarness.CaptureTextRefinementAsync().ConfigureAwait(false));
        WriteText(
            Path.Join(fixtureDirectory, "smoke-verdict-keys.json"),
            PlanningGoldenHarness.CaptureSmokeVerdictKeys());
        WriteText(
            Path.Join(fixtureDirectory, "worker-handshake.json"),
            await PlanningGoldenHarness.CaptureWorkerHandshakeAsync().ConfigureAwait(false));
        WriteText(Path.Join(fixtureDirectory, "public-api.txt"), PlanningGoldenHarness.CapturePublicApi());
        WriteText(
            Path.Join(fixtureDirectory, "baseline-metadata.json"),
            await CreateMetadataAsync(repoRoot, testReport is not null).ConfigureAwait(false));
        WriteHashes(fixtureDirectory);

        Console.WriteLine(
            $"Wrote {cases.Cases.Count} planning cases and evidence to '{fixtureDirectory}'. Existing sibling files were overwritten; review before copying into the frozen baseline.");
        return 0;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("""
            Usage:
              dotnet run --project tools/Trackdub.PlanningGolden/Trackdub.PlanningGolden.csproj -- [options]

            Options:
              --repo-root <path>          Repository root (default: locate Trackdub.slnx).
              --cases <path>              Existing case matrix to regenerate from (required).
              --create-cases              Create a new case matrix at --cases; the path must not exist.
              --output <path>             Output runtime-plans.json path (required).
              --test-report <path>        Optional pristine test log to normalize.
              --test-report-root <path>   Checkout that produced --test-report.
              --help, -h                  Show this help.

            The output file's parent is the artifact directory. The generator overwrites
            runtime-plans.json and all sibling evidence files, then rewrites SHA256SUMS.txt.
            Generate into an empty scratch directory and review with git diff before copying
            any intended artifact into the frozen baseline.
            """);
    }

    private static string RequireValue(string[] args, ref int index)
    {
        if (++index >= args.Length)
        {
            throw new ArgumentException($"Missing value for '{args[index - 1]}'.");
        }

        return args[index];
    }

    private static string FindRepoRoot()
    {
        for (var directory = new DirectoryInfo(AppContext.BaseDirectory); directory is not null; directory = directory.Parent)
        {
            if (File.Exists(Path.Join(directory.FullName, "Trackdub.slnx")))
            {
                return directory.FullName;
            }
        }

        throw new InvalidOperationException("Could not locate Trackdub.slnx; pass --repo-root explicitly.");
    }

    private static void WriteText(string path, string contents)
    {
        string? directory = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrWhiteSpace(directory))
        {
            Directory.CreateDirectory(directory);
        }

        File.WriteAllText(path, contents.Replace("\r\n", "\n", StringComparison.Ordinal), new UTF8Encoding(false));
    }

    private static void CopyNormalizedReport(string source, string destination, string repoRoot, string? testReportRoot)
    {
        if (!File.Exists(source))
        {
            throw new FileNotFoundException("The pristine test report was not found.", source);
        }

        string report = PlanningGoldenHarness.NormalizeArtifactPaths(
            File.ReadAllText(source), repoRoot, testReportRoot);
        WriteText(destination, report);
    }

    private static async Task<string> CreateMetadataAsync(string repoRoot, bool hasTestReport)
    {
        string baseSha = await RunProcessAsync("git", repoRoot, "rev-parse", "HEAD").ConfigureAwait(false);
        string branch = await RunProcessAsync("git", repoRoot, "branch", "--show-current").ConfigureAwait(false);
        string dotnetSdk = await RunProcessAsync("dotnet", repoRoot, "--version").ConfigureAwait(false);
        string lockFiles = await RunProcessAsync("git", repoRoot, "ls-files", "**/packages.lock.json").ConfigureAwait(false);
        var locks = new List<object>();
        foreach (string relativePath in lockFiles.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            string path = Path.Join(repoRoot, relativePath.Replace('/', Path.DirectorySeparatorChar));
            locks.Add(new
            {
                Path = relativePath.Replace('\\', '/'),
                Sha256 = ComputeLockSha256(path),
            });
        }

        return PlanningGoldenHarness.CanonicalJson(new
        {
            SchemaVersion = 1,
            GeneratorVersion = "1",
            GeneratedAtUtc = DateTimeOffset.UtcNow,
            BaseCommitSha = baseSha,
            Branch = branch,
            DotnetSdkVersion = dotnetSdk,
            OperatingSystem = RuntimeInformation.OSDescription,
            Architecture = RuntimeInformation.OSArchitecture.ToString(),
            Pr887 = new
            {
                HeadSha = Pr887HeadSha,
                MergeCommitSha = Pr887MergeSha,
                MergedAtUtc = Pr887MergedAtUtc,
            },
            PackageLocks = locks,
            TestReport = hasTestReport ? "full-pre-refactor-test-report.txt" : null,
        });
    }

    private static string ComputeLockSha256(string path)
    {
        // Restore can write CRLF on Windows; the repository stores lock files with LF.
        string contents = File.ReadAllText(path).Replace("\r\n", "\n", StringComparison.Ordinal);
        return Convert.ToHexString(
            System.Security.Cryptography.SHA256.HashData(Encoding.UTF8.GetBytes(contents))).ToLowerInvariant();
    }

    private static async Task<string> RunProcessAsync(string fileName, string workingDirectory, params string[] arguments)
    {
        var startInfo = new ProcessStartInfo
        {
            FileName = fileName,
            WorkingDirectory = workingDirectory,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        foreach (string argument in arguments)
        {
            startInfo.ArgumentList.Add(argument);
        }

        using Process process = Process.Start(startInfo)
            ?? throw new InvalidOperationException($"Could not start '{fileName}'.");
        Task<string> standardOutput = process.StandardOutput.ReadToEndAsync();
        Task<string> standardError = process.StandardError.ReadToEndAsync();
        await process.WaitForExitAsync().ConfigureAwait(false);
        await Task.WhenAll(standardOutput, standardError).ConfigureAwait(false);
        if (process.ExitCode != 0)
        {
            throw new InvalidOperationException($"'{fileName} {string.Join(" ", arguments)}' failed: {standardError.Result}");
        }

        return standardOutput.Result.Trim();
    }

    private static void WriteHashes(string fixtureDirectory)
    {
        string[] files = Directory.EnumerateFiles(fixtureDirectory, "*", SearchOption.AllDirectories)
            .Where(path => !PlanningGoldenHarness.IsIgnoredFixtureFile(path))
            .Where(path => !string.Equals(Path.GetFileName(path), "SHA256SUMS.txt", StringComparison.Ordinal))
            .OrderBy(path => Path.GetRelativePath(fixtureDirectory, path).Replace('\\', '/'), StringComparer.Ordinal)
            .ToArray();
        var lines = new List<string>();
        foreach (string path in files)
        {
            string relativePath = Path.GetRelativePath(fixtureDirectory, path).Replace('\\', '/');
            lines.Add($"{PlanningGoldenHarness.ComputeSha256(path)}  {relativePath}");
        }

        WriteText(Path.Join(fixtureDirectory, "SHA256SUMS.txt"), string.Join("\n", lines) + "\n");
    }
}
