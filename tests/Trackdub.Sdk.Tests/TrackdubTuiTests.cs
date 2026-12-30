using System.CommandLine;
using System.CommandLine.Parsing;
using System.Reflection;
using System.Security.Cryptography;
using Trackdub.Contracts.SemanticPrompts;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.SemanticPrompts;
using Trackdub.Domain.VisualTracking;

using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Spectre.Console.Testing;

using Trackdub.Cli;
using Trackdub.Cli.Commands;
using Trackdub.Cli.Handlers;
using Trackdub.Cli.Tui;
using Trackdub.Cli.Tui.Screens;
using Trackdub.Application.Pipeline;
using Trackdub.Application.Transcripts;
using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.StarterPacks;
using Trackdub.Domain;
using Trackdub.Domain.StageRuns;
using Trackdub.Sdk;
using Trackdub.Sdk.Composition;
using Trackdub.TestDoubles;

namespace Trackdub.Sdk.Tests;

public sealed class TrackdubTuiTests : IDisposable
{
    private readonly string _emptyModelDirectory = Path.Join(
        Path.GetTempPath(),
        "TrackdubTests",
        Guid.NewGuid().ToString("N"),
        "models");

    private readonly List<string> _tempDirs = [];

    public TrackdubTuiTests()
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
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }

        foreach (string dir in _tempDirs)
        {
            try
            {
                Directory.Delete(dir, recursive: true);
            }
            catch (IOException)
            {
            }
            catch (UnauthorizedAccessException)
            {
            }
        }
    }

    private TrackdubSessionFactory CreateFactory(Action<IServiceCollection>? configure = null,
        ExecutionProviderKind? preferredExecutionProvider = null,
        bool requirePreferredExecutionProvider = false)
    {
        var options = new TrackdubOptions
        {
            PreferredExecutionProvider = preferredExecutionProvider,
            RequirePreferredExecutionProvider = requirePreferredExecutionProvider,
            ServiceConfigurator = services =>
            {
                services.Replace(ServiceDescriptor.Singleton<IMediaProbe, FakeMediaProbe>());
                services.Replace(ServiceDescriptor.Singleton<IModelInventoryService>(
                    new FakeModelInventoryService()));
                services.Replace(ServiceDescriptor.Singleton<IStarterPackPresentationService>(
                    new FakeStarterPackPresentationService()));
                services.Replace(ServiceDescriptor.Singleton<IPipelineReadinessService>(
                    new FakePipelineReadinessService()));
                configure?.Invoke(services);
            },
        };
        var services = new ServiceCollection();
        services.AddHeadlessTrackdub(options);
        return new TrackdubSessionFactory(services.BuildServiceProvider());
    }

    private string CreateTempProjectDir()
    {
        string dir = Path.Join(Path.GetTempPath(), "TrackdubTests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        _tempDirs.Add(dir);
        return dir;
    }

    [Fact]
    public void BuildRootCommand_IncludesUiSubcommand()
    {
        RootCommand rootCommand = Program.BuildRootCommand(isSetupInteractive: () => false);

        Command? uiCommand = rootCommand.Subcommands.FirstOrDefault(command =>
            string.Equals(command.Name, "ui", StringComparison.OrdinalIgnoreCase));

        Assert.NotNull(uiCommand);
    }

    [Fact]
    public async Task UiCommand_NonInteractive_ReturnsExitCode1()
    {
        RootCommand rootCommand = Program.BuildRootCommand(isSetupInteractive: () => false);
        ParseResult parseResult = rootCommand.Parse(["ui", "--model-directory", _emptyModelDirectory]);
        int exitCode = await parseResult.InvokeAsync();

        Assert.Equal(Program.ExitArgumentError, exitCode);
    }

    [Fact]
    public void RenderHeader_WithNumericTabLabels_DoesNotThrowMarkupException()
    {
        var console = new TestConsole();
        var renderHeader = typeof(TrackdubTuiApp).GetMethod(
            "RenderHeader",
            BindingFlags.NonPublic | BindingFlags.Static);
        Assert.NotNull(renderHeader);

        var screens = new Dictionary<TuiScreenId, ITuiScreen>
        {
            [TuiScreenId.Home] = new HomeTuiScreen(),
            [TuiScreenId.Models] = new ModelsTuiScreen(),
            [TuiScreenId.Project] = new ProjectTuiScreen(),
            [TuiScreenId.Pipeline] = new PipelineTuiScreen(),
            [TuiScreenId.Log] = new LogTuiScreen(),
        };

        Exception? exception = Record.Exception(() =>
            renderHeader.Invoke(null, [console, TuiScreenId.Models, screens]));

        Assert.Null(exception);
    }

    [Fact]
    public async Task ModelsTuiScreen_RenderAsync_includes_pack_panel_columns()
    {
        using TrackdubSessionFactory factory = CreateFactory();
        var console = new TestConsole();
        var context = new TrackdubTuiContext(factory, console, CancellationToken.None);
        var screen = new ModelsTuiScreen();

        await screen.RenderAsync(context);

        string output = console.Output;
        Assert.Contains("Required", output);
        Assert.Contains("Installed", output);
        Assert.Contains("Status", output);
        Assert.Contains("packs", output, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("ad-hoc download", output, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void ModelsTuiScreen_NeedsVoiceCloningConsentPrompt_respects_apply_readiness()
    {
        var grantedConsentSummary = new StarterPackSummary(
            "premium",
            "Premium / Quality",
            "quality",
            ["default"],
            RequiredCount: 1,
            InstalledCount: 1,
            CanApply: true,
            HasCommercialVerificationGap: false,
            RequiresVoiceCloningConsent: true,
            Recommended: false,
            Applied: false,
            BlockedReason: null,
            StatusLabel: string.Empty);

        StarterPackSummary missingConsentSummary = grantedConsentSummary with
        {
            CanApply = false,
            BlockedReason = "Voice cloning consent is required before applying this pack.",
        };

        Assert.False(ModelsTuiScreen.NeedsVoiceCloningConsentPrompt(grantedConsentSummary));
        Assert.True(ModelsTuiScreen.NeedsVoiceCloningConsentPrompt(missingConsentSummary));
    }

    [Fact]
    public void RenderFooter_ModelsScreen_mentions_packs_and_ad_hoc_download()
    {
        var console = new TestConsole();
        var renderFooter = typeof(TrackdubTuiApp).GetMethod(
            "RenderFooter",
            BindingFlags.NonPublic | BindingFlags.Static);
        Assert.NotNull(renderFooter);

        Exception? exception = Record.Exception(() =>
            renderFooter.Invoke(null, [console, TuiScreenId.Models]));

        Assert.Null(exception);
        string output = console.Output;
        Assert.Contains("packs", output, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("ad-hoc download", output, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task ModelsHandler_GetInventoryAsync_ReturnsManifestEntries()
    {
        TrackdubSessionFactory factory = new TrackdubBuilder()
            .WithModelDirectory(_emptyModelDirectory)
            .WithModelCacheDirectory(_emptyModelDirectory)
            .Build();

        using (factory)
        {
            var entries = await ModelsHandler.GetInventoryAsync(factory, CancellationToken.None);

            Assert.NotEmpty(entries);
            Assert.All(entries, entry => Assert.False(string.IsNullOrWhiteSpace(entry.ModelId)));
        }
    }

    [Fact]
    public void UiCommand_IsInteractiveTerminal_IsFalseWhenStderrRedirected()
    {
        var originalError = Console.Error;
        try
        {
            Console.SetError(TextWriter.Null);
            Assert.False(UiCommand.IsInteractiveTerminal());
        }
        finally
        {
            Console.SetError(originalError);
        }
    }

    [Fact]
    public async Task PipelineHandler_TryLoadSnapshot_ReturnsNullForMissingProject()
    {
        TrackdubSessionFactory factory = new TrackdubBuilder()
            .WithModelDirectory(_emptyModelDirectory)
            .WithModelCacheDirectory(_emptyModelDirectory)
            .Build();

        using (factory)
        {
            PipelineHandler.PipelineSnapshot? snapshot = await PipelineHandler.TryLoadSnapshotAsync(
                factory,
                Path.Join(Path.GetTempPath(), Guid.NewGuid().ToString("N")),
                CancellationToken.None);

            Assert.Null(snapshot);
        }
    }

    [Fact]
    public async Task PipelineHandler_TryLoadSnapshot_ReturnsStageRowsFromProjectDatabase()
    {
        string tempDir = CreateTempProjectDir();
        string projectDir = Path.Join(tempDir, "sample.trackdub");
        Directory.CreateDirectory(projectDir);
        string mediaPath = Path.Join(tempDir, "video.mp4");
        await File.WriteAllBytesAsync(mediaPath, [0x00, 0x00, 0x00, 0x20]);

        using TrackdubSessionFactory factory = CreateFactory();
        await using (TrackdubSession session = factory.CreateSession(projectDir))
        {
            await session.Workspace.CreateMediaSpineAsync(
                new CreateTranscriptProjectRequest("sample", mediaPath),
                CancellationToken.None);
        }

        PipelineHandler.PipelineSnapshot? snapshot = await PipelineHandler.TryLoadSnapshotAsync(
            factory,
            projectDir,
            CancellationToken.None);

        Assert.NotNull(snapshot);
        Assert.Equal("sample", snapshot!.ProjectName);
        Assert.Equal(mediaPath, snapshot.SourceMediaPath);
        Assert.Equal(PipelineHandler.UiStages.Length, snapshot.Stages.Count);
        Assert.All(snapshot.Stages, row => Assert.False(string.IsNullOrWhiteSpace(row.StageName)));
        Assert.Contains(snapshot.Stages, row => row.StageName == StageNames.Asr);
    }

    [Fact]
    public void TuiLogTail_ReadLastLines_ReturnsFinalLinesOnly()
    {
        string tempDir = CreateTempProjectDir();
        string logPath = Path.Join(tempDir, "trackdub.log");
        File.WriteAllLines(logPath, Enumerable.Range(1, 50).Select(index => $"line-{index}"));

        IReadOnlyList<string> tail = TuiLogTail.ReadLastLines(logPath, lineCount: 5);

        Assert.Equal(5, tail.Count);
        Assert.Equal("line-46", tail[0]);
        Assert.Equal("line-50", tail[^1]);
    }

    [Fact]
    public async Task ProjectInfo_reopens_the_visual_revision_published_by_the_sdk()
    {
        var token = TestContext.Current.CancellationToken;
        string tempDir = CreateTempProjectDir();
        string projectDir = Path.Join(tempDir, "mapped.trackdub");
        Directory.CreateDirectory(projectDir);
        string mediaPath = Path.Join(tempDir, "video.mp4");
        await File.WriteAllBytesAsync(mediaPath, [0, 0, 0, 32], token);
        using TrackdubSessionFactory factory = CreateFactory();
        Guid saved;
        await using (var session = factory.CreateSession(projectDir))
        {
            var state = await session.Workspace.CreateMediaSpineAsync(
                new CreateTranscriptProjectRequest("sample", mediaPath), token);
            var media = state.ProjectState.MediaAsset!;
            var source = new Trackdub.Domain.VisualTracking.VisualSourceKey(
                media.ProjectId, media.Id, media.FingerprintSha256, 1, 1, 24, 0, 24, 64, 64, 0, 1, 1, "display-v1");
            var speaker = await session.Services.GetRequiredService<Trackdub.Contracts.Transcripts.ISpeakerRepository>()
                .CreateSpeakerAsync(media.ProjectId, token);
            Guid shot = Guid.NewGuid();
            Guid track = Guid.NewGuid();
            saved = (await session.VisualMaps.PublishAsync(new(source,
                [new(shot, new(0, 24))],
                [new(track, shot, "face", "manual", [new(1, 0, 0, 1, 1, 1)])],
                [new(speaker.Id, track, new(0, 24), Trackdub.Domain.VisualTracking.BindingStatus.Proposed)], []),
                null, token)).Id;
        }

        var detail = await ProjectHandler.TryLoadDetailAsync(factory, projectDir, token);
        Assert.Equal(saved, detail!.VisualMapRevisionId);
        using var output = new StringWriter();
        Assert.Equal(0, await ProjectHandler.ShowVisualMapAsync(factory, projectDir, true, output, token));
        using var json = System.Text.Json.JsonDocument.Parse(output.ToString());
        Assert.Equal(saved, json.RootElement.GetProperty("revision").GetProperty("id").GetGuid());
        Assert.Empty(Program.BuildRootCommand().Parse(["visual-map", "show", "--project", projectDir, "--json"]).Errors);
        Assert.Empty(Program.BuildRootCommand().Parse(["visual-map", "review", "--project", projectDir,
            "--revision", saved.ToString(), "--binding", "0", "--decision", "confirm"]).Errors);
        using var receipt = new StringWriter();
        Assert.Equal(0, await ProjectHandler.ReviewVisualMapAsync(factory, projectDir, saved, 0, "confirm", receipt, token));
        await using var reopened = factory.CreateSession(projectDir);
        var updated = await reopened.Workspace.Project.OpenAsync(token);
        var active = await reopened.VisualMaps.ReadAsync(updated.ProjectState.Project.Id,
            updated.ProjectState.MediaAsset!.Id, null, token);
        Assert.Equal(saved, active!.ParentId);
        Assert.Equal(Trackdub.Domain.VisualTracking.BindingStatus.Confirmed, active.Map.Bindings.Single().Status);
        await Assert.ThrowsAsync<InvalidOperationException>(() => reopened.ReviewVisualBindingAsync(
            saved, 0, Trackdub.Domain.VisualTracking.BindingStatus.Rejected, token));
    }

    [Fact]
    public async Task StageCurrentNativeSemanticPromptBindsCurrentSourceAndHoldsVerifiedMaskLease()
    {
        var token = TestContext.Current.CancellationToken;
        string tempDir = CreateTempProjectDir();
        string projectDir = Path.Join(tempDir, "semantic.trackdub");
        Directory.CreateDirectory(projectDir);
        string mediaPath = Path.Join(tempDir, "video.mp4");
        await File.WriteAllBytesAsync(mediaPath, [0, 0, 0, 32], token);
        var regionalEngine = new RecordingRegionalEngine(projectDir);
        var regionalDecoder = new TestRegionalDecoder();
        var semanticDecoder = new ExactTestSemanticDecoder();
        using var factory = CreateFactory(services =>
        {
            services.Replace(ServiceDescriptor.Singleton<IStemSeparationEngine>(regionalEngine));
            services.Replace(ServiceDescriptor.Singleton<IRegionalSourceAudioDecoder>(regionalDecoder));
            services.Replace(ServiceDescriptor.Singleton<IAudioEventTagger>(new MissingSemanticAudio()));
            services.Replace(ServiceDescriptor.Singleton<IVisualSemanticAnalyzer>(new MissingSemanticVisual()));
            services.Replace(ServiceDescriptor.Singleton<ISemanticSourceDecoder>(semanticDecoder));
        }, ExecutionProviderKind.Cpu, requirePreferredExecutionProvider: true);
        await using var session = factory.CreateSession(projectDir);
        var state = await session.Workspace.CreateMediaSpineAsync(
            new CreateTranscriptProjectRequest("sample", mediaPath), token);
        var media = state.ProjectState.MediaAsset!;
        var source = new VisualSourceKey(media.ProjectId, media.Id, media.FingerprintSha256,
            1, 1, 16000, 0, 16000, 64, 64, 0, 1, 1, "test-rgba");
        var speaker = await session.Services.GetRequiredService<Trackdub.Contracts.Transcripts.ISpeakerRepository>()
            .CreateSpeakerAsync(media.ProjectId, token);
        Guid track = Guid.NewGuid(), shot = Guid.NewGuid();
        var region = new VisualInterval(4000, 8000);
        byte[] pixels = new byte[3 * 336 * 336 * 4];
        var artifact = new VisualConditioningArtifact(VisualConditioningKind.SegmentationMasks, track, null,
            region, Convert.ToHexString(SHA256.HashData(pixels)), pixels.Length, "test",
            VisualConditioningFrameProfile.SamTvRecipe, null);
        await using var input = new MemoryStream(pixels);
        await session.Services.GetRequiredService<IVisualConditioningArtifactStore>().PublishAsync(artifact, input, token);
        var map = new VisualMap(source, [new(shot, new(0, 16000))],
            [new(track, shot, "face", "test", [new(6000, .2, .2, .2, .2, .9)])],
            [new(speaker.Id, track, region, BindingStatus.Confirmed)],
            [new(speaker.Id, track, region, ActivityStatus.Visible)])
        { ConditioningArtifacts = [artifact] };
        var revision = await session.VisualMaps.PublishAsync(map, null, token);
        var frame = new SourceRgbaFrame(6000, 64, 64, new byte[64 * 64 * 4]);
        string frameHash = Convert.ToHexString(SHA256.HashData(frame.Pixels));
        var samples = new float[16000];
        string audioHash = Convert.ToHexString(SHA256.HashData(new byte[16000 * sizeof(float)]));
        Task<CurrentNativeSemanticPromptLease> Stage(Guid revisionId, Guid trackId) =>
            session.StageCurrentNativeSemanticPromptAsync(revisionId, speaker.Id, trackId, region,
                frame, frameHash, new(0, 16000), samples, audioHash, token);
        await Assert.ThrowsAsync<InvalidOperationException>(() => Stage(Guid.NewGuid(), track));
        await Assert.ThrowsAsync<InvalidOperationException>(() => Stage(revision.Id, Guid.NewGuid()));
        var lease = await Stage(revision.Id, track);
        string? stagedPath = null;
        try
        {
            Assert.Equal("speech", lease.Prompt.Text);
            Assert.Contains("ced-unavailable-or-failed", lease.FallbackReasons);
            Assert.Contains("florence-objects-unavailable-or-failed", lease.FallbackReasons);
            stagedPath = Assert.Single(lease.Prompt.Video!.Frames).PixelsPath;
            Assert.True(File.Exists(stagedPath));
            Assert.Throws<ProjectLockedException>(() => ProjectLock.Acquire(projectDir));
        }
        finally { await lease.DisposeAsync(); }

        Assert.Throws<ObjectDisposedException>(() => lease.Prompt);
        Assert.False(File.Exists(stagedPath));
        using (ProjectLock.Acquire(projectDir)) { }
        using var preview = new StringWriter();
        Assert.Empty(Program.BuildRootCommand().Parse(["semantic-prompt", "--project", projectDir,
            "--revision", revision.Id.ToString(), "--speaker", speaker.Id.ToString(), "--track", track.ToString(),
            "--start-pts", "4000", "--end-pts", "8000", "--frame-pts", "6000"]).Errors);
        Assert.Equal(0, await ProjectHandler.PreviewSemanticPromptAsync(factory, projectDir, revision.Id, speaker.Id,
            track, 4000, 8000, 6000, preview, token));
        using var receipt = System.Text.Json.JsonDocument.Parse(preview.ToString());
        Assert.False(receipt.RootElement.GetProperty("separationRun").GetBoolean());
        Assert.Equal(6000L, receipt.RootElement.GetProperty("inputs").GetProperty("framePts").GetInt64());
        Assert.Equal(4000, receipt.RootElement.GetProperty("inputs").GetProperty("audioSamples").GetInt32());
        Assert.Equal(1, receipt.RootElement.GetProperty("maskFrameCount").GetInt32());
        var request = new RegionalSeparationRequest(revision.Id, speaker.Id, track, region, 6000,
            RegionalSeparationConditioning.VisualOnly);
        await Assert.ThrowsAsync<InvalidDataException>(() => session.SeparateReviewedRegionAsync(request, cancellationToken: token));
        Assert.Null(regionalEngine.StagedPath);

        var reviewedMasks = map with
        {
            ConditioningArtifacts = [artifact with { ProducerVersion = $"sam3-test;source-pts-sha256={new string('a', 64)};frame-pts=6000",
                ModelSha256 = new string('b', 64) }]
        };
        var next = await session.VisualMaps.PublishAsync(reviewedMasks, revision.Id, token);
        await Assert.ThrowsAsync<InvalidOperationException>(() => session.SeparateReviewedRegionAsync(request, cancellationToken: token));
        request = request with { RevisionId = next.Id };
        Assert.Empty(Program.BuildRootCommand().Parse(["separate-region", "--project", projectDir,
            "--revision", next.Id.ToString(), "--speaker", speaker.Id.ToString(), "--track", track.ToString(),
            "--start-pts", "4000", "--end-pts", "8000", "--frame-pts", "6000", "--conditioning", "VisualOnly"]).Errors);
        Assert.Empty(Program.BuildRootCommand().Parse(["separate-region", "--project", projectDir,
            "--revision", next.Id.ToString(), "--speaker", speaker.Id.ToString(), "--track", track.ToString(),
            "--start-pts", "4000", "--end-pts", "8000", "--frame-pts", "6000", "--conditioning", "VisualOnly",
            "--context-start-pts", "0", "--context-end-pts", "16000"]).Errors);
        Assert.NotEmpty(Program.BuildRootCommand().Parse(["separate-region", "--project", projectDir,
            "--revision", next.Id.ToString(), "--speaker", speaker.Id.ToString(), "--track", track.ToString(),
            "--start-pts", "4000", "--end-pts", "8000", "--frame-pts", "6000", "--conditioning", "VisualOnly",
            "--context-start-pts", "0"]).Errors);
        Assert.NotEmpty(Program.BuildRootCommand().Parse(["separate-region", "--project", projectDir,
            "--revision", next.Id.ToString(), "--speaker", speaker.Id.ToString(), "--track", track.ToString(),
            "--start-pts", "4000", "--end-pts", "8000", "--frame-pts", "6000", "--conditioning", "VisualOnly",
            "--context-end-pts", "16000"]).Errors);
        await Assert.ThrowsAsync<InvalidOperationException>(() => session.SeparateReviewedRegionAsync(
            request with { Conditioning = RegionalSeparationConditioning.Combined }, cancellationToken: token));
        await Assert.ThrowsAsync<InvalidOperationException>(() => session.SeparateReviewedRegionAsync(
            request with { Conditioning = RegionalSeparationConditioning.SemanticText }, cancellationToken: token));
        var nullEntryEvidence = new Trackdub.Application.SemanticPrompts.SemanticAnchorAudioClockEvidence(
            next.Id, next.Map.Source, speaker.Id, region, new string('d', 64), 12000,
            new string('e', 64), new string('f', 64), [null!], []);
        await Assert.ThrowsAsync<ArgumentException>(() => session.SeparateReviewedRegionAsync(
            request with { Conditioning = RegionalSeparationConditioning.CombinedWithAnchors, AnchorEvidence = nullEntryEvidence },
            cancellationToken: token));
        using var missingAnchorOutput = new StringWriter();
        int missingAnchorExit = await ProjectHandler.SeparateRegionAsync(factory, projectDir,
            request with { Conditioning = RegionalSeparationConditioning.CombinedWithAnchors },
            Path.Join(tempDir, "missing-anchors.json"), missingAnchorOutput, token);
        Assert.Equal(Program.ExitArgumentError, missingAnchorExit);

        var generic = await session.SeparateReviewedRegionAsync(
            request with { Conditioning = RegionalSeparationConditioning.GenericText }, cancellationToken: token);
        Assert.Equal("speech", generic.PromptText);
        Assert.Null(generic.TemporalPrompt);
        Assert.Null(regionalEngine.LastPrompt?.Video);

        int invalidRangeCount = semanticDecoder.AudioRanges.Count;
        await Assert.ThrowsAsync<ArgumentException>(() => session.SeparateReviewedRegionAsync(
            request with { SemanticAudioRange = new VisualInterval(5000, 6000) }, cancellationToken: token));
        Assert.Equal(invalidRangeCount, semanticDecoder.AudioRanges.Count);
        var contextRequest = request with { SemanticAudioRange = new VisualInterval(0, 16000) };
        int stagedRangeCount = semanticDecoder.AudioRanges.Count;
        int stagedRegionalRangeCount = regionalDecoder.AudioRanges.Count;
        var regional = await session.SeparateReviewedRegionAsync(contextRequest, cancellationToken: token);
        var stagedRange = Assert.Single(semanticDecoder.AudioRanges.Skip(stagedRangeCount));
        Assert.Equal(new VisualInterval(0, 16000), stagedRange);
        var stagedRegionalRange = Assert.Single(regionalDecoder.AudioRanges.Skip(stagedRegionalRangeCount));
        Assert.Equal(region, stagedRegionalRange);
        Assert.Equal("cpu", regionalEngine.LastPreferredExecutionProvider);
        Assert.True(regionalEngine.LastRequirePreferredExecutionProvider);
        Assert.Equal(string.Empty, regionalEngine.LastPrompt?.Text);
        Assert.NotNull(regionalEngine.LastPrompt?.Video);
        Assert.Null(regional.PromptText);
        Assert.Null(regional.TemporalPrompt);
        Assert.Equal(12000, regional.Audio.SampleCount48Khz);
        Assert.Equal(new string('c', 64), regional.ModelSha256);
        Assert.False(File.Exists(regionalEngine.StagedPath));
        Assert.True(File.Exists(Path.Join(regional.OutputDirectory, "receipt.json")));
        Assert.NotEqual(regional.Target.Sha256, regional.NativeResidual.Sha256);
        Assert.Equal(new byte[] { 0, 0, 0, 32 }, await File.ReadAllBytesAsync(mediaPath, token));

        // Subregion borrowing a valid boundary mask from a wider publication window (originalPts < region.Start within step/2).
        var boundaryMasks = reviewedMasks with
        {
            ConditioningArtifacts = [artifact with { ProducerVersion = $"sam3-test;source-pts-sha256={new string('a', 64)};frame-pts=3900",
                ModelSha256 = new string('b', 64) }]
        };
        var boundaryRevision = await session.VisualMaps.PublishAsync(boundaryMasks, next.Id, token);
        var boundaryResult = await session.SeparateReviewedRegionAsync(
            request with { RevisionId = boundaryRevision.Id }, cancellationToken: token);
        Assert.True(File.Exists(Path.Join(boundaryResult.OutputDirectory, "receipt.json")));

        regionalEngine.SelectedProvider = "dml";
        await Assert.ThrowsAsync<InvalidDataException>(() => session.SeparateReviewedRegionAsync(
            request with { RevisionId = boundaryRevision.Id }, cancellationToken: token));
        regionalEngine.SelectedProvider = "cpu";

        regionalEngine.Fail = true;
        await Assert.ThrowsAsync<InvalidOperationException>(() => session.SeparateReviewedRegionAsync(
            request with { RevisionId = boundaryRevision.Id }, cancellationToken: token));
        Assert.Equal(3, Directory.EnumerateDirectories(Path.GetDirectoryName(regional.OutputDirectory)!).Count());
        Assert.False(File.Exists(regionalEngine.StagedPath));

        await File.WriteAllBytesAsync(mediaPath, [0, 0, 0, 33], token);
        await Assert.ThrowsAsync<InvalidOperationException>(() => Stage(boundaryRevision.Id, track));
        using (ProjectLock.Acquire(projectDir)) { }
    }

    private sealed class TestRegionalDecoder : IRegionalSourceAudioDecoder
    {
        public List<VisualInterval> AudioRanges { get; } = [];

        public async Task<RegionalSourceAudioReceipt> DecodeRegionAsync(string sourcePath, VisualSourceKey source,
            VisualInterval range, string inputWavePath, CancellationToken cancellationToken)
        {
            AudioRanges.Add(range);
            await File.WriteAllBytesAsync(inputWavePath, [1], cancellationToken);
            return new(0, 48000, 2, 12000, 24000, 12000, 24000, 1,
                await VerifyRegionWaveAsync(inputWavePath, 12000, cancellationToken));
        }

        public async Task<string> VerifyRegionWaveAsync(string wavePath, long sampleCount48Khz, CancellationToken cancellationToken) =>
            Convert.ToHexString(SHA256.HashData(await File.ReadAllBytesAsync(wavePath, cancellationToken)));
    }

    private sealed class RecordingRegionalEngine(string root) : IStemSeparationEngine, IStageRuntimeExecutionReporter
    {
        public string? StagedPath { get; private set; }
        public StemSeparationPrompt? LastPrompt { get; private set; }
        public string? LastPreferredExecutionProvider { get; private set; }
        public bool LastRequirePreferredExecutionProvider { get; private set; }
        public bool Fail { get; set; }
        public string SelectedProvider { get; set; } = "cpu";
        public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }

        public async Task<StemSeparationResult> SeparateAsync(StemSeparationRequest request,
            IProgress<StemSeparationProgress>? progress, CancellationToken cancellationToken)
        {
            Assert.Throws<ProjectLockedException>(() => ProjectLock.Acquire(root));
            Assert.Equal("sam-audio-small-tv-onnx", request.PreferredModelAlias);
            Assert.True(request.RequireVerifiedModelIntegrity);
            Assert.Equal("cpu", request.PreferredExecutionProvider);
            Assert.True(request.RequirePreferredExecutionProvider);
            Assert.True(File.Exists(request.SourceAudioPath));
            Assert.NotNull(request.Prompt);
            LastPreferredExecutionProvider = request.PreferredExecutionProvider;
            LastRequirePreferredExecutionProvider = request.RequirePreferredExecutionProvider;
            LastPrompt = request.Prompt;
            if (request.Prompt.Video is { } video)
            {
                StagedPath = Assert.Single(video.Frames).PixelsPath;
                Assert.True(File.Exists(StagedPath));
            }
            else
            {
                StagedPath = null;
            }
            await File.WriteAllBytesAsync(request.VocalsOutputPath, [2], cancellationToken);
            if (Fail) throw new InvalidOperationException("Test failure after target write.");
            await File.WriteAllBytesAsync(request.AmbianceOutputPath, [3], cancellationToken);
            LastExecutionSummary = new("cpu", SelectedProvider, "tonythethompson/sam-audio-small-tv-onnx");
            return new(0.25, 48000, 1, new Dictionary<string, string>
            {
                ["model_sha256"] = new string('c', 64),
                ["residual_semantics"] = "native-residual",
            });
        }
    }

    private sealed class ExactTestSemanticDecoder : ISemanticSourceDecoder
    {
        public List<VisualInterval> AudioRanges { get; } = [];

        public Task<SemanticSourceInputs> DecodeAsync(string path, VisualSourceKey source, long pts,
            VisualInterval audioRange, CancellationToken token)
        {
            AudioRanges.Add(audioRange);
            var frame = new SourceRgbaFrame(pts, source.Width, source.Height, new byte[source.Width * source.Height * 4]);
            var pcm = new float[checked((int)source.SampleRangeCovering(audioRange, 16000).Count)];
            return Task.FromResult(new SemanticSourceInputs(frame, Convert.ToHexString(SHA256.HashData(frame.Pixels)),
                audioRange, pcm, Convert.ToHexString(SHA256.HashData(new byte[pcm.Length * sizeof(float)])), 1));
        }
    }

    private sealed class MissingSemanticAudio : IAudioEventTagger
    {
        public Task<AudioEventTaggingEvidence> TagAsync(string sourceSha256, ReadOnlyMemory<float> pcm,
            CancellationToken cancellationToken) => throw new InvalidOperationException("Missing test model.");
    }

    private sealed class MissingSemanticVisual : IVisualSemanticAnalyzer
    {
        public Task<VisualSemanticEvidence> DetectObjectsAsync(VisualSourceKey source, SourceRgbaFrame frame,
            string frameSha256, CancellationToken cancellationToken) => throw new InvalidOperationException("Missing test model.");
        public Task<SemanticTargetCaption> CaptionTargetAsync(SemanticPersonSeed seed, SourceRgbaFrame frame,
            CancellationToken cancellationToken) => throw new InvalidOperationException("Missing test model.");
    }

    [Fact]
    public async Task ProjectHandler_TryLoadDetail_ReturnsArtifactRowsForProject()
    {
        string tempDir = CreateTempProjectDir();
        string projectDir = Path.Join(tempDir, "sample.trackdub");
        Directory.CreateDirectory(projectDir);
        string mediaPath = Path.Join(tempDir, "video.mp4");
        await File.WriteAllBytesAsync(mediaPath, [0x00, 0x00, 0x00, 0x20]);

        using TrackdubSessionFactory factory = CreateFactory();
        await using (TrackdubSession session = factory.CreateSession(projectDir))
        {
            await session.Workspace.CreateMediaSpineAsync(
                new CreateTranscriptProjectRequest("sample", mediaPath),
                CancellationToken.None);
        }

        ProjectHandler.ProjectDetailSnapshot? detail = await ProjectHandler.TryLoadDetailAsync(
            factory,
            projectDir,
            CancellationToken.None);

        Assert.NotNull(detail);
        Assert.Equal("sample", detail!.ProjectName);
        Assert.Equal(mediaPath, detail.SourceMediaPath);
    }

    [Fact]
    public async Task ProjectHandler_TryCreateAsync_AcceptsQuotedMediaPath()
    {
        string tempDir = CreateTempProjectDir();
        string mediaPath = Path.Join(tempDir, "video.mp4");
        await File.WriteAllBytesAsync(mediaPath, [0x00, 0x00, 0x00, 0x20]);
        string quotedMediaPath = $"\"{mediaPath}\"";
        string outputDirectory = Path.Join(tempDir, "quoted.trackdub");

        using TrackdubSessionFactory factory = CreateFactory();
        (int exitCode, ProjectHandler.ProjectCreateResult? result) = await ProjectHandler.TryCreateAsync(
            factory,
            quotedMediaPath,
            projectName: null,
            $"'{outputDirectory}'",
            CancellationToken.None);

        Assert.Equal(Program.ExitSuccess, exitCode);
        Assert.NotNull(result);
        Assert.Equal(outputDirectory, result!.ProjectPath);
        Assert.True(File.Exists(result.SourceMediaPath));
        Assert.Equal(Path.GetFullPath(mediaPath), Path.GetFullPath(result.SourceMediaPath!));
    }

    [Fact]
    public async Task ProjectHandler_TryLoadDetail_AcceptsQuotedProjectPath()
    {
        string tempDir = CreateTempProjectDir();
        string projectDir = Path.Join(tempDir, "sample.trackdub");
        Directory.CreateDirectory(projectDir);
        string mediaPath = Path.Join(tempDir, "video.mp4");
        await File.WriteAllBytesAsync(mediaPath, [0x00, 0x00, 0x00, 0x20]);

        using TrackdubSessionFactory factory = CreateFactory();
        await using (TrackdubSession session = factory.CreateSession(projectDir))
        {
            await session.Workspace.CreateMediaSpineAsync(
                new CreateTranscriptProjectRequest("sample", mediaPath),
                CancellationToken.None);
        }

        ProjectHandler.ProjectDetailSnapshot? detail = await ProjectHandler.TryLoadDetailAsync(
            factory,
            $"\"{projectDir}\"",
            CancellationToken.None);

        Assert.NotNull(detail);
        Assert.Equal("sample", detail!.ProjectName);
        Assert.Equal(Path.GetFullPath(projectDir), Path.GetFullPath(detail.ProjectPath!));
    }

    [Fact]
    public async Task HomeTuiScreen_CreateProject_AcceptsQuotedMediaPath()
    {
        string tempDir = CreateTempProjectDir();
        string mediaPath = Path.Join(tempDir, "video.mp4");
        await File.WriteAllBytesAsync(mediaPath, [0x00, 0x00, 0x00, 0x20]);

        using TrackdubSessionFactory factory = CreateFactory();
        var console = new TestConsole();
        console.Profile.Capabilities.Interactive = true;
        console.Input.PushTextWithEnter($"\"{mediaPath}\"");
        console.Input.PushTextWithEnter(string.Empty);

        var context = new TrackdubTuiContext(factory, console, CancellationToken.None);
        var screen = new HomeTuiScreen();

        bool handled = await screen.HandleKeyAsync(
            new ConsoleKeyInfo('n', ConsoleKey.N, shift: false, alt: false, control: false),
            context);

        Assert.True(handled);
        Assert.False(string.IsNullOrWhiteSpace(context.ProjectPath));
        Assert.Contains("Created and opened", context.StatusMessage, StringComparison.Ordinal);
        Assert.DoesNotContain('"', context.ProjectPath);
    }

    [Fact]
    public async Task TryRenderScreenAsync_InvalidOperationException_SetsStatusWithoutThrowing()
    {
        using TrackdubSessionFactory factory = CreateFactory();
        var console = new TestConsole();
        var context = new TrackdubTuiContext(factory, console, CancellationToken.None);

        await TrackdubTuiApp.TryRenderScreenAsync(new ThrowingTuiScreen(), context);

        Assert.Equal("pack schema is invalid", context.StatusMessage);
        Assert.Contains("pack schema is invalid", console.Output);
    }

    private sealed class ThrowingTuiScreen : ITuiScreen
    {
        public TuiScreenId Id => TuiScreenId.Models;

        public string Title => "Throw";

        public Task RenderAsync(TrackdubTuiContext context) =>
            throw new InvalidOperationException("pack schema is invalid");

        public Task<bool> HandleKeyAsync(ConsoleKeyInfo key, TrackdubTuiContext context) =>
            Task.FromResult(false);
    }
}
