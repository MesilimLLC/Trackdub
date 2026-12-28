using Microsoft.Data.Sqlite;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Trackdub.Application.LipSynthesis;
using Trackdub.Application.Pipeline;
using Trackdub.Application.Transcripts;
using Trackdub.Composition.LipSynthesis;
using Trackdub.Contracts;
using Trackdub.Contracts.Licensing;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Domain.StageRuns;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Infrastructure.Settings;
using Trackdub.Media.LipSynthesis.NvidiaMaxine;
using Trackdub.Sdk.Composition;
using Trackdub.TestDoubles;

namespace Trackdub.Sdk.Tests;

/// <summary>
/// Runs the real pre-flight, readiness, and model setup against a temporary model cache in which the
/// engine is installed (LatentSync, or Maxine without LatentSync), so only the face models decide the outcome.
/// </summary>
public sealed class LipSynthesisCompanionProvisioningTests : IDisposable
{
    private readonly string root = Directory.CreateTempSubdirectory("trackdub-lip-companions-").FullName;
    private readonly RecordingDownloader downloader = new();
    private bool maxineInstalled;

    [Fact]
    public async Task MissingFaceModels_AreDownloadedAndTheRunContinues()
    {
        var interaction = new RecordingInteraction(RuntimeModelSetupDecision.Download);

        DubbingRunResult result = await RunLipSynthesisAsync(interaction);

        Assert.NotEqual(DubbingRunStatus.PreFlightFailed, result.OverallStatus);
        Assert.Equal(LipSynthesisModelRequirements.CompanionManifestAliases, interaction.PromptedModelIds);
        Assert.Equal(2, downloader.FaceModelAttempts);
    }

    [Fact]
    public async Task FaceModelsAlreadyInTheModelCache_AreNotOfferedAgain()
    {
        await RunLipSynthesisAsync(new RecordingInteraction(RuntimeModelSetupDecision.Download));
        Assert.Equal(2, downloader.FaceModelAttempts);
        var interaction = new RecordingInteraction(RuntimeModelSetupDecision.Cancel);

        DubbingRunResult result = await RunLipSynthesisAsync(interaction);

        Assert.NotEqual(DubbingRunStatus.PreFlightFailed, result.OverallStatus);
        Assert.Empty(interaction.PromptedModelIds);
        Assert.Equal(2, downloader.FaceModelAttempts);
    }

    [Fact]
    public async Task DecliningTheFaceModels_StopsTheRunAfterOnePrompt()
    {
        var interaction = new RecordingInteraction(RuntimeModelSetupDecision.Cancel);

        DubbingRunResult result = await RunLipSynthesisAsync(interaction);

        Assert.Equal(DubbingRunStatus.PreFlightFailed, result.OverallStatus);
        string failure = Assert.Single(result.PreFlightFailures!);
        Assert.StartsWith("Provisioning of ", failure, StringComparison.Ordinal);
        Assert.EndsWith("was cancelled.", failure, StringComparison.Ordinal);
        Assert.Contains(LipSynthesisModelRequirements.FaceDetectorManifestAlias, failure, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("failed", failure, StringComparison.OrdinalIgnoreCase);
        Assert.Equal([LipSynthesisModelRequirements.FaceDetectorManifestAlias], interaction.PromptedModelIds);
        Assert.Equal(0, downloader.FaceModelAttempts);
    }

    [Fact]
    public async Task HeadlessRun_WithAFailingDownload_StopsAfterOneAttempt()
    {
        downloader.FaceModelsFail = true;

        DubbingRunResult result = await RunLipSynthesisAsync(interaction: null);

        Assert.Equal(DubbingRunStatus.PreFlightFailed, result.OverallStatus);
        Assert.Equal(1, downloader.FaceModelAttempts);
    }

    [Fact]
    public async Task MaxineRun_DownloadsOnlyTheFaceModels()
    {
        maxineInstalled = true;
        var interaction = new RecordingInteraction(RuntimeModelSetupDecision.Download);

        DubbingRunResult result = await RunLipSynthesisAsync(interaction);

        Assert.NotEqual(DubbingRunStatus.PreFlightFailed, result.OverallStatus);
        Assert.Equal(LipSynthesisModelRequirements.CompanionManifestAliases, interaction.PromptedModelIds);
        Assert.Equal(2, downloader.FaceModelAttempts);
        Assert.Equal(0, downloader.OtherAttempts);
    }

    [Theory]
    [InlineData(false, null)]
    [InlineData(true, null)]
    [InlineData(true, "nvidia-maxine-lipsync-es")]
    public async Task StageSetup_DownloadsTheFaceModelsAndTheStageBecomesReady(bool maxine, string? alias)
    {
        maxineInstalled = maxine;
        var interaction = new RecordingInteraction(RuntimeModelSetupDecision.Download);
        using TrackdubSessionFactory factory = CreateFactory(interaction);
        await using TrackdubSession session = factory.CreateSession(
            Directory.CreateDirectory(Path.Join(root, "sample.trackdub")).FullName);
        await InstallLatentSyncUnlessMaxineAsync(session);
        int downloadsBeforeSetup = downloader.OtherAttempts;
        var selections = new RuntimeModelSelections(
            AsrModelOverride.Auto, false, new Dictionary<string, ExecutionProviderKind>(), LipSynthesisModelAlias: alias);
        IPipelineReadinessService readiness = factory.GetRequiredService<IPipelineReadinessService>();
        async Task<ReadinessState> EvaluateAsync() => Assert.Single((await readiness.EvaluateAsync(
            [RuntimeStage.LipSynthesis], selections, state: null, TestContext.Current.CancellationToken)).Stages).Status;

        ReadinessState before = await EvaluateAsync();
        RuntimeModelSetupResult setup = await factory.GetRequiredService<IStageReadinessOrchestrator>().ProvisionStageAsync(
            new StageReadinessProvisionRequest(
                StageNames.LipSynthesis,
                session.Workspace,
                selections,
                interaction.CreateCallbacks(progress: null, TestContext.Current.CancellationToken),
                SourceLanguageCode: null,
                TargetLanguageCode: null,
                LipSyncModelAlias: null,
                LipSynthesisModelAlias: alias,
                RequiresVoiceClone: false),
            TestContext.Current.CancellationToken);

        Assert.Equal(ReadinessState.DownloadRequired, before);
        Assert.True(setup.IsReady);
        Assert.Equal(LipSynthesisModelRequirements.CompanionManifestAliases, interaction.PromptedModelIds);
        Assert.Equal(downloadsBeforeSetup, downloader.OtherAttempts);
        Assert.Equal(ReadinessState.Ready, await EvaluateAsync());
    }

    public void Dispose()
    {
        SqliteConnection.ClearAllPools();
        Directory.Delete(root, recursive: true);
    }

    private async Task<DubbingRunResult> RunLipSynthesisAsync(IPipelineModelSetupInteraction? interaction)
    {
        string projectDir = Directory.CreateDirectory(Path.Join(root, Guid.NewGuid().ToString("N"), "sample.trackdub")).FullName;
        string mediaPath = Path.Join(root, "video.mp4");
        await File.WriteAllBytesAsync(mediaPath, [0x00, 0x00, 0x00, 0x20], TestContext.Current.CancellationToken);
        using TrackdubSessionFactory factory = CreateFactory(interaction);

        await using (TrackdubSession session = factory.CreateSession(projectDir))
        {
            await InstallLatentSyncUnlessMaxineAsync(session);
            await session.Workspace.CreateMediaSpineAsync(
                new CreateTranscriptProjectRequest("sample", mediaPath), TestContext.Current.CancellationToken);
        }

        return await new TrackdubDubbingEngine(factory).ExecuteAsync(new DubbingSessionOptions
        {
            SourceMediaPath = mediaPath,
            ProjectOutputDirectory = projectDir,
            TargetLanguageCode = "es",
            StageFilter = [StageNames.LipSynthesis],
        }, cancellationToken: TestContext.Current.CancellationToken);
    }

    private async Task InstallLatentSyncUnlessMaxineAsync(TrackdubSession session)
    {
        if (maxineInstalled)
        {
            return;
        }

        RequiredRuntimeModelStatus latentSync = await session.Workspace.RuntimeModels.DownloadRequiredModelAsync(
            new RuntimeModelRequest(RuntimeStage.LipSynthesis), cancellationToken: TestContext.Current.CancellationToken);
        Assert.True(latentSync.IsAvailable, latentSync.FailureReason);
    }

    private TrackdubSessionFactory CreateFactory(IPipelineModelSetupInteraction? interaction)
    {
        var storagePaths = new TrackdubStoragePaths(Path.Join(root, "app-data"));
        var services = new ServiceCollection();
        services.AddHeadlessTrackdub(new TrackdubOptions
        {
            ServiceConfigurator = configured =>
            {
                configured.Replace(ServiceDescriptor.Singleton<IMediaProbe, FakeMediaProbe>());
                configured.Replace(ServiceDescriptor.Singleton<IFileFingerprintService>(
                    new FakeFileFingerprintService(new FileFingerprint("sdk-test-media-hash", 4, DateTimeOffset.UnixEpoch))));
                configured.Replace(ServiceDescriptor.Singleton(storagePaths));
                configured.Replace(ServiceDescriptor.Singleton<IAppStoragePaths>(storagePaths));
                configured.Replace(ServiceDescriptor.Singleton<IModelCacheRegistrar>(new NoOpRegistrar()));
                configured.Replace(ServiceDescriptor.Singleton<IModelHashVerifier>(new AcceptingHashVerifier()));
                configured.Replace(ServiceDescriptor.Singleton<IModelDownloaderContract>(downloader));
                // A real Maxine install on the test machine must not decide the outcome.
                configured.Replace(ServiceDescriptor.Singleton<ILipSynthesisEngine>(new PreferredLipSynthesisEngine(
                [
                    new StubEngine(NvidiaMaxineLipSynthesisEngine.ProviderIdValue, maxineInstalled),
                    new StubEngine("latentsync-onnx", isAvailable: !maxineInstalled),
                ])));
                configured.Replace(ServiceDescriptor.Singleton<IRuntimePlanner>(new FakeRuntimePlanner
                {
                    PlanHandler = request => new StageRuntimePlan
                    {
                        Stage = request.Stage,
                        Status = maxineInstalled ? StageRuntimePlanStatus.DownloadRequired : StageRuntimePlanStatus.Ready,
                        ModelId = "ByteDance/LatentSync-1.6",
                        ModelAlias = "latentsync-1.6",
                        ExecutionProvider = ExecutionProviderKind.Cpu,
                    },
                }));
                if (interaction is not null)
                {
                    configured.Replace(ServiceDescriptor.Singleton(interaction));
                }
            },
        });
        return new TrackdubSessionFactory(services.BuildServiceProvider());
    }

    private sealed class RecordingInteraction(RuntimeModelSetupDecision decision) : IPipelineModelSetupInteraction
    {
        public List<string> PromptedModelIds { get; } = [];

        public RuntimeModelSetupCallbacks CreateCallbacks(
            IProgress<PipelineProgressEvent>? progress,
            CancellationToken cancellationToken) =>
            new(
                ResolveDecisionAsync: prompt =>
                {
                    PromptedModelIds.Add(prompt.Status.ModelId);
                    return Task.FromResult(decision);
                },
                PickImportFileAsync: () => Task.FromResult<string?>(null),
                CreateDownloadProgress: _ => new Progress<ModelDownloadProgress>(),
                RunOperationAsync: (operation, _) => operation(cancellationToken));
    }

    private sealed class RecordingDownloader : IModelDownloaderContract
    {
        private const int RunawayLimit = 5;

        public bool FaceModelsFail { get; set; }

        public int FaceModelAttempts { get; private set; }

        public int OtherAttempts { get; private set; }

        public Task<bool> DownloadAsync(
            string modelId,
            string fileName,
            string destinationPath,
            IProgress<ModelDownloadProgress>? progress = null,
            CancellationToken cancellationToken = default,
            string? revision = null) => WriteAsync(destinationPath, cancellationToken);

        public Task<bool> DownloadUriAsync(
            Uri sourceUri,
            string destinationPath,
            IProgress<ModelDownloadProgress>? progress = null,
            CancellationToken cancellationToken = default) => WriteAsync(destinationPath, cancellationToken);

        public Task<bool> VerifyHashAsync(string filePath, string expectedHash, CancellationToken cancellationToken = default) =>
            Task.FromResult(true);

        private async Task<bool> WriteAsync(string destinationPath, CancellationToken cancellationToken)
        {
            if (destinationPath.Contains("MediaPipe", StringComparison.OrdinalIgnoreCase))
            {
                if (++FaceModelAttempts >= RunawayLimit)
                {
                    throw new InvalidOperationException("The download is being repeated without end.");
                }

                if (FaceModelsFail)
                {
                    return false;
                }
            }
            else
            {
                OtherAttempts++;
            }

            Directory.CreateDirectory(Path.GetDirectoryName(destinationPath)!);
            await File.WriteAllBytesAsync(destinationPath, [0], cancellationToken);
            return true;
        }
    }

    private sealed class NoOpRegistrar : IModelCacheRegistrar
    {
        public Task RegisterAsync(LocalModelCacheRecord record, CancellationToken cancellationToken = default) => Task.CompletedTask;
    }

    private sealed class AcceptingHashVerifier : IModelHashVerifier
    {
        private static readonly HashVerificationResult Accepted = new(true, true, null, null, null);

        public Task<HashVerificationResult> VerifyAsync(ModelManifest manifest, string filePath, CancellationToken cancellationToken = default) =>
            Task.FromResult(Accepted);

        public Task<HashVerificationResult> VerifyAsync(string? expectedSha256, string filePath, CancellationToken cancellationToken = default) =>
            Task.FromResult(Accepted);
    }

    private sealed class StubEngine(string providerId, bool isAvailable) : ILipSynthesisEngine
    {
        public bool IsAvailable => isAvailable;

        public bool IsExperimental => false;

        public string ProviderId => providerId;

        public string ModelId => providerId + "-model";

        public Task<LipSynthesisResult> SynthesizeTurnAsync(LipSynthesisRequest request, CancellationToken cancellationToken) =>
            throw new NotSupportedException();
    }
}
