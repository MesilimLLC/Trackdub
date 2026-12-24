using Microsoft.Extensions.DependencyInjection;
using Trackdub.Application.LipSynthesis;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.Media;
using Trackdub.Inference.Onnx;
using Trackdub.Media.LipSynthesis.NvidiaMaxine;
using Trackdub.TestDoubles;

namespace Trackdub.Composition.Tests.LipSynthesis;

/// <summary>
/// Runs the lip-synthesis stage with the engine and face checks the app registers, on a real clip, with
/// NVIDIA Maxine LipSync. Skips unless the AR SDK, the host, the face models and the fixtures are set up.
/// Never downloads.
/// </summary>
public sealed class NvidiaMaxineRealStageTests(ITestOutputHelper output)
{
    [Fact]
    [Trait("Category", "Integration")]
    public async Task HandleAsync_FrontalFaceFixture_SynthesizesWithMaxine()
    {
        string? video = Environment.GetEnvironmentVariable(LipSynthesisIntegrationSupport.VideoFixtureEnvVar);
        string? audio = Environment.GetEnvironmentVariable(LipSynthesisIntegrationSupport.AudioFixtureEnvVar);
        string? unavailable = NvidiaMaxineLipSynthesisEngine.GetUnavailableReason(NvidiaMaxineLipSyncOptions.FromEnvironment());
        Assert.SkipUnless(unavailable is null, unavailable ?? string.Empty);
        Assert.SkipUnless(LipSynthesisIntegrationSupport.AreFaceModelsPresent(), "The face models are not in the model cache.");
        Assert.SkipUnless(File.Exists(video) && File.Exists(audio), "The lip-synthesis video and audio fixtures are not set.");

        var services = new ServiceCollection();
        services.AddTrackdub();
        services.AddSingleton(BenchmarkModelPathResolver.CreateDefault());
        await using ServiceProvider provider = services.BuildServiceProvider();

        string directory = Directory.CreateTempSubdirectory("trackdub-maxine-stage-").FullName;
        try
        {
            var projectId = Guid.NewGuid();
            var artifactStore = new FakeArtifactStore(directory);
            var mediaRepository = new FakeMediaAssetRepository();
            var handler = new LipSynthesisStageHandler(
                lipSynthesisEngine: provider.GetRequiredService<ILipSynthesisEngine>(),
                faceDetector: provider.GetRequiredService<IFaceDetector>(),
                faceLandmarkProvider: provider.GetRequiredService<IFaceLandmarkProvider>(),
                facePoseEstimator: provider.GetRequiredService<IFacePoseEstimator>(),
                artifactStore: artifactStore,
                stageRunStore: new FakeProjectStageRunStore(),
                segmentRepository: new FakeLipSynthesisSegmentRepository(),
                mediaAssetRepository: mediaRepository);
            var mediaAsset = new MediaAsset(
                Id: Guid.NewGuid(),
                ProjectId: projectId,
                SourceFilePath: video!,
                SourceFileName: Path.GetFileName(video!),
                FingerprintSha256: "integration-fixture",
                SourceSizeBytes: new FileInfo(video!).Length,
                SourceLastWriteTimeUtc: File.GetLastWriteTimeUtc(video!),
                FormatName: "mp4",
                DurationSeconds: 10.0,
                HasAudio: true,
                HasVideo: true,
                CreatedAtUtc: DateTimeOffset.UtcNow);

            LipSynthesisStageResult result = await handler.HandleAsync(
                new LipSynthesisStageRequest(
                    ProjectId: projectId,
                    MediaAsset: mediaAsset,
                    SourceVideoPath: video!,
                    DubbedAudioPath: audio!,
                    SpeakerTurns:
                    [
                        new LipSynthesisTurn(Guid.NewGuid(), TimeSpan.FromSeconds(0.5), TimeSpan.FromSeconds(3.5), "spk-integration"),
                    ],
                    IsEnabled: true,
                    IsLicenseApproved: true,
                    AllowExperimentalExecution: false),
                TestContext.Current.CancellationToken);

            LipSynthesisSegment segment = Assert.Single(result.Segments);
            output.WriteLine($"{segment.Status} skip='{segment.SkipReason}' fail='{segment.FailureReason}'");
            Assert.Equal(LipSynthesisSegmentStatus.Synthesized, segment.Status);
            Assert.Equal(NvidiaMaxineLipSynthesisEngine.ModelIdValue, segment.ModelId);
            ProjectArtifact take = Assert.Single(mediaRepository.Artifacts, artifact => artifact.Kind == ArtifactKind.LipSynthesisTake);
            string clip = artifactStore.GetPath(take.RelativePath);
            Assert.True(new FileInfo(clip).Length > 0);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
}
