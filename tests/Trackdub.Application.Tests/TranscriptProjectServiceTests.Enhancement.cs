using Trackdub.Contracts;
using Trackdub.Contracts.Licensing;
using Trackdub.Application.Mixing;
using Trackdub.Application.Projects;
using Trackdub.Application.Transcripts;
using Trackdub.Application.Transcripts.Stages;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.AudioQuality;
using Trackdub.Domain.Media;
using Trackdub.Domain.Projects;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.StageRuns;
using Trackdub.Domain.Transcript;
using Trackdub.Domain.Translation;
using Trackdub.Domain.Tts;
using Trackdub.TestDoubles;
using System.Security.Cryptography;

#pragma warning disable CS0618

namespace Trackdub.Application.Tests;

public partial class TranscriptProjectServiceTests
{
    [Fact]
    public async Task SpeechAudioEnhancement_wired_enhancement_handler_runs_and_produces_artifact()
    {
        string tempDirectory = CreateTempDirectory();
        string sourcePath = Path.Join(tempDirectory, "sample.mp4");
        await File.WriteAllBytesAsync(sourcePath, [1, 2, 3, 4], TestContext.Current.CancellationToken);

        FakeServiceScope scope = CreateScope(tempDirectory, enableSpeechEnhancement: true);
        TranscriptProjectState result = await scope.Service.CreateAsync(
            new CreateTranscriptProjectRequest("Speech Enhancement Test", sourcePath),
            TestContext.Current.CancellationToken);

        Assert.Equal(1, scope.SpeechAudioEnhancementService.CallCount);
        Assert.Contains(result.ProjectState.Artifacts, a => a.Kind == ArtifactKind.SpeechEnhancedAudio);
    }

    [Fact]
    public async Task SpeechAudioEnhancement_failure_is_nonfatal_and_transcript_is_still_generated()
    {
        string tempDirectory = CreateTempDirectory();
        string sourcePath = Path.Join(tempDirectory, "sample.mp4");
        await File.WriteAllBytesAsync(sourcePath, [1, 2, 3, 4], TestContext.Current.CancellationToken);

        var enhancementService = new FakeSpeechAudioEnhancementService { ThrowOnEnhance = true };
        FakeServiceScope scope = CreateScope(
            tempDirectory,
            speechAudioEnhancementService: enhancementService,
            enableSpeechEnhancement: true);
        TranscriptProjectState result = await scope.Service.CreateAsync(
            new CreateTranscriptProjectRequest("Speech Enhancement Fail Test", sourcePath),
            TestContext.Current.CancellationToken);

        Assert.Equal(1, enhancementService.CallCount);
        Assert.NotNull(result.CurrentTranscriptRevision);
        Assert.DoesNotContain(result.ProjectState.Artifacts, a => a.Kind == ArtifactKind.SpeechEnhancedAudio);
    }

    [Fact]
    public async Task SpeechAudioEnhancement_disabled_handler_not_called_and_no_enhanced_artifact()
    {
        string tempDirectory = CreateTempDirectory();
        string sourcePath = Path.Join(tempDirectory, "sample.mp4");
        await File.WriteAllBytesAsync(sourcePath, [1, 2, 3, 4], TestContext.Current.CancellationToken);

        FakeServiceScope scope = CreateScope(tempDirectory, enableSpeechEnhancement: false);
        TranscriptProjectState result = await scope.Service.CreateAsync(
            new CreateTranscriptProjectRequest("Speech Enhancement Disabled Test", sourcePath),
            TestContext.Current.CancellationToken);

        Assert.Equal(0, scope.SpeechAudioEnhancementService.CallCount);
        Assert.DoesNotContain(result.ProjectState.Artifacts, a => a.Kind == ArtifactKind.SpeechEnhancedAudio);
    }

    [Fact]
    public async Task SpeechAudioEnhancement_prep_analyzes_enhanced_audio_when_enhancement_succeeds()
    {
        string tempDirectory = CreateTempDirectory();
        string sourcePath = Path.Join(tempDirectory, "sample.mp4");
        await File.WriteAllBytesAsync(sourcePath, [1, 2, 3, 4], TestContext.Current.CancellationToken);

        FakeServiceScope scope = CreateScope(tempDirectory, enableSpeechEnhancement: true);
        TranscriptProjectState result = await scope.Service.CreateAsync(
            new CreateTranscriptProjectRequest("Speech Enhancement Prep Input Test", sourcePath),
            TestContext.Current.CancellationToken);

        ProjectArtifact enhanced = Assert.Single(
            result.ProjectState.Artifacts,
            artifact => artifact.Kind == ArtifactKind.SpeechEnhancedAudio);
        ProjectArtifact normalized = TranscriptWorkflowUtilities.GetLatestArtifactByKind(
            result.ProjectState.Artifacts,
            ArtifactKind.NormalizedAudio)
            ?? throw new InvalidOperationException("Expected normalized audio artifact.");
        string enhancedPath = scope.ArtifactStore.GetPath(enhanced.RelativePath);
        string normalizedPath = scope.ArtifactStore.GetPath(normalized.RelativePath);

        Assert.Contains(
            scope.AudioQualityAnalyzer.Requests,
            request => string.Equals(request.AudioPath, enhancedPath, StringComparison.OrdinalIgnoreCase)
                && request.SourceKind == SpeechAudioSourceKind.FullMix);
        Assert.DoesNotContain(
            scope.AudioQualityAnalyzer.Requests,
            request => string.Equals(request.AudioPath, normalizedPath, StringComparison.OrdinalIgnoreCase)
                && request.SourceKind == SpeechAudioSourceKind.FullMix);
    }

    [Fact]
    public async Task SpeechAudioEnhancement_preparation_honors_per_run_provider_pin()
    {
        string tempDirectory = CreateTempDirectory();
        string sourcePath = Path.Join(tempDirectory, "sample.mp4");
        await File.WriteAllBytesAsync(sourcePath, [1, 2, 3, 4], TestContext.Current.CancellationToken);

        FakeServiceScope scope = CreateScope(tempDirectory, enableSpeechEnhancement: true);
        InferenceModelPreferences preferences = CreateSpeechEnhancementPin(ExecutionProviderKind.TensorRTRtx);
        await scope.Service.CreateAsync(
            new CreateTranscriptProjectRequest(
                "Speech Enhancement Pin Test",
                sourcePath,
                EnableSpeakerDiarization: false,
                ModelPreferences: preferences),
            TestContext.Current.CancellationToken);

        Assert.Equal(1, scope.SpeechAudioEnhancementService.CallCount);
        SpeechAudioEnhancementOptions options =
            Assert.IsType<SpeechAudioEnhancementOptions>(scope.SpeechAudioEnhancementService.LastRequest!.Options);
        Assert.Equal(ExecutionProviderKind.TensorRTRtx, options.PreferredExecutionProvider);
        Assert.True(options.RequirePreferredExecutionProvider);
    }

    [Fact]
    public async Task SpeechAudioEnhancement_reruns_when_existing_artifact_provider_differs_from_pin()
    {
        string tempDirectory = CreateTempDirectory();
        string sourcePath = Path.Join(tempDirectory, "sample.mp4");
        await File.WriteAllBytesAsync(sourcePath, [1, 2, 3, 4], TestContext.Current.CancellationToken);

        FakeServiceScope scope = CreateScope(tempDirectory, enableSpeechEnhancement: true);
        await scope.Service.CreateAsync(
            new CreateTranscriptProjectRequest(
                "Speech Enhancement Reuse Test",
                sourcePath,
                EnableSpeakerDiarization: false),
            TestContext.Current.CancellationToken);
        Assert.Equal(1, scope.SpeechAudioEnhancementService.CallCount);

        InferenceModelPreferences preferences = CreateSpeechEnhancementPin(ExecutionProviderKind.Cuda);
        await scope.Workspace.RunTranscriptStageAsync(
            StageNames.Asr,
            new TranscriptRunOptions
            {
                EnableSpeakerDiarization = false,
                ModelPreferences = preferences,
            },
            TestContext.Current.CancellationToken);

        Assert.Equal(2, scope.SpeechAudioEnhancementService.CallCount);
        SpeechAudioEnhancementOptions options =
            Assert.IsType<SpeechAudioEnhancementOptions>(scope.SpeechAudioEnhancementService.LastRequest!.Options);
        Assert.Equal(ExecutionProviderKind.Cuda, options.PreferredExecutionProvider);
        Assert.True(options.RequirePreferredExecutionProvider);

        await scope.Workspace.RunTranscriptStageAsync(
            StageNames.Asr,
            new TranscriptRunOptions
            {
                EnableSpeakerDiarization = false,
                ModelPreferences = preferences,
            },
            TestContext.Current.CancellationToken);

        Assert.Equal(2, scope.SpeechAudioEnhancementService.CallCount);
    }

    [Fact]
    public async Task SpeechAudioEnhancement_reruns_when_settings_provider_differs_from_selected_provider()
    {
        string tempDirectory = CreateTempDirectory();
        string sourcePath = Path.Join(tempDirectory, "sample.mp4");
        await File.WriteAllBytesAsync(sourcePath, [1, 2, 3, 4], TestContext.Current.CancellationToken);

        var settingsService = new FakeStudioSettingsService();
        await settingsService.SaveAsync(
            StudioSettings.Default with
            {
                HardwareOverrides = new Dictionary<string, ExecutionProviderKind>
                {
                    ["SpeechEnhancement"] = ExecutionProviderKind.Cpu,
                },
                RequirePreferredExecutionProviders = true,
            },
            TestContext.Current.CancellationToken);
        FakeServiceScope scope = CreateScope(
            tempDirectory,
            enableSpeechEnhancement: true,
            studioSettingsService: settingsService);
        await scope.Service.CreateAsync(
            new CreateTranscriptProjectRequest(
                "Speech Enhancement Settings Reuse Test",
                sourcePath,
                EnableSpeakerDiarization: false),
            TestContext.Current.CancellationToken);
        Assert.Equal(1, scope.SpeechAudioEnhancementService.CallCount);
        SpeechAudioEnhancementOptions firstOptions =
            Assert.IsType<SpeechAudioEnhancementOptions>(scope.SpeechAudioEnhancementService.LastRequest!.Options);
        Assert.Equal(ExecutionProviderKind.Cpu, firstOptions.PreferredExecutionProvider);
        Assert.True(firstOptions.RequirePreferredExecutionProvider);

        await settingsService.SaveAsync(
            StudioSettings.Default with
            {
                HardwareOverrides = new Dictionary<string, ExecutionProviderKind>
                {
                    ["SpeechEnhancement"] = ExecutionProviderKind.Cuda,
                },
                RequirePreferredExecutionProviders = true,
            },
            TestContext.Current.CancellationToken);
        await scope.Workspace.RunTranscriptStageAsync(
            StageNames.Asr,
            new TranscriptRunOptions { EnableSpeakerDiarization = false },
            TestContext.Current.CancellationToken);

        Assert.Equal(2, scope.SpeechAudioEnhancementService.CallCount);
        SpeechAudioEnhancementOptions secondOptions =
            Assert.IsType<SpeechAudioEnhancementOptions>(scope.SpeechAudioEnhancementService.LastRequest!.Options);
        Assert.Equal(ExecutionProviderKind.Cuda, secondOptions.PreferredExecutionProvider);
        Assert.True(secondOptions.RequirePreferredExecutionProvider);

        await scope.Workspace.RunTranscriptStageAsync(
            StageNames.Asr,
            new TranscriptRunOptions { EnableSpeakerDiarization = false },
            TestContext.Current.CancellationToken);

        Assert.Equal(2, scope.SpeechAudioEnhancementService.CallCount);
    }

    [Fact]
    public async Task SpeechAudioEnhancement_reruns_when_soft_fallback_selected_provider_differs_from_hard_pin()
    {
        string tempDirectory = CreateTempDirectory();
        string sourcePath = Path.Join(tempDirectory, "sample.mp4");
        await File.WriteAllBytesAsync(sourcePath, [1, 2, 3, 4], TestContext.Current.CancellationToken);

        var enhancementService = new FakeSpeechAudioEnhancementService
        {
            SelectedExecutionProvider = "cpu",
        };
        FakeServiceScope scope = CreateScope(
            tempDirectory,
            speechAudioEnhancementService: enhancementService,
            enableSpeechEnhancement: true);
        InferenceModelPreferences preferences = CreateSpeechEnhancementPin(ExecutionProviderKind.Cuda);
        TranscriptProjectState created = await scope.Service.CreateAsync(
            new CreateTranscriptProjectRequest(
                "Speech Enhancement Soft Fallback Test",
                sourcePath,
                EnableSpeakerDiarization: false,
                ModelPreferences: preferences),
            TestContext.Current.CancellationToken);

        Assert.Equal(1, enhancementService.CallCount);
        StageRunRecord firstRun = Assert.Single(
            created.StageRuns,
            run => run.StageName == StageNames.SpeechEnhancement && run.Status == StageRunStatus.Completed);
        Assert.Equal("cuda", firstRun.RuntimeInfo?.RequestedProvider);
        Assert.Equal("cpu", firstRun.RuntimeInfo?.SelectedProvider);

        await scope.Workspace.RunTranscriptStageAsync(
            StageNames.Asr,
            new TranscriptRunOptions
            {
                EnableSpeakerDiarization = false,
                ModelPreferences = preferences,
            },
            TestContext.Current.CancellationToken);

        Assert.Equal(2, enhancementService.CallCount);

        enhancementService.SelectedExecutionProvider = "cuda";
        await scope.Workspace.RunTranscriptStageAsync(
            StageNames.Asr,
            new TranscriptRunOptions
            {
                EnableSpeakerDiarization = false,
                ModelPreferences = preferences,
            },
            TestContext.Current.CancellationToken);
        Assert.Equal(3, enhancementService.CallCount);

        await scope.Workspace.RunTranscriptStageAsync(
            StageNames.Asr,
            new TranscriptRunOptions
            {
                EnableSpeakerDiarization = false,
                ModelPreferences = preferences,
            },
            TestContext.Current.CancellationToken);
        Assert.Equal(3, enhancementService.CallCount);
    }

    [Fact]
    public async Task SpeechAudioEnhancement_reuses_existing_artifact_for_soft_provider_fallback()
    {
        string tempDirectory = CreateTempDirectory();
        string sourcePath = Path.Join(tempDirectory, "sample.mp4");
        await File.WriteAllBytesAsync(sourcePath, [1, 2, 3, 4], TestContext.Current.CancellationToken);

        var enhancementService = new FakeSpeechAudioEnhancementService
        {
            SelectedExecutionProvider = "cpu",
        };
        FakeServiceScope scope = CreateScope(
            tempDirectory,
            speechAudioEnhancementService: enhancementService,
            enableSpeechEnhancement: true);
        var preferences = new InferenceModelPreferences(
            PreferredExecutionProviders: new Dictionary<RuntimeStage, ExecutionProviderKind>
            {
                [RuntimeStage.SpeechEnhancement] = ExecutionProviderKind.Cuda,
            });
        TranscriptProjectState created = await scope.Service.CreateAsync(
            new CreateTranscriptProjectRequest(
                "Speech Enhancement Soft Reuse Test",
                sourcePath,
                EnableSpeakerDiarization: false,
                ModelPreferences: preferences),
            TestContext.Current.CancellationToken);
        Assert.Equal(1, enhancementService.CallCount);
        StageRunRecord firstRun = Assert.Single(
            created.StageRuns,
            run => run.StageName == StageNames.SpeechEnhancement && run.Status == StageRunStatus.Completed);
        Assert.Equal("cuda", firstRun.RuntimeInfo?.RequestedProvider);
        Assert.Equal("cpu", firstRun.RuntimeInfo?.SelectedProvider);

        await scope.Workspace.RunTranscriptStageAsync(
            StageNames.Asr,
            new TranscriptRunOptions
            {
                EnableSpeakerDiarization = false,
                ModelPreferences = preferences,
            },
            TestContext.Current.CancellationToken);

        Assert.Equal(1, enhancementService.CallCount);
    }

    [Fact]
    public async Task SpeechAudioEnhancement_does_not_reuse_unknown_selection_for_hard_pin()
    {
        string tempDirectory = CreateTempDirectory();
        string sourcePath = Path.Join(tempDirectory, "sample.mp4");
        await File.WriteAllBytesAsync(sourcePath, [1, 2, 3, 4], TestContext.Current.CancellationToken);

        var enhancementService = new FakeSpeechAudioEnhancementService
        {
            Backend = SpeechAudioEnhancementBackend.DeepFilterNet,
        };
        FakeServiceScope scope = CreateScope(
            tempDirectory,
            speechAudioEnhancementService: enhancementService,
            enableSpeechEnhancement: true);
        InferenceModelPreferences preferences = CreateSpeechEnhancementPin(ExecutionProviderKind.Cuda);
        TranscriptProjectState created = await scope.Service.CreateAsync(
            new CreateTranscriptProjectRequest(
                "Speech Enhancement Unknown Selection Test",
                sourcePath,
                EnableSpeakerDiarization: false,
                ModelPreferences: preferences),
            TestContext.Current.CancellationToken);
        Assert.Equal(1, enhancementService.CallCount);
        StageRunRecord firstRun = Assert.Single(
            created.StageRuns,
            run => run.StageName == StageNames.SpeechEnhancement && run.Status == StageRunStatus.Completed);
        Assert.Equal("cuda", firstRun.RuntimeInfo?.RequestedProvider);
        Assert.Equal("unknown", firstRun.RuntimeInfo?.SelectedProvider);

        await scope.Workspace.RunTranscriptStageAsync(
            StageNames.Asr,
            new TranscriptRunOptions
            {
                EnableSpeakerDiarization = false,
                ModelPreferences = preferences,
            },
            TestContext.Current.CancellationToken);

        Assert.Equal(2, enhancementService.CallCount);
    }

    [Fact]
    public async Task SpeechAudioEnhancement_does_not_reuse_processed_audio_predating_accepted_enhancement_run()
    {
        string tempDirectory = CreateTempDirectory();
        string sourcePath = Path.Join(tempDirectory, "sample.mp4");
        await File.WriteAllBytesAsync(sourcePath, [1, 2, 3, 4], TestContext.Current.CancellationToken);

        var analyzer = new FakeAudioQualityAnalyzer
        {
            DefaultDefects = [AudioQualityDefectKind.Rumble],
        };
        var processingService = new FakeSpeechAudioProcessingService();
        FakeServiceScope scope = CreateScope(
            tempDirectory,
            audioQualityAnalyzer: analyzer,
            speechAudioProcessingService: processingService,
            enableSpeechEnhancement: true);
        await scope.Service.CreateAsync(
            new CreateTranscriptProjectRequest(
                "Speech Enhancement Lineage Test",
                sourcePath,
                EnableSpeakerDiarization: false),
            TestContext.Current.CancellationToken);
        Assert.Equal(1, scope.SpeechAudioEnhancementService.CallCount);
        int processingCallsAfterFirstRun = processingService.Requests.Count;
        Assert.True(processingCallsAfterFirstRun > 0);

        scope.SpeechAudioEnhancementService.SelectedExecutionProvider = "cuda";
        processingService.ThrowOnCallNumber = processingCallsAfterFirstRun + 1;
        InferenceModelPreferences preferences = CreateSpeechEnhancementPin(ExecutionProviderKind.Cuda);
        await scope.Workspace.RunTranscriptStageAsync(
            StageNames.Asr,
            new TranscriptRunOptions
            {
                EnableSpeakerDiarization = false,
                ModelPreferences = preferences,
            },
            TestContext.Current.CancellationToken);

        Assert.Equal(2, scope.SpeechAudioEnhancementService.CallCount);
        Assert.Equal(processingCallsAfterFirstRun + 1, processingService.Requests.Count);

        processingService.ThrowOnCallNumber = null;
        await scope.Workspace.RunTranscriptStageAsync(
            StageNames.Asr,
            new TranscriptRunOptions
            {
                EnableSpeakerDiarization = false,
                ModelPreferences = preferences,
            },
            TestContext.Current.CancellationToken);

        Assert.Equal(2, scope.SpeechAudioEnhancementService.CallCount);
        Assert.True(processingService.Requests.Count > processingCallsAfterFirstRun + 1);
    }

    private static InferenceModelPreferences CreateSpeechEnhancementPin(ExecutionProviderKind provider) =>
        new(
            PreferredExecutionProviders: new Dictionary<RuntimeStage, ExecutionProviderKind>
            {
                [RuntimeStage.SpeechEnhancement] = provider,
            },
            RequiredExecutionProviderStages: new HashSet<RuntimeStage>
            {
                RuntimeStage.SpeechEnhancement,
            });
}
