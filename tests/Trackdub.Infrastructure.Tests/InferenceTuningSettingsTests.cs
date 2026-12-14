using Trackdub.Contracts;
using Trackdub.Contracts.Diagnostics;
using Trackdub.Infrastructure.Settings;

namespace Trackdub.Infrastructure.Tests;

public sealed class InferenceTuningSettingsTests
{
    [Fact]
    public async Task Saved_inference_tuning_round_trips_and_is_published_to_consumers()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), "Trackdub.Infrastructure.Tests", Guid.NewGuid().ToString("N"));
        var service = new JsonStudioSettingsService(new TrackdubStoragePaths(tempRoot));
        StudioSettings settings = StudioSettings.Default with
        {
            WarmEnginesAfterModelInstall = false,
            UseEcoQos = true,
            CpuInferenceMaxConcurrency = 4,
            EnableCpuMemoryArena = false,
            EnableTensorRtRtxCudaGraphs = true,
        };

        try
        {
            await service.SaveAsync(settings, TestContext.Current.CancellationToken);
            StudioSettings loaded = await service.LoadAsync(TestContext.Current.CancellationToken);

            Assert.Equal(InferenceTuningValues.From(settings), InferenceTuningValues.From(loaded));
            Assert.Equal(InferenceTuningValues.From(loaded), InferenceTuning.Current);
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }

            InferenceTuning.Reset();
        }
    }
}
