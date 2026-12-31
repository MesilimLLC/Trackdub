using Microsoft.Extensions.DependencyInjection;
using Trackdub.Inference.Audio;
using Trackdub.Inference.Ggml.AudioCpp;
using Trackdub.Inference.Ggml.SamAudio;
using Trackdub.Inference.Runtime.Routing;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Ggml.Vulkan;
using Trackdub.Inference.Onnx.Audio;
using Trackdub.Inference.Onnx.SamAudio;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Composition.Tests.Runtime;

/// <summary>
/// Which GPU the Vulkan separation lane opens, through the services the app registers. Only the native side and the list
/// of adapters are replaced. Vulkan lists the two identical cards in the opposite order to the device enumerator.
/// </summary>
public sealed class SamAudioVulkanDeviceRoutingTests : IDisposable
{
    private const string Card = "Radeon RX 7800 XT";

    private readonly string directory = Directory.CreateDirectory(Path.Join(Path.GetTempPath(), Guid.NewGuid().ToString("N"))).FullName;
    private readonly FakeHost host = new();
    private readonly ServiceProvider provider;

    public SamAudioVulkanDeviceRoutingTests()
    {
        ServiceCollection services = new();
        services.AddSingleton<IAudioCppVulkanHost>(host);
        services.AddSingleton<IDeviceEnumerator>(new TwoCards());
        services.AddTrackdub();
        provider = services.BuildServiceProvider(new ServiceProviderOptions { ValidateOnBuild = true, ValidateScopes = true });
    }

    public void Dispose()
    {
        provider.Dispose();
        Directory.Delete(directory, recursive: true);
    }

    [Theory]
    [InlineData(0, 1)]
    [InlineData(1, 0)]
    public async Task Separation_opens_the_planned_gpu(int planned, int vulkanDevice)
    {
        await SeparateAsync(planned);

        Assert.Equal([new VulkanDeviceChoice(vulkanDevice, Card)], host.Opened);
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(1, 1)]
    public async Task Separation_never_opens_a_gpu_that_failed_after_the_plan_was_made(int failed, int vulkanDevice)
    {
        BeginRun().MarkFailed(failed, "device lost");

        await SeparateAsync(planned: failed);

        Assert.Equal([new VulkanDeviceChoice(vulkanDevice, Card)], host.Opened);
    }

    [Fact]
    public async Task Separation_opens_nothing_and_says_why_when_every_gpu_is_excluded()
    {
        DeviceExclusionSet exclusions = BeginRun();
        exclusions.MarkMemoryExhausted(0);
        exclusions.MarkMemoryExhausted(1);

        InvalidOperationException error = await Assert.ThrowsAsync<InvalidOperationException>(() => SeparateAsync(planned: 0));

        Assert.Contains("excluded for this run", error.Message, StringComparison.Ordinal);
        Assert.Empty(host.Opened);
    }

    [Fact]
    public async Task The_smoke_test_never_opens_an_excluded_gpu()
    {
        BeginRun().MarkMemoryExhausted(0);

        await provider.GetRequiredService<IExecutionProviderSmokeTester>().SmokeTestAsync(
            new(RuntimeStage.Separation, "model", "sam-audio-vulkan", SamAudioVulkanStemSeparationEngine.EngineFamilyName, "default",
                ExecutionProviderKind.Vulkan, directory, Path.Join(directory, "model.gguf"))
            {
                DeviceIndex = 0,
            },
            TestContext.Current.CancellationToken);

        Assert.Equal([new VulkanDeviceChoice(0, Card)], host.Opened);
    }

    [Fact]
    public async Task This_machine_gives_both_lists_the_same_identifier_for_each_gpu()
    {
        VulkanDevice[] gpus =
            [.. VulkanDevices.Enumerate().Where(static gpu => gpu.Type is VulkanDeviceType.DiscreteGpu or VulkanDeviceType.IntegratedGpu)];
        DeviceEntry[] entries =
        [
            .. (await DeviceEnumeratorFactory.Create().GetDevicesAsync(TestContext.Current.CancellationToken))
                .Where(static entry => entry.Kind is DeviceKind.DiscreteGpu or DeviceKind.IntegratedGpu),
        ];
        // A driver that reports neither identifier gives nothing to compare.
        VulkanDevice[] identified = [.. gpus.Where(static gpu => gpu.Luid is not null || gpu.PciAddress is not null)];
        Assert.SkipWhen(identified.Length == 0 || entries.Length == 0, "Needs a GPU that both Vulkan and the device enumerator list.");

        Assert.All(identified, gpu => Assert.Contains(entries, entry =>
            (gpu.Luid is not null && gpu.Luid == entry.AdapterLuid) || (gpu.PciAddress is not null && gpu.PciAddress == entry.PciAddress)));
    }

    private DeviceExclusionSet BeginRun() => provider.GetRequiredService<IPipelineDeviceExclusionProvider>().BeginRun();

    private async Task SeparateAsync(int planned)
    {
        string source = Path.Join(directory, "source.wav");
        await File.WriteAllBytesAsync(
            source, WaveAudioWriter.EncodePcm16([new float[4800]], SamAudioModelConstants.SampleRate), TestContext.Current.CancellationToken);
        StageRuntimePlan plan = new()
        {
            Stage = RuntimeStage.Separation,
            Status = StageRuntimePlanStatus.Ready,
            EngineFamily = SamAudioVulkanStemSeparationEngine.EngineFamilyName,
            ExecutionProvider = ExecutionProviderKind.Vulkan,
            ModelEntryPath = Path.Join(directory, "model.gguf"),
            DeviceIndex = planned,
        };

        using IServiceScope scope = provider.CreateScope();
        SamAudioVulkanStemSeparationEngine engine = scope.ServiceProvider.GetServices<IStemSeparationEngineAdapter>()
            .OfType<SamAudioVulkanStemSeparationEngine>().Single();
        await engine.SeparateAsync(
            new StemSeparationRequest(source, Path.Join(directory, "vocals.wav"), Path.Join(directory, "ambiance.wav")),
            plan, null, TestContext.Current.CancellationToken);
    }

    private sealed class TwoCards : IDeviceEnumerator
    {
        private static readonly IReadOnlyList<DeviceEntry> Entries = [Entry(0, luid: 100), Entry(1, luid: 200)];

        public Task<IReadOnlyList<DeviceEntry>> GetDevicesAsync(CancellationToken cancellationToken = default) => Task.FromResult(Entries);

        public Task<IReadOnlyList<DeviceEntry>> ReEnumerateAsync(CancellationToken cancellationToken = default) => Task.FromResult(Entries);

        private static DeviceEntry Entry(int index, long luid) =>
            new(DeviceKind.DiscreteGpu, index, "AMD " + Card, "AMD", 16384, 0, [ExecutionProviderKind.Vulkan], luid);
    }

    private sealed class FakeHost : IAudioCppVulkanHost
    {
        public List<VulkanDeviceChoice> Opened { get; } = [];

        public IReadOnlyList<VulkanDevice> Devices() =>
        [
            new(Card, VulkanDeviceType.DiscreteGpu, 0x1002, Luid: 200),
            new(Card, VulkanDeviceType.DiscreteGpu, 0x1002, Luid: 100),
        ];

        public ISamAudioCppSession Open(string modelPath, VulkanDeviceChoice device)
        {
            Opened.Add(device);
            return new Session();
        }
    }

    private sealed class Session : ISamAudioCppSession
    {
        public string DeviceDescription => Card;

        public string LibraryVersion => "test";

        public SamAudioCppStems Separate(float[] samples, SamAudioCppSettings settings) => new(samples, samples);

        public void Dispose()
        {
        }
    }
}
