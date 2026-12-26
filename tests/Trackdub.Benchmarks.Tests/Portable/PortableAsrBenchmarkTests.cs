using System.Buffers.Binary;
using System.Security.Cryptography;
using Trackdub.Benchmarks.Portable;
using Trackdub.Contracts.Benchmarking;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;

namespace Trackdub.Benchmarks.Tests.Portable;

public sealed class PortableAsrBenchmarkTests : IDisposable
{
    private readonly string _tempDir;
    private readonly string _fixturePath;
    private readonly string _fixtureSha256;

    public PortableAsrBenchmarkTests()
    {
        _tempDir = Path.Join(Path.GetTempPath(), $"trackdub-portable-asr-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(_tempDir);
        _fixturePath = Path.Join(_tempDir, "test.wav");
        WriteSilentPcm16Wav(_fixturePath, sampleRate: 16000, durationSeconds: 1.0);
        _fixtureSha256 = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(_fixturePath))).ToLowerInvariant();
    }

    public void Dispose()
    {
        if (Directory.Exists(_tempDir))
        {
            try { Directory.Delete(_tempDir, recursive: true); }
            catch (IOException) { }
        }
    }

    [Fact]
    public void TryParse_RejectsInvalidProfileAndSha256()
    {
        using var err1 = new StringWriter();
        Assert.False(PortableAsrBenchmarkOptions.TryParse(
            [_fixturePath, "--output", _tempDir, "--model", "whisper-tiny", "--profile", "bogus"], err1, out _));

        using var err2 = new StringWriter();
        Assert.False(PortableAsrBenchmarkOptions.TryParse(
            [_fixturePath, "--output", _tempDir, "--model", "whisper-tiny", "--sha256", "not-a-sha"], err2, out _));
    }

    [Fact]
    public void TryParse_AcceptsSaveTranscriptAndOptInProviderFlags()
    {
        string txPath = Path.Join(_tempDir, "tx.txt");
        using var err = new StringWriter();
        Assert.True(PortableAsrBenchmarkOptions.TryParse(
            [_fixturePath, "--output", _tempDir, "--model", "whisper-medium", "--save-transcript", txPath, "--accept-trt-rtx-license", "--allow-native-cuda-windows"],
            err,
            out PortableAsrBenchmarkOptions? opts));
        Assert.NotNull(opts);
        Assert.Equal(txPath, opts.SaveTranscriptPath);
        Assert.True(opts.AcceptTrtRtxLicense);
        Assert.True(opts.AllowNativeCudaWindows);

        Assert.True(PortableAsrBenchmarkOptions.TryParse(
            [_fixturePath, "--output", _tempDir, "--model", "whisper-medium"],
            err,
            out PortableAsrBenchmarkOptions? defaultOpts));
        Assert.NotNull(defaultOpts);
        Assert.False(defaultOpts.AcceptTrtRtxLicense);
        Assert.False(defaultOpts.AllowNativeCudaWindows);
    }

    [Fact]
    public async Task RunAsync_SaveTranscript_WritesOperatorFileWithoutPollutingReport()
    {
        string txPath = Path.Join(_tempDir, "operator-tx.txt");
        var fakeEngine = new FakeAsrEngine("Cpu", "hello transcript world");
        var runner = new PortableAsrBenchmarkRunner(
            new FakeMonitorFactory(),
            (_, _) => (new NoopDisposable(), fakeEngine, new FakeSampler(), null, null));

        var options = new PortableAsrBenchmarkOptions
        {
            FixturePath = _fixturePath,
            OutputPath = Path.Join(_tempDir, "tx-report.json"),
            ModelAlias = "whisper-tiny",
            Provider = "cpu",
            Profile = "smoke",
            SaveTranscriptPath = txPath,
        };

        (PortableBenchmarkReport report, string reportPath, int exitCode) =
            await runner.RunAsync(options, TextWriter.Null, CancellationToken.None);

        Assert.Equal(0, exitCode);
        Assert.Equal("hello transcript world", await File.ReadAllTextAsync(txPath));
        string json = await File.ReadAllTextAsync(reportPath);
        Assert.DoesNotContain("hello transcript world", json, StringComparison.Ordinal);
        Assert.DoesNotContain(txPath, json, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(PortableBenchmarkOutcomes.Pass, report.Outcome);
        Assert.Equal("SelectedProviderOnly", report.HardwareRuntime.ExecutionVerificationLevel);
        Assert.False(string.IsNullOrWhiteSpace(report.HardwareRuntime.HostId));
        Assert.Equal("Cpu", report.HardwareRuntime.ExecutionDeviceKind);
    }

    [Theory]
    [InlineData("int8", "int8", "int8")]
    [InlineData(null, "unreported", null)]
    public async Task RunAsync_ReportsTheVariantThatRanWhenNoneWasRequested(
        string? engineVariant,
        string expectedVariant,
        string? expectedPrecision)
    {
        var fakeEngine = new FakeAsrEngine("Cpu", "hello variant", variant: engineVariant);
        var runner = new PortableAsrBenchmarkRunner(
            new FakeMonitorFactory(),
            (_, _) => (new NoopDisposable(), fakeEngine, new FakeSampler(), null, null));

        var options = new PortableAsrBenchmarkOptions
        {
            FixturePath = _fixturePath,
            OutputPath = Path.Join(_tempDir, "variant.json"),
            ModelAlias = "whisper-tiny",
            Provider = "cpu",
            Profile = "smoke",
        };

        (PortableBenchmarkReport report, _, _) =
            await runner.RunAsync(options, TextWriter.Null, CancellationToken.None);

        Assert.Equal(expectedVariant, report.ModelIdentity.Variant);
        Assert.Null(report.ModelIdentity.RequestedVariant);
        Assert.Equal(expectedPrecision, report.ModelIdentity.Precision);
        Assert.NotNull(report.FixtureIdentity.WorkloadSha256);
    }

    [Fact]
    public async Task RunAsync_HonorsExplicitHostIdAndRunId()
    {
        var fakeEngine = new FakeAsrEngine("Cpu", "hello id");
        var runner = new PortableAsrBenchmarkRunner(
            new FakeMonitorFactory(),
            (_, _) => (new NoopDisposable(), fakeEngine, new FakeSampler(), null, null));

        var options = new PortableAsrBenchmarkOptions
        {
            FixturePath = _fixturePath,
            OutputPath = Path.Join(_tempDir, "host-run-id.json"),
            ModelAlias = "whisper-tiny",
            Provider = "cpu",
            Profile = "smoke",
            HostId = "lab-node-01",
            RunId = "20261225T080000Z-lab-node-01",
        };

        (PortableBenchmarkReport report, _, int exitCode) =
            await runner.RunAsync(options, TextWriter.Null, CancellationToken.None);

        Assert.Equal(0, exitCode);
        Assert.Equal("lab-node-01", report.HardwareRuntime.HostId);
        Assert.Equal("20261225T080000Z-lab-node-01", report.HardwareRuntime.RunId);
    }

    [Fact]
    public async Task RunAsync_NonCpuPass_ReportsSelectedProviderOnlyCaveat()
    {
        var fakeEngine = new FakeAsrEngine("Cuda", "hello cuda world");
        var runner = new PortableAsrBenchmarkRunner(
            new FakeMonitorFactory(),
            (_, _) => (new NoopDisposable(), fakeEngine, new FakeSampler(), null, null));

        var options = new PortableAsrBenchmarkOptions
        {
            FixturePath = _fixturePath,
            OutputPath = Path.Join(_tempDir, "cuda-caveat.json"),
            ModelAlias = "whisper-tiny",
            Provider = "cuda",
            Profile = "smoke",
            ExpectedFixtureSha256 = _fixtureSha256,
        };

        (PortableBenchmarkReport report, _, int exitCode) =
            await runner.RunAsync(options, TextWriter.Null, CancellationToken.None);

        Assert.Equal(0, exitCode);
        Assert.Equal(PortableBenchmarkOutcomes.Pass, report.Outcome);
        Assert.Equal("SelectedProviderOnly", report.HardwareRuntime.ExecutionVerificationLevel);
        Assert.Contains(report.Caveats, c => c.Contains("SelectedProvider only", StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public async Task RunAsync_FixtureShaMismatch_FailsWithoutRunningInference()
    {
        bool invoked = false;
        var runner = new PortableAsrBenchmarkRunner(
            new FakeMonitorFactory(),
            (_, _) =>
            {
                invoked = true;
                throw new InvalidOperationException("Should not run inference on SHA mismatch.");
            });

        var options = new PortableAsrBenchmarkOptions
        {
            FixturePath = _fixturePath,
            OutputPath = Path.Join(_tempDir, "mismatch.json"),
            ModelAlias = "whisper-tiny",
            ExpectedFixtureSha256 = new string('0', 64),
        };

        (PortableBenchmarkReport report, string reportPath, int exitCode) =
            await runner.RunAsync(options, TextWriter.Null, CancellationToken.None);

        Assert.False(invoked);
        Assert.Equal(1, exitCode);
        Assert.Equal(PortableBenchmarkOutcomes.Failed, report.Outcome);
        Assert.Contains("SHA-256 mismatch", report.FailureReason, StringComparison.OrdinalIgnoreCase);
        Assert.True(File.Exists(reportPath));
    }

    [Fact]
    public async Task RunAsync_UnintendedFallback_RecordsFallbackAndReturnsExitCode2()
    {
        var fakeEngine = new FakeAsrEngine("Cpu", "hello world");
        var runner = new PortableAsrBenchmarkRunner(
            new FakeMonitorFactory(),
            (_, _) => (new NoopDisposable(), fakeEngine, new FakeSampler(), null, null));

        var options = new PortableAsrBenchmarkOptions
        {
            FixturePath = _fixturePath,
            OutputPath = Path.Join(_tempDir, "fallback.json"),
            ModelAlias = "whisper-tiny",
            Provider = "cuda",
            Profile = "smoke",
            ExpectedFixtureSha256 = _fixtureSha256,
        };

        (PortableBenchmarkReport report, _, int exitCode) =
            await runner.RunAsync(options, TextWriter.Null, CancellationToken.None);

        Assert.Equal(2, exitCode);
        Assert.Equal(PortableBenchmarkOutcomes.UnintendedFallback, report.Outcome);
        Assert.True(report.HardwareRuntime.FallbackOccurred);
        Assert.Equal("cuda", report.HardwareRuntime.RequestedProvider);
        Assert.Equal("Cpu", report.HardwareRuntime.ActualProvider);
    }

    [Fact]
    public async Task RunAsync_QuickProfile_LeavesP95NullAndComputesWerWhenReferenceProvided()
    {
        var fakeEngine = new FakeAsrEngine("Cpu", "the train leaves at noon");
        var runner = new PortableAsrBenchmarkRunner(
            new FakeMonitorFactory(peakBytes: 123_456_789),
            (_, _) => (new NoopDisposable(), fakeEngine, new FakeSampler(100_000_000), null, null));

        var options = new PortableAsrBenchmarkOptions
        {
            FixturePath = _fixturePath,
            OutputPath = Path.Join(_tempDir, "quick.json"),
            ModelAlias = "whisper-tiny",
            Provider = "cpu",
            Profile = "quick",
            ExpectedFixtureSha256 = _fixtureSha256,
            ReferenceTranscript = "the train leaves at noon",
        };

        (PortableBenchmarkReport report, _, int exitCode) =
            await runner.RunAsync(options, TextWriter.Null, CancellationToken.None);

        Assert.Equal(0, exitCode);
        Assert.Equal(PortableBenchmarkOutcomes.Pass, report.Outcome);
        Assert.Equal(3, report.Performance.Summary.WarmSampleCount);
        Assert.Null(report.Performance.Summary.P95Ms);
        Assert.NotNull(report.FixtureIdentity.DurationSeconds);
        Assert.True(report.FixtureIdentity.DurationSeconds > 0.9);
        Assert.NotNull(report.Performance.Summary.Rtf);
        Assert.NotNull(fakeEngine.LastRequest);
        SpeechRegion region = Assert.Single(fakeEngine.LastRequest.Regions);
        Assert.Equal(0.0, region.StartSeconds);
        Assert.True(region.EndSeconds > 0.9);
        Assert.Equal(123_456_789, report.Memory.PeakWorkingSetBytes);
        Assert.Equal(0.0, report.Quality.WordErrorRate);
        Assert.Equal(0.0, report.Quality.CharacterErrorRate);
    }

    [Fact]
    public async Task RunAsync_FullProfileWithoutReference_ComputesP95AndLeavesQualityNull()
    {
        var fakeEngine = new FakeAsrEngine("Cpu", "some transcript");
        var runner = new PortableAsrBenchmarkRunner(
            new FakeMonitorFactory(),
            (_, _) => (new NoopDisposable(), fakeEngine, new FakeSampler(), null, null));

        var options = new PortableAsrBenchmarkOptions
        {
            FixturePath = _fixturePath,
            OutputPath = Path.Join(_tempDir, "full.json"),
            ModelAlias = "whisper-tiny",
            Provider = "cpu",
            Profile = "full",
            ExpectedFixtureSha256 = _fixtureSha256,
        };

        (PortableBenchmarkReport report, _, int exitCode) =
            await runner.RunAsync(options, TextWriter.Null, CancellationToken.None);

        Assert.Equal(0, exitCode);
        Assert.Equal(10, report.Performance.Summary.WarmSampleCount);
        Assert.NotNull(report.Performance.Summary.P50Ms);
        Assert.NotNull(report.Performance.Summary.P95Ms);
        Assert.Null(report.Quality.WordErrorRate);
        Assert.Null(report.Quality.CharacterErrorRate);
    }

    [Fact]
    public async Task RunAsync_OomException_PreservesOomOutcomeInReport()
    {
        var fakeEngine = new FakeAsrEngine("Cpu", "", throwOnRun: new OutOfMemoryException("simulated OOM"));
        var runner = new PortableAsrBenchmarkRunner(
            new FakeMonitorFactory(),
            (_, _) => (new NoopDisposable(), fakeEngine, new FakeSampler(), null, null));

        var options = new PortableAsrBenchmarkOptions
        {
            FixturePath = _fixturePath,
            OutputPath = Path.Join(_tempDir, "oom.json"),
            ModelAlias = "whisper-tiny",
            Provider = "cpu",
            Profile = "smoke",
        };

        (PortableBenchmarkReport report, string reportPath, int exitCode) =
            await runner.RunAsync(options, TextWriter.Null, CancellationToken.None);

        Assert.Equal(1, exitCode);
        Assert.Equal(PortableBenchmarkOutcomes.Oom, report.Outcome);
        Assert.True(File.Exists(reportPath));
    }

    [Fact]
    public async Task RunAsync_NonAsrModel_ReportsUnsupported()
    {
        var runner = new PortableAsrBenchmarkRunner(new FakeMonitorFactory());
        var options = new PortableAsrBenchmarkOptions
        {
            FixturePath = _fixturePath,
            OutputPath = Path.Join(_tempDir, "non-asr.json"),
            ModelAlias = "silero-vad",
            Provider = "cpu",
            Profile = "smoke",
        };

        (PortableBenchmarkReport report, _, int exitCode) =
            await runner.RunAsync(options, TextWriter.Null, CancellationToken.None);

        Assert.Equal(1, exitCode);
        Assert.Equal(PortableBenchmarkOutcomes.Unsupported, report.Outcome);
    }

    [Fact]
    public void HeadlessHost_OnWindows_RegistersWindowsProcessGpuMemoryReader()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        using Trackdub.Composition.Headless.HeadlessDubbingHost host =
            Trackdub.Composition.Headless.HeadlessDubbingHost.Create(new Trackdub.Composition.Headless.HeadlessTrackdubOptions());
        IProcessGpuMemoryReader? reader = host.Services.GetService(typeof(IProcessGpuMemoryReader)) as IProcessGpuMemoryReader;
        Assert.NotNull(reader);
        Assert.Equal("WindowsProcessGpuMemoryReader", reader!.GetType().Name);
    }

    private static void WriteSilentPcm16Wav(string path, int sampleRate, double durationSeconds)
    {
        int sampleCount = (int)(sampleRate * durationSeconds);
        int dataBytes = sampleCount * 2;
        byte[] bytes = new byte[44 + dataBytes];
        "RIFF"u8.CopyTo(bytes.AsSpan(0, 4));
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(4, 4), (uint)(36 + dataBytes));
        "WAVE"u8.CopyTo(bytes.AsSpan(8, 4));
        "fmt "u8.CopyTo(bytes.AsSpan(12, 4));
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(16, 4), 16);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(20, 2), 1);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(22, 2), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(24, 4), (uint)sampleRate);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(28, 4), (uint)(sampleRate * 2));
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(32, 2), 2);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(34, 2), 16);
        "data"u8.CopyTo(bytes.AsSpan(36, 4));
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(40, 4), (uint)dataBytes);
        File.WriteAllBytes(path, bytes);
    }

    private sealed class NoopDisposable : IDisposable
    {
        public void Dispose() { }
    }

    private sealed class FakeSampler(long bytes = 50_000_000) : IWorkingSetSampler
    {
        public long CaptureWorkingSetBytes() => bytes;
    }

    private sealed class FakeMonitorFactory(long peakBytes = 80_000_000) : IWorkingSetPeakMonitorFactory
    {
        public IWorkingSetPeakMonitor Create(IWorkingSetSampler sampler, long? initialBytes, TimeSpan? interval = null) =>
            new FakeMonitor(peakBytes);

        private sealed class FakeMonitor(long peak) : IWorkingSetPeakMonitor
        {
            public string? UnavailableReason => null;
            public string? SamplingWarning => null;
            public long? Stop() => peak;
        }
    }

    private sealed class FakeAsrEngine(string selectedProvider, string text, Exception? throwOnRun = null, string? variant = null)
        : IAudioTranscriptionEngine, IStageRuntimeExecutionReporter
    {
        public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }
        public AudioTranscriptionRequest? LastRequest { get; private set; }

        public Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
            string normalizedAudioPath, IReadOnlyList<SpeechRegion> regions, CancellationToken cancellationToken) =>
            TranscribeAsync(new AudioTranscriptionRequest(normalizedAudioPath, regions), cancellationToken);

        public Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
            AudioTranscriptionRequest request, CancellationToken cancellationToken)
        {
            LastRequest = request;
            if (throwOnRun is not null)
            {
                throw throwOnRun;
            }

            LastExecutionSummary = new StageRuntimeExecutionSummary(
                request.Options?.PreferredExecutionProvider ?? "cpu",
                selectedProvider,
                "onnx-community/whisper-tiny",
                request.Options?.PreferredModelAlias ?? "whisper-tiny",
                variant);

            IReadOnlyList<RecognizedTranscriptSegment> segs = string.IsNullOrWhiteSpace(text)
                ? []
                : [new RecognizedTranscriptSegment(0, 0.0, 1.0, text, "en")];
            return Task.FromResult(segs);
        }
    }
}
