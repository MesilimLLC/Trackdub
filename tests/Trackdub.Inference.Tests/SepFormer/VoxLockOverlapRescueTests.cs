using System.Security.Cryptography;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Audio;
using Trackdub.Inference.Onnx.Audio;
using Trackdub.Inference.Onnx.OverlapRescue;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests.SepFormer;

public sealed class VoxLockOverlapRescueTests
{
    [Fact]
    public void ReflectPaddingMatchesCenteredStft()
    {
        float[] source = Enumerable.Range(0, 300).Select(static i => (float)i).ToArray();
        float[] padded = VoxLockOnnxIsolation.ReflectPad(source);
        Assert.Equal(812, padded.Length);
        Assert.Equal(256f, padded[0]);
        Assert.Equal(1f, padded[255]);
        Assert.Equal(0f, padded[256]);
        Assert.Equal(299f, padded[555]);
        Assert.Equal(298f, padded[556]);
        Assert.Equal(43f, padded[^1]);
    }

    [Fact]
    public void EnrollmentSelectsLoudestIndependentThreeSeconds()
    {
        float[] samples = new float[64000];
        samples.AsSpan(16000).Fill(0.125f);
        float[] selected = Assert.IsType<float[]>(VoxLockEnrollment.Select(samples));
        Assert.Equal(48000, selected.Length);
        Assert.All(selected, value => Assert.Equal(0.125f, value));
        Assert.Null(VoxLockEnrollment.Select(new float[48000]));
        Assert.Null(VoxLockEnrollment.Select(new float[47999]));
    }

    [Fact]
    public async Task EnrollmentRefusesUnpinnedOrModifiedAudio()
    {
        string file = Path.Join(Path.GetTempPath(), $"voxlock-enrollment-{Guid.NewGuid():N}.wav");
        try
        {
            await WaveAudioWriter.WriteMonoPcm16Async(file,
                Enumerable.Repeat(0.1f, 48000).ToArray(), 16000, TestContext.Current.CancellationToken);
            var target = new OverlapRescueTarget(Guid.NewGuid(), EnrollmentAudioPath: file);
            Assert.Null((await VoxLockEnrollment.ReadAsync(target, TestContext.Current.CancellationToken)).Samples);
            target = target with { EnrollmentAudioSha256 = new string('0', 64) };
            Assert.Null((await VoxLockEnrollment.ReadAsync(target, TestContext.Current.CancellationToken)).Samples);
            target = target with { EnrollmentAudioSha256 = Convert.ToHexString(SHA256.HashData(await File.ReadAllBytesAsync(file, TestContext.Current.CancellationToken))) };
            Assert.Equal(48000, (await VoxLockEnrollment.ReadAsync(target, TestContext.Current.CancellationToken)).Samples!.Length);
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Fact]
    public async Task AdapterRejectsBlindOrUnqualifiedProviderBeforeLoadingModel()
    {
        var request = new OverlapRescueRequest("input.wav", "a.wav", "b.wav", 0, 4);
        var plan = new StageRuntimePlan
        {
            Stage = RuntimeStage.OverlapRescue,
            Status = StageRuntimePlanStatus.Ready,
            EngineFamily = VoxLockOverlapRescueEngine.EngineFamilyName,
            ModelEntryPath = "chunk_int8.onnx",
            ExecutionProvider = ExecutionProviderKind.Cpu
        };
        var engine = new VoxLockOverlapRescueEngine();
        await Assert.ThrowsAsync<NotSupportedException>(() => engine.RescueAsync(request, plan, null, CancellationToken.None));
        await Assert.ThrowsAsync<NotSupportedException>(() => engine.RescueAsync(request,
            plan with { ExecutionProvider = ExecutionProviderKind.Cuda }, null, CancellationToken.None));
    }

    [Theory]
    [InlineData("int8", "chunk_int8.onnx")]
    [InlineData("fp32", "chunk.onnx")]
    public async Task RealFiveSourceVoxLock_MatchesEachIndependentPythonTarget(string precision, string entry)
    {
        string? modelFolder = Environment.GetEnvironmentVariable("TRACKDUB_TEST_VOXLOCK_ONNX");
        string? fixtureFolder = Environment.GetEnvironmentVariable("TRACKDUB_TEST_VOXLOCK_" + precision.ToUpperInvariant() + "_FIXTURE");
        Assert.SkipUnless(Directory.Exists(modelFolder) && Directory.Exists(fixtureFolder)
            && File.Exists(Path.Join(modelFolder!, entry)), "Opt-in pinned model and PCM16 parity corpus required.");
        string folder = Path.Join(Path.GetTempPath(), $"voxlock-native-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        try
        {
            string[] paths = Enumerable.Range(0, 5).Select(i => Path.Join(folder, $"out-{i}.wav")).ToArray();
            OverlapRescueSourceRequest[] sources = new OverlapRescueSourceRequest[5];
            for (int index = 0; index < sources.Length; index++)
            {
                string enrollment = Path.Join(fixtureFolder, $"enroll-{index}.wav");
                string sha = Convert.ToHexString(SHA256.HashData(await File.ReadAllBytesAsync(enrollment, TestContext.Current.CancellationToken)));
                sources[index] = new(index, paths[index], new OverlapRescueTarget(Guid.NewGuid(), EnrollmentAudioPath: enrollment)
                {
                    EnrollmentAudioSha256 = sha
                });
            }

            var request = new OverlapRescueRequest(Path.Join(fixtureFolder, "mixture.wav"), paths[0], paths[1], 0, 4)
            {
                Sources = sources
            };
            var plan = new StageRuntimePlan
            {
                Stage = RuntimeStage.OverlapRescue,
                Status = StageRuntimePlanStatus.Ready,
                EngineFamily = VoxLockOverlapRescueEngine.EngineFamilyName,
                ModelEntryPath = Path.Join(modelFolder, entry),
                ExecutionProvider = ExecutionProviderKind.Cpu
            };
            var engine = new VoxLockOverlapRescueEngine();
            var stopwatch = System.Diagnostics.Stopwatch.StartNew();
            OverlapRescueResult result = await engine.RescueAsync(request, plan, null, TestContext.Current.CancellationToken);
            stopwatch.Stop();
            Assert.Equal("cpu", engine.LastExecutionSummary!.SelectedProvider, ignoreCase: true);
            Assert.Equal(5, result.CandidateOutcomes!.Count);
            Assert.All(result.CandidateOutcomes, outcome => Assert.Equal(OverlapRescueCandidateStatus.Completed, outcome.Status));
            var errors = new List<double>(paths.Length);
            var qualityDeltas = new List<double>(paths.Length);
            for (int index = 0; index < paths.Length; index++)
            {
                using IAudioSamples actual = await WaveAudioReader.ReadMonoPcm16Async(paths[index], TestContext.Current.CancellationToken);
                using IAudioSamples expected = await WaveAudioReader.ReadMonoPcm16Async(
                    Path.Join(fixtureFolder, $"expected-{index}.wav"), TestContext.Current.CancellationToken);
                Assert.Equal(expected.SampleFrameCount, actual.SampleFrameCount);
                Assert.Equal(64000, actual.SampleFrameCount);
                var a = new float[checked((int)actual.SampleFrameCount)];
                var e = new float[a.Length];
                actual.ReadMonoSamples(0, a);
                expected.ReadMonoSamples(0, e);
                double squaredError = a.Zip(e).Sum(pair => Math.Pow(pair.First - pair.Second, 2));
                double energy = e.Sum(value => (double)value * value);
                Assert.True(energy > 0.01, "Parity reference must contain speech.");
                double relativeRmse = Math.Sqrt(squaredError / energy);
                errors.Add(relativeRmse);
                using IAudioSamples reference = await WaveAudioReader.ReadMonoPcm16Async(
                    Path.Join(fixtureFolder, $"ref-{index}.wav"), TestContext.Current.CancellationToken);
                var clean = new float[a.Length];
                Assert.Equal(actual.SampleFrameCount, reference.SampleFrameCount);
                reference.ReadMonoSamples(0, clean);
                qualityDeltas.Add(SiSdr(a, clean) - SiSdr(e, clean));
            }

            string? evidenceRoot = Environment.GetEnvironmentVariable("TRACKDUB_TEST_VOXLOCK_EVIDENCE_DIR");
            if (!string.IsNullOrWhiteSpace(evidenceRoot))
            {
                string evidence = Path.Join(evidenceRoot, $"{precision}-{Guid.NewGuid():N}");
                Directory.CreateDirectory(evidence);
                for (int index = 0; index < paths.Length; index++)
                {
                    File.Copy(paths[index], Path.Join(evidence, $"out-{index}.wav"));
                }

                await File.WriteAllTextAsync(Path.Join(evidence, "parity.json"),
                    System.Text.Json.JsonSerializer.Serialize(new { precision, elapsedSeconds = stopwatch.Elapsed.TotalSeconds, relativeRmse = errors, siSdrDeltaDb = qualityDeltas }),
                    TestContext.Current.CancellationToken);
            }

            // INT8 kernels may differ across CPU execution environments. Require both
            // bounded waveform difference and near-identical separation quality.
            Assert.All(errors, error => Assert.InRange(error, 0, precision == "int8" ? 0.02 : 0.0005));
            Assert.All(qualityDeltas, delta => Assert.InRange(Math.Abs(delta), 0, 0.05));
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }
    [Fact]
    public async Task RealVoxLock_SkipsUnpinnedEnrollmentWithoutInventingASecondTarget()
    {
        string? modelFolder = Environment.GetEnvironmentVariable("TRACKDUB_TEST_VOXLOCK_ONNX");
        string? fixtures = Environment.GetEnvironmentVariable("TRACKDUB_TEST_VOXLOCK_INT8_FIXTURE");
        Assert.SkipUnless(Directory.Exists(modelFolder) && Directory.Exists(fixtures),
            "Opt-in pinned model and PCM16 parity corpus required.");
        string folder = Path.Join(Path.GetTempPath(), $"voxlock-native-missing-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        try
        {
            string enrolled = Path.Join(fixtures, "enroll-0.wav");
            string digest = Convert.ToHexString(SHA256.HashData(await File.ReadAllBytesAsync(enrolled, TestContext.Current.CancellationToken)));
            string output0 = Path.Join(folder, "out-0.wav");
            string output1 = Path.Join(folder, "out-1.wav");
            var request = new OverlapRescueRequest(Path.Join(fixtures, "mixture.wav"), output0, output1, 0, 4)
            {
                Sources =
                [
                    new(0, output0, new OverlapRescueTarget(Guid.NewGuid(), EnrollmentAudioPath: enrolled) { EnrollmentAudioSha256 = digest }),
                    new(1, output1, new OverlapRescueTarget(Guid.NewGuid()))
                ]
            };
            var plan = new StageRuntimePlan
            {
                Stage = RuntimeStage.OverlapRescue,
                Status = StageRuntimePlanStatus.Ready,
                EngineFamily = VoxLockOverlapRescueEngine.EngineFamilyName,
                ModelEntryPath = Path.Join(modelFolder, "chunk_int8.onnx"),
                ExecutionProvider = ExecutionProviderKind.Cpu
            };
            OverlapRescueResult result = await new VoxLockOverlapRescueEngine()
                .RescueAsync(request, plan, null, TestContext.Current.CancellationToken);
            Assert.Equal(OverlapRescueCandidateStatus.Completed, result.CandidateOutcomes![0].Status);
            Assert.Equal(OverlapRescueCandidateStatus.Skipped, result.CandidateOutcomes[1].Status);
            Assert.Contains("enrollment", result.CandidateOutcomes[1].Reason, StringComparison.OrdinalIgnoreCase);
            Assert.True(File.Exists(output0));
            Assert.False(File.Exists(output1));
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static double SiSdr(float[] estimate, float[] reference)
    {
        double eMean = estimate.Average(static x => (double)x);
        double rMean = reference.Average(static x => (double)x);
        double dot = 0, energy = 0;
        for (int i = 0; i < estimate.Length; i++)
        {
            double target = reference[i] - rMean;
            dot += (estimate[i] - eMean) * target;
            energy += target * target;
        }

        Assert.True(energy > 1e-8, "Controlled target must be non-silent.");
        double scale = dot / energy;
        double projected = 0, residual = 0;
        for (int i = 0; i < estimate.Length; i++)
        {
            double target = (reference[i] - rMean) * scale;
            double difference = estimate[i] - eMean - target;
            projected += target * target;
            residual += difference * difference;
        }

        return 10 * Math.Log10(Math.Max(projected, 1e-12) / Math.Max(residual, 1e-12));
    }
}
