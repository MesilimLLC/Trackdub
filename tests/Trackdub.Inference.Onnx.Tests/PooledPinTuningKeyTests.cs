using Microsoft.ML.OnnxRuntime;
using Trackdub.Contracts;
using Trackdub.Contracts.Diagnostics;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.Tests;

[Collection(nameof(InferenceTuningStateCollection))]
public sealed class PooledPinTuningKeyTests : IDisposable
{
    public PooledPinTuningKeyTests() => InferenceTuning.Reset();

    public void Dispose() => InferenceTuning.Reset();

    [Fact]
    public async Task Pin_follows_the_session_selected_after_a_tuning_change()
    {
        using var pool = new InferenceSessionPool(maxSessions: 2, enableMemoryAdmission: false);
        int createCount = 0;
        byte[] model = BuildIdentityOnnxModel();
        var request = new OnnxExecutionSessionFactory.PooledSessionRequest
        {
            EngineFamily = "pin-tuning-test",
            Provider = ExecutionProviderKind.Cpu,
            CancellationToken = CancellationToken.None,
            Pool = pool,
            SessionFactory = (_, _) =>
            {
                createCount++;
                return new InferenceSession(model);
            },
        };

        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = true });
        using var pin = await OnnxExecutionSessionFactory.PinPooledSingleAsync(request, "pin_tuning.onnx");
        Assert.Equal(1, createCount);

        // The new arena setting selects a different pooled session for the same model.
        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = false });
        using (await pin.AcquireAsync(TestContext.Current.CancellationToken))
        {
        }

        Assert.Equal(2, createCount);

        // A third model forces an LRU eviction. K1 is unpinned now, so it goes and K2 stays resident.
        using (await OnnxExecutionSessionFactory.CreatePooledSingleAsync(
            request with { EngineFamily = "pin-tuning-other" },
            "pin_tuning_other.onnx"))
        {
        }

        Assert.Equal(3, createCount);
        using (await pin.AcquireAsync(TestContext.Current.CancellationToken))
        {
        }

        Assert.Equal(3, createCount);
    }

    private static byte[] BuildIdentityOnnxModel() =>
    [
        0x08, 0x07, 0x3A, 0x3A, 0x0A, 0x10, 0x0A, 0x01, 0x78, 0x12, 0x01, 0x79, 0x22, 0x08,
        0x49, 0x64, 0x65, 0x6E, 0x74, 0x69, 0x74, 0x79, 0x12, 0x04, 0x74, 0x65, 0x73, 0x74,
        0x5A, 0x0F, 0x0A, 0x01, 0x78, 0x12, 0x0A, 0x0A, 0x08, 0x08, 0x01, 0x12, 0x04, 0x0A,
        0x02, 0x08, 0x01, 0x62, 0x0F, 0x0A, 0x01, 0x79, 0x12, 0x0A, 0x0A, 0x08, 0x08, 0x01,
        0x12, 0x04, 0x0A, 0x02, 0x08, 0x01, 0x42, 0x04, 0x0A, 0x00, 0x10, 0x09,
    ];
}
