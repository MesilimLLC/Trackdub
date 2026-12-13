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
        SessionPoolKey k1 = Assert.IsType<SessionPoolKey>(pin.ResidencyKey);

        // The new arena setting selects a different pooled session for the same model.
        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = false });
        using (await pin.AcquireAsync(TestContext.Current.CancellationToken))
        {
        }

        Assert.Equal(2, createCount);

        // K1 stays pooled but the pin now protects K2.
        SessionPoolKey k2 = Assert.IsType<SessionPoolKey>(pin.ResidencyKey);
        Assert.NotEqual(k1, k2);

        // Touch K1 after K2 so K2 is the LRU entry. Only a pin on K2 keeps it from being the
        // victim when a third model forces an eviction.
        using (await pool.GetLeaseAsync(k1, _ => throw new InvalidOperationException("K1 must still be pooled"), TestContext.Current.CancellationToken))
        {
        }

        using (await OnnxExecutionSessionFactory.CreatePooledSingleAsync(
            request with { EngineFamily = "pin-tuning-other" },
            "pin_tuning_other.onnx"))
        {
        }

        Assert.Equal(3, createCount);
        Assert.False(pool.TryPinExisting(k1, out _));
        Assert.True(pool.TryPinExisting(k2, out SessionResidency? held));
        held!.Dispose();
    }

    [Fact]
    public async Task Pin_hands_off_to_the_new_key_when_the_old_pin_fills_the_pool()
    {
        using var pool = new InferenceSessionPool(maxSessions: 1, enableMemoryAdmission: false);
        int createCount = 0;
        byte[] model = BuildIdentityOnnxModel();
        var request = new OnnxExecutionSessionFactory.PooledSessionRequest
        {
            EngineFamily = "pin-tuning-full",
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
        using var pin = await OnnxExecutionSessionFactory.PinPooledSingleAsync(request, "pin_tuning_full.onnx");
        SessionPoolKey k1 = Assert.IsType<SessionPoolKey>(pin.ResidencyKey);

        // The only pool slot is pinned to K1, so the K2 session is ephemeral and cannot be pinned yet.
        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = false });
        using (await pin.AcquireAsync(TestContext.Current.CancellationToken))
        {
        }

        Assert.Null(pin.ResidencyKey);

        // K1 is released, so the next acquisition publishes K2 in its place and pins it.
        using (await pin.AcquireAsync(TestContext.Current.CancellationToken))
        {
        }

        SessionPoolKey k2 = Assert.IsType<SessionPoolKey>(pin.ResidencyKey);
        Assert.NotEqual(k1, k2);
        int created = createCount;
        using (await pin.AcquireAsync(TestContext.Current.CancellationToken))
        {
        }

        Assert.Equal(created, createCount);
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
