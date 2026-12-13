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

        // Explicit eviction ignores residency pins. Fill both slots while holding the
        // first filler lease to sweep every unpinned original entry regardless of LRU.
        using var firstFiller = await OnnxExecutionSessionFactory.CreatePooledSingleAsync(
            request with { EngineFamily = "first-filler" }, "first_filler.onnx");
        using var secondFiller = await OnnxExecutionSessionFactory.CreatePooledSingleAsync(
            request with { EngineFamily = "second-filler" }, "second_filler.onnx");
        Assert.True(secondFiller.PoolLease!.IsEphemeral);
        Assert.False(pool.TryPinExisting(k1, out _));
        using (await pool.GetLeaseAsync(k2, _ => throw new InvalidOperationException("K2 must still be pooled"), TestContext.Current.CancellationToken))
        {
        }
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

        // Releasing K1 before admission lets the first K2 acquisition take its slot.
        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = false });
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

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Initial_ephemeral_acquisition_pins_the_latest_key_when_space_opens(bool openDuringRetry)
    {
        using var pool = new InferenceSessionPool(maxSessions: 1, enableMemoryAdmission: false);
        CancellationToken ct = TestContext.Current.CancellationToken;
        byte[] model = BuildIdentityOnnxModel();
        var request = new OnnxExecutionSessionFactory.PooledSessionRequest
        {
            EngineFamily = "blocker",
            Provider = ExecutionProviderKind.Cpu,
            CancellationToken = ct,
            Pool = pool,
            SessionFactory = (_, _) => new InferenceSession(model),
        };
        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = true });
        using var blocker = await OnnxExecutionSessionFactory.PinPooledSingleAsync(request, "blocker.onnx");

        int creates = 0;
        using var pin = await OnnxExecutionSessionFactory.PinPooledSingleAsync(request with
        {
            EngineFamily = "retry",
            SessionFactory = (_, _) =>
            {
                if (++creates == 1)
                {
                    InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = false });
                }
                else if (creates == 2 && openDuringRetry)
                {
                    blocker.Dispose();
                }

                return new InferenceSession(model);
            },
        }, "retry.onnx");

        if (openDuringRetry)
        {
            Assert.Equal(2, creates);
            Assert.NotNull(pin.ResidencyKey);
        }
        else
        {
            Assert.Null(pin.ResidencyKey);
            using (var ephemeral = await pin.AcquireAsync(ct))
            {
                Assert.True(ephemeral.PoolLease!.IsEphemeral);
                Assert.Null(pin.ResidencyKey);
            }

            blocker.Dispose();
        }

        using var acquired = await pin.AcquireAsync(ct);
        Assert.NotNull(pin.ResidencyKey);
        Assert.Equal(acquired.ResolvedPoolKey, pin.ResidencyKey);
        Assert.False(acquired.PoolLease!.IsEphemeral);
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
