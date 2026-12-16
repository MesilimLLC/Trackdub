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
        using var pool = new InferenceSessionPool(maxSessions: 1, enableMemoryAdmission: false);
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

        // The pin now protects K2.
        SessionPoolKey k2 = Assert.IsType<SessionPoolKey>(pin.ResidencyKey);
        Assert.NotEqual(k1, k2);

        // One slot: creating K2 evicted the unpinned K1. A third model can then only be pooled by
        // evicting K2, the sole entry, which the pool refuses only when the handoff pinned K2.
        // There is a single eviction candidate, so no LRU timestamp tie can decide the outcome.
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
    public async Task Concurrent_acquisitions_after_a_tuning_change_leave_the_pin_on_the_current_key()
    {
        using var pool = new InferenceSessionPool(maxSessions: 1, enableMemoryAdmission: false);
        byte[] model = BuildIdentityOnnxModel();
        var request = new OnnxExecutionSessionFactory.PooledSessionRequest
        {
            EngineFamily = "pin-tuning-concurrent",
            Provider = ExecutionProviderKind.Cpu,
            CancellationToken = CancellationToken.None,
            Pool = pool,
            SessionFactory = (_, _) => new InferenceSession(model),
        };

        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = true });
        using var pin = await OnnxExecutionSessionFactory.PinPooledSingleAsync(request, "pin_concurrent.onnx");
        SessionPoolKey k1 = Assert.IsType<SessionPoolKey>(pin.ResidencyKey);

        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = false });
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(TestContext.Current.CancellationToken);
        timeout.CancelAfter(TimeSpan.FromSeconds(30));
        await Task.WhenAll(Enumerable.Range(0, 6).Select(async _ =>
        {
            await Task.Yield();
            using (await pin.AcquireAsync(timeout.Token))
            {
            }
        }));

        SessionPoolKey current = Assert.IsType<SessionPoolKey>(pin.ResidencyKey);
        Assert.NotEqual(k1, current);
        Assert.False(pool.TryPinExisting(k1, out _));
    }

    [Fact]
    public async Task Pin_releases_obsolete_residency_before_admitting_the_replacement()
    {
        // Each missing-file model reserves the 256 MB default, so a 384 MB host budget fits one
        // session but not two: the old pin must be released before the new key is admitted.
        using var pool = new InferenceSessionPool(maxSessions: 2, enableMemoryAdmission: true, hostMemoryBudgetMb: 384);
        byte[] model = BuildIdentityOnnxModel();
        var request = new OnnxExecutionSessionFactory.PooledSessionRequest
        {
            EngineFamily = "pin-tuning-budget",
            Provider = ExecutionProviderKind.Cpu,
            CancellationToken = CancellationToken.None,
            Pool = pool,
            SessionFactory = (_, _) => new InferenceSession(model),
        };

        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = true });
        using var pin = await OnnxExecutionSessionFactory.PinPooledSingleAsync(request, "pin_tuning_budget.onnx");
        SessionPoolKey k1 = Assert.IsType<SessionPoolKey>(pin.ResidencyKey);

        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = false });
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(TestContext.Current.CancellationToken);
        timeout.CancelAfter(TimeSpan.FromSeconds(20));
        using (await pin.AcquireAsync(timeout.Token))
        {
        }

        SessionPoolKey k2 = Assert.IsType<SessionPoolKey>(pin.ResidencyKey);
        Assert.NotEqual(k1, k2);
    }

    [Fact]
    public async Task Initial_pin_uses_the_key_of_the_latest_acquisition()
    {
        using var pool = new InferenceSessionPool(maxSessions: 1, enableMemoryAdmission: false);
        byte[] model = BuildIdentityOnnxModel();
        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = true });
        var occupantRequest = new OnnxExecutionSessionFactory.PooledSessionRequest
        {
            EngineFamily = "pin-tuning-occupant",
            Provider = ExecutionProviderKind.Cpu,
            CancellationToken = CancellationToken.None,
            Pool = pool,
            SessionFactory = (_, _) => new InferenceSession(model),
        };
        using var occupant = await OnnxExecutionSessionFactory.PinPooledSingleAsync(occupantRequest, "occupant.onnx");

        // The only slot is pinned, so every acquisition for the family under test is ephemeral
        // and the first pin attempt fails. The second create changes tuning (new key for the
        // following acquisition) and the third frees the slot.
        int createCount = 0;
        var request = new OnnxExecutionSessionFactory.PooledSessionRequest
        {
            EngineFamily = "pin-tuning-backoff",
            Provider = ExecutionProviderKind.Cpu,
            CancellationToken = CancellationToken.None,
            Pool = pool,
            SessionFactory = (_, _) =>
            {
                int n = Interlocked.Increment(ref createCount);
                if (n == 2)
                {
                    InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = false });
                }
                else if (n == 3)
                {
                    occupant.Dispose();
                }

                return new InferenceSession(model);
            },
        };

        using var pin = await OnnxExecutionSessionFactory.PinPooledSingleAsync(request, "backoff.onnx");

        SessionPoolKey pinned = Assert.IsType<SessionPoolKey>(pin.ResidencyKey);
        Assert.Contains("cpu-arena-disabled:true", pinned.OptionsFingerprint, StringComparison.Ordinal);
        Assert.True(pool.TryPinExisting(pinned, out SessionResidency? check));
        check!.Dispose();
        int created = createCount;
        using (await pin.AcquireAsync(TestContext.Current.CancellationToken))
        {
        }

        Assert.Equal(created, createCount);
    }

    [Fact]
    public async Task Fallback_pin_establishes_residency_once_the_pool_has_room()
    {
        using var pool = new InferenceSessionPool(maxSessions: 1, enableMemoryAdmission: false);
        byte[] model = BuildIdentityOnnxModel();
        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = true });
        var occupantRequest = new OnnxExecutionSessionFactory.PooledSessionRequest
        {
            EngineFamily = "pin-tuning-occupant2",
            Provider = ExecutionProviderKind.Cpu,
            CancellationToken = CancellationToken.None,
            Pool = pool,
            SessionFactory = (_, _) => new InferenceSession(model),
        };
        var occupant = await OnnxExecutionSessionFactory.PinPooledSingleAsync(occupantRequest, "occupant2.onnx");
        var request = occupantRequest with { EngineFamily = "pin-tuning-fallback" };

        using var pin = await OnnxExecutionSessionFactory.PinPooledSingleAsync(request, "fallback.onnx");
        Assert.Null(pin.ResidencyKey);

        occupant.Dispose();
        using (await pin.AcquireAsync(TestContext.Current.CancellationToken))
        {
        }

        SessionPoolKey key = Assert.IsType<SessionPoolKey>(pin.ResidencyKey);

        // The pooled session is now pinned, so another model cannot evict it from the only slot.
        using (await OnnxExecutionSessionFactory.CreatePooledSingleAsync(
            request with { EngineFamily = "pin-tuning-fallback-other" },
            "fallback_other.onnx"))
        {
        }

        Assert.True(pool.TryPinExisting(key, out SessionResidency? held));
        held!.Dispose();
    }

    [Fact]
    public async Task Pin_hands_off_on_the_first_acquisition_when_the_old_pin_fills_the_pool()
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

        // The only pool slot is pinned to K1. The K1 pin is released before K2 is admitted, so
        // K2 replaces K1 in the slot and is pinned by the same acquisition.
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

    private static byte[] BuildIdentityOnnxModel() =>
    [
        0x08, 0x07, 0x3A, 0x3A, 0x0A, 0x10, 0x0A, 0x01, 0x78, 0x12, 0x01, 0x79, 0x22, 0x08,
        0x49, 0x64, 0x65, 0x6E, 0x74, 0x69, 0x74, 0x79, 0x12, 0x04, 0x74, 0x65, 0x73, 0x74,
        0x5A, 0x0F, 0x0A, 0x01, 0x78, 0x12, 0x0A, 0x0A, 0x08, 0x08, 0x01, 0x12, 0x04, 0x0A,
        0x02, 0x08, 0x01, 0x62, 0x0F, 0x0A, 0x01, 0x79, 0x12, 0x0A, 0x0A, 0x08, 0x08, 0x01,
        0x12, 0x04, 0x0A, 0x02, 0x08, 0x01, 0x42, 0x04, 0x0A, 0x00, 0x10, 0x09,
    ];
}
