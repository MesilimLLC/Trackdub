using Microsoft.ML.OnnxRuntime;

namespace Trackdub.Inference.Onnx.Pool;

/// <summary>
/// Resolves an OS page-locked (<c>cudaMallocHost</c> / <c>HOST_ACCESSIBLE</c>) host allocator
/// for a device-backed <see cref="InferenceSession"/>, so <see cref="OrtEnv.CopyTensors"/>
/// can DMA directly without staging through a hidden driver pinned buffer. Returns
/// <see langword="null"/> on CPU, DirectML, or test sessions without a pinned host allocator.
/// </summary>
internal static class PinnedHostAllocatorResolver
{
    public static OrtAllocator? TryResolve(InferenceSession session)
    {
        ArgumentNullException.ThrowIfNull(session);

        try
        {
            OrtMemoryInfo? deviceInfo = FindDeviceMemoryInfo(session);
            if (deviceInfo is null)
            {
                return null;
            }

            OrtEnv env = OrtEnv.Instance();
            OrtAllocator? epAllocator = TryResolveFromEpDevices(env, deviceInfo);
            if (epAllocator is not null && !epAllocator.IsInvalid)
            {
                return epAllocator;
            }

            if (string.Equals(deviceInfo.Name, "Cuda", StringComparison.OrdinalIgnoreCase))
            {
                return TryResolveCudaPinned(env, deviceInfo.Id);
            }

            return null;
        }
        catch (Exception ex) when (ex is OnnxRuntimeException or NotSupportedException or EntryPointNotFoundException)
        {
            return null;
        }
    }

    private static OrtMemoryInfo? FindDeviceMemoryInfo(InferenceSession session)
    {
        foreach (OrtMemoryInfo info in session.GetMemoryInfosForInputs())
        {
            if (IsDeviceMemory(info))
            {
                return info;
            }
        }

        foreach (OrtMemoryInfo info in session.GetMemoryInfosForOutputs())
        {
            if (IsDeviceMemory(info))
            {
                return info;
            }
        }

        return null;
    }

    private static bool IsDeviceMemory(OrtMemoryInfo info) =>
        !info.Equals(OrtMemoryInfo.DefaultInstance) &&
        !string.Equals(info.Name, "Cpu", StringComparison.OrdinalIgnoreCase);

    private static OrtAllocator? TryResolveFromEpDevices(OrtEnv env, OrtMemoryInfo deviceInfo)
    {
        foreach (OrtEpDevice epDevice in env.GetEpDevices())
        {
            OrtMemoryInfo? defaultMem = epDevice.GetMemoryInfo(OrtDeviceMemoryType.DEFAULT);
            if (defaultMem is null || defaultMem.IsInvalid)
            {
                continue;
            }

            if (!string.Equals(defaultMem.Name, deviceInfo.Name, StringComparison.Ordinal) ||
                defaultMem.Id != deviceInfo.Id)
            {
                continue;
            }

            OrtMemoryInfo? hostAccessible = epDevice.GetMemoryInfo(OrtDeviceMemoryType.HOST_ACCESSIBLE);
            if (hostAccessible is null || hostAccessible.IsInvalid)
            {
                continue;
            }

            OrtAllocator? shared = env.GetSharedAllocator(hostAccessible);
            if (shared is not null && !shared.IsInvalid)
            {
                return shared;
            }

            OrtAllocator? created = env.CreateSharedAllocator(
                epDevice,
                OrtDeviceMemoryType.HOST_ACCESSIBLE,
                OrtAllocatorType.DeviceAllocator,
                new Dictionary<string, string>(StringComparer.Ordinal));
            if (created is not null && !created.IsInvalid)
            {
                return created;
            }
        }

        return null;
    }

    private static readonly object CudaPinnedRegistrationLock = new();

    private static OrtAllocator? TryResolveCudaPinned(OrtEnv env, int deviceId)
    {
        using var cudaPinned = new OrtMemoryInfo(
            OrtMemoryInfo.allocatorCUDA_PINNED,
            OrtAllocatorType.DeviceAllocator,
            deviceId,
            OrtMemType.CpuOutput);
        OrtAllocator? allocator = env.GetSharedAllocator(cudaPinned);
        if (allocator is not null && !allocator.IsInvalid)
        {
            return allocator;
        }

        // Sessions created through the classic AppendExecutionProvider_CUDA path never surface in
        // GetEpDevices, so the EP-device walk above cannot see them — and nothing ever registers a
        // pinned allocator in the environment on their behalf (a CUDA session's pinned allocator is
        // per-session). GetSharedAllocator is a pure lookup, so without this creation step the
        // fallback always misses and every native CUDA session silently loses pinned staging. The
        // environment-owned registration lives for the process lifetime and is shared by later
        // sessions; callers must not dispose it. Lookup-then-create is serialized because the
        // OrtEnv registration is process-global: an unlucky loser of a first-use race must still
        // observe the winner's allocator instead of failing the registration and disabling pinned
        // staging for its session.
        lock (CudaPinnedRegistrationLock)
        {
            allocator = env.GetSharedAllocator(cudaPinned);
            if (allocator is not null && !allocator.IsInvalid)
            {
                return allocator;
            }

            using var arenaCfg = new OrtArenaCfg(0, -1, -1, -1);
            env.CreateAndRegisterAllocator(
                "CUDAExecutionProvider",
                cudaPinned,
                arenaCfg,
                new Dictionary<string, string>(StringComparer.Ordinal));

            allocator = env.GetSharedAllocator(cudaPinned);
            return allocator is not null && !allocator.IsInvalid ? allocator : null;
        }
    }
}
