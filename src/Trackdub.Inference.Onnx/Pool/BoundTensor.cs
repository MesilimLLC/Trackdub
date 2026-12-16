using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Trackdub.Inference.Onnx.Pool;

/// <summary>
/// A device-resident input tensor for providers whose sessions report device memory
/// (TensorRT-RTX / CUDA). <c>SynchronizeBoundInputs</c> is a no-op for host-bound OrtValues
/// on TRT-RTX, so inputs are staged in <see cref="Host"/> (OS page-locked when a pinned host
/// allocator is available, otherwise a managed array), then copied host-to-device with
/// <see cref="OrtEnv.CopyTensors"/> into <see cref="Device"/>, the OrtValue actually bound to
/// the session. The device allocation address is fixed for the object's lifetime, which is
/// the CUDA-graph replay precondition.
/// </summary>
internal sealed class DeviceBoundTensor<T> : IDisposable
    where T : unmanaged
{
    private readonly T[]? backing;

    public DeviceBoundTensor(OrtAllocator allocator, long[] shape, OrtAllocator? pinnedHostAllocator = null)
        : this(allocator, shape, checked((int)shape.Aggregate(1L, static (a, d) => a * d)), pinnedHostAllocator)
    {
    }

    public DeviceBoundTensor(OrtAllocator allocator, long[] shape, int count, OrtAllocator? pinnedHostAllocator = null)
    {
        Length = count;
        if (pinnedHostAllocator is not null && !pinnedHostAllocator.IsInvalid)
        {
            Host = OrtValue.CreateAllocatedTensorValue(pinnedHostAllocator, ElementType, shape);
            IsPageLockedHost = true;

            // Native allocator memory is uninitialized, unlike the managed array below: zero it
            // so a fresh tensor behaves the same on either path even if it is uploaded before
            // the first write (a streaming cache length, for example).
            Host.GetTensorMutableDataAsSpan<T>().Clear();
        }
        else
        {
            backing = new T[count];
            Host = OrtValue.CreateTensorValueFromMemory(backing, shape);
            IsPageLockedHost = false;
        }

        try
        {
            Device = OrtValue.CreateAllocatedTensorValue(allocator, ElementType, shape);
        }
        catch
        {
            Host.Dispose();
            throw;
        }
    }

    public static TensorElementType ElementType =>
        typeof(T) == typeof(float) ? TensorElementType.Float
        : typeof(T) == typeof(Half) ? TensorElementType.Float16
        : typeof(T) == typeof(int) ? TensorElementType.Int32
        : typeof(T) == typeof(long) ? TensorElementType.Int64
        : throw new NotSupportedException(typeof(T).Name);

    /// <summary>True when <see cref="Host"/> is backed by an OS page-locked allocator.</summary>
    public bool IsPageLockedHost { get; }

    /// <summary>Number of elements in the tensor.</summary>
    public int Length { get; }

    /// <summary>
    /// Host staging storage when allocated as a managed array; throws if <see cref="IsPageLockedHost"/>
    /// is true (use <see cref="Span"/> instead).
    /// </summary>
    public T[] Backing => backing
        ?? throw new InvalidOperationException("Page-locked DeviceBoundTensor has no managed Backing array; use Span.");

    /// <summary>Writable view over the host staging buffer (managed or OS page-locked).</summary>
    public Span<T> Span => backing is not null ? backing.AsSpan() : Host.GetTensorMutableDataAsSpan<T>();

    /// <summary>Zeroes the host staging buffer.</summary>
    public void Clear() => Span.Clear();

    /// <summary>Copies <paramref name="source"/> into the host staging buffer.</summary>
    public void CopyFrom(ReadOnlySpan<T> source) => source.CopyTo(Span);

    /// <summary>Host view of the staging buffer, the source of each H2D copy.</summary>
    public OrtValue Host { get; }

    /// <summary>Device-resident OrtValue bound to the session.</summary>
    public OrtValue Device { get; }

    public void Dispose()
    {
        Host.Dispose();
        Device.Dispose();
    }
}

/// <summary>
/// A host-backed input/output tensor whose <see cref="OrtValue"/> wraps one fixed managed array for
/// the object's lifetime, so an <see cref="OrtIoBinding"/> sees the same addresses on every run.
/// CUDA graph replay requires exactly this: callers update <see cref="Backing"/> contents between
/// runs instead of creating fresh OrtValues.
/// </summary>
internal sealed class BoundTensor<T> : IDisposable
    where T : unmanaged
{
    public BoundTensor(long[] shape)
        : this(shape, checked((int)shape.Aggregate(1L, static (a, d) => a * d)))
    {
    }

    public BoundTensor(long[] shape, int count)
    {
        Backing = new T[count];
        Value = OrtValue.CreateTensorValueFromMemory(Backing, shape);
    }

    /// <summary>The managed storage the bound <see cref="OrtValue"/> reads on each run.</summary>
    public T[] Backing { get; }

    public OrtValue Value { get; }

    public void CopyFrom(ReadOnlySpan<T> source) => source.CopyTo(Backing);

    public void Dispose() => Value.Dispose();
}
