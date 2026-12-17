using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.CosyVoice;

internal static class CosyVoiceFlowMatching
{
    public static float[] Solve(
        InferenceSession estimator,
        float[] mu,
        int melLength,
        float[] speakerEmbedding,
        float[] cond,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(estimator);
        ArgumentNullException.ThrowIfNull(mu);
        ArgumentNullException.ThrowIfNull(speakerEmbedding);
        ArgumentNullException.ThrowIfNull(cond);

        int channels = CosyVoiceConstants.MelBins;
        var x = new float[channels * melLength];
        var random = new Random(0);
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (float)((random.NextDouble() * 2d) - 1d);
        }

        Span<float> tSpan = stackalloc float[CosyVoiceConstants.CfmSteps + 1];
        for (int i = 0; i < tSpan.Length; i++)
        {
            tSpan[i] = i / (float)CosyVoiceConstants.CfmSteps;
        }

        for (int i = 0; i < tSpan.Length; i++)
        {
            tSpan[i] = 1f - (float)Math.Cos(tSpan[i] * 0.5d * Math.PI);
        }

        float dt = tSpan[1] - tSpan[0];
        float t = tSpan[0];
        var mask = new float[melLength];
        Array.Fill(mask, 1f);

        cancellationToken.ThrowIfCancellationRequested();
        // Binding creation stages device uploads and initial binds; a transient allocation
        // failure there gets the same backoff-and-retry as the per-step staging, and each
        // attempt rebuilds the binding from scratch after the failed one rolls itself back.
        using var binding = InferenceRetryPolicy.RetryOnTransient(
            () => FlowEstimatorBinding.Create(
                estimator, channels, melLength, mask, mu, cond, speakerEmbedding),
            estimator,
            cancellationToken: cancellationToken);

        for (int step = 1; step < tSpan.Length; step++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            binding.StepAndUpdate(x, t, dt, CosyVoiceConstants.CfmCfgRate, cancellationToken);

            t += dt;
            if (step < tSpan.Length - 1)
            {
                dt = tSpan[step + 1] - tSpan[step];
            }
        }

        return x;
    }

    /// <summary>
    /// Pre-binds constant Classifier-Free Guidance conditioning (<c>mask</c>, <c>mu</c>,
    /// <c>cond</c>, <c>spks</c>) once per <see cref="Solve"/> call and reuses fixed <c>[x, t]</c>
    /// buffers across all Euler ODE steps with zero per-step heap allocations.
    /// </summary>
    private sealed class FlowEstimatorBinding : IDisposable
    {
        private readonly InferenceSession _estimator;
        private readonly OrtIoBinding _binding;
        private readonly RunOptions _runOptions;
        private readonly int _slice;
        private readonly DeviceBoundTensor<float>? _xDevice;
        private readonly DeviceBoundTensor<float>? _tDevice;
        private readonly OrtValue? _maskDevice;
        private readonly OrtValue? _muDevice;
        private readonly OrtValue? _condDevice;
        private readonly OrtValue? _spksDevice;
        private readonly BoundTensor<float>? _xHost;
        private readonly BoundTensor<float>? _tHost;
        private readonly BoundTensor<float>? _maskHost;
        private readonly BoundTensor<float>? _muHost;
        private readonly BoundTensor<float>? _condHost;
        private readonly BoundTensor<float>? _spksHost;
        private bool _disposed;

        private FlowEstimatorBinding(
            InferenceSession estimator,
            OrtIoBinding binding,
            int slice,
            DeviceBoundTensor<float>? xDevice,
            DeviceBoundTensor<float>? tDevice,
            OrtValue? maskDevice,
            OrtValue? muDevice,
            OrtValue? condDevice,
            OrtValue? spksDevice,
            BoundTensor<float>? xHost,
            BoundTensor<float>? tHost,
            BoundTensor<float>? maskHost,
            BoundTensor<float>? muHost,
            BoundTensor<float>? condHost,
            BoundTensor<float>? spksHost)
        {
            _estimator = estimator;
            _binding = binding;
            _runOptions = new RunOptions();
            _slice = slice;
            _xDevice = xDevice;
            _tDevice = tDevice;
            _maskDevice = maskDevice;
            _muDevice = muDevice;
            _condDevice = condDevice;
            _spksDevice = spksDevice;
            _xHost = xHost;
            _tHost = tHost;
            _maskHost = maskHost;
            _muHost = muHost;
            _condHost = condHost;
            _spksHost = spksHost;
        }

        public static FlowEstimatorBinding Create(
            InferenceSession estimator,
            int channels,
            int melLength,
            float[] mask,
            float[] mu,
            float[] cond,
            float[] speakerEmbedding)
        {
            int slice = channels * melLength;
            long[] xShape = [2, channels, melLength];
            long[] maskShape = [2, 1, melLength];
            long[] tShape = [2];
            long[] spksShape = [2, channels];

            var maskBatch = new float[2 * melLength];
            var muBatch = new float[2 * slice];
            var condBatch = new float[2 * slice];
            var spkBatch = new float[2 * channels];
            // Batch slot 0 = guided, batch slot 1 = unguided (zeroed).
            Array.Copy(mask, 0, maskBatch, 0, melLength);
            Array.Copy(mask, 0, maskBatch, melLength, melLength);
            Array.Copy(mu, 0, muBatch, 0, slice);
            Array.Copy(cond, 0, condBatch, 0, slice);
            Array.Copy(speakerEmbedding, 0, spkBatch, 0, channels);

            OrtIoBinding binding = estimator.CreateIoBinding();
            OrtAllocator? deviceAllocator = ResolveDeviceInputAllocator(estimator);
            if (deviceAllocator is not null)
            {
                OrtAllocator? pinnedHost = PinnedHostAllocatorResolver.TryResolve(estimator);
                DeviceBoundTensor<float>? xDevice = null;
                DeviceBoundTensor<float>? tDevice = null;
                OrtValue? maskDev = null;
                OrtValue? muDev = null;
                OrtValue? condDev = null;
                OrtValue? spksDev = null;
                try
                {
                    xDevice = new DeviceBoundTensor<float>(deviceAllocator, xShape, pinnedHost);
                    tDevice = new DeviceBoundTensor<float>(deviceAllocator, tShape, pinnedHost);
                    maskDev = UploadConstant(deviceAllocator, maskBatch, maskShape);
                    muDev = UploadConstant(deviceAllocator, muBatch, xShape);
                    condDev = UploadConstant(deviceAllocator, condBatch, xShape);
                    spksDev = UploadConstant(deviceAllocator, spkBatch, spksShape);

                    binding.BindInput("x", xDevice.Device);
                    binding.BindInput("mask", maskDev);
                    binding.BindInput("mu", muDev);
                    binding.BindInput("t", tDevice.Device);
                    binding.BindInput("spks", spksDev);
                    binding.BindInput("cond", condDev);
                    binding.BindOutputToDevice(estimator.OutputNames[0], OrtMemoryInfo.DefaultInstance);

                    return new FlowEstimatorBinding(
                        estimator, binding, slice,
                        xDevice, tDevice, maskDev, muDev, condDev, spksDev,
                        null, null, null, null, null, null);
                }
                catch (Exception ex)
                {
                    // Uploads can fail under memory pressure after earlier allocations
                    // succeeded; the caller never receives the half-built binding, so roll
                    // back here instead of waiting for finalization. A CUDA OOM must still
                    // poison the TensorRT-RTX runtime even though the run never started.
                    if (ex is OnnxRuntimeException ortEx &&
                        TensorRtRtx.TensorRtRtxTeardownGuard.IsTracked(estimator))
                    {
                        TensorRtRtx.TensorRtRtxTeardownGuard.MarkPoisonedIfCudaOutOfMemory(ortEx);
                    }

                    xDevice?.Dispose();
                    tDevice?.Dispose();
                    maskDev?.Dispose();
                    muDev?.Dispose();
                    condDev?.Dispose();
                    spksDev?.Dispose();
                    binding.Dispose();
                    throw;
                }
            }

            BoundTensor<float>? xHost = null;
            BoundTensor<float>? tHost = null;
            BoundTensor<float>? maskHost = null;
            BoundTensor<float>? muHost = null;
            BoundTensor<float>? condHost = null;
            BoundTensor<float>? spksHost = null;
            try
            {
                xHost = new BoundTensor<float>(xShape);
                tHost = new BoundTensor<float>(tShape);
                maskHost = new BoundTensor<float>(maskShape);
                muHost = new BoundTensor<float>(xShape);
                condHost = new BoundTensor<float>(xShape);
                spksHost = new BoundTensor<float>(spksShape);
                maskHost.CopyFrom(maskBatch);
                muHost.CopyFrom(muBatch);
                condHost.CopyFrom(condBatch);
                spksHost.CopyFrom(spkBatch);

                TensorRtRtx.TensorRtRtxTeardownGuard.InvokeWithOomPoisoning(estimator, () =>
                {
                    binding.BindInput("x", xHost.Value);
                    binding.BindInput("mask", maskHost.Value);
                    binding.BindInput("mu", muHost.Value);
                    binding.BindInput("t", tHost.Value);
                    binding.BindInput("spks", spksHost.Value);
                    binding.BindInput("cond", condHost.Value);
                    binding.BindOutputToDevice(estimator.OutputNames[0], OrtMemoryInfo.DefaultInstance);
                });

                return new FlowEstimatorBinding(
                    estimator, binding, slice,
                    null, null, null, null, null, null,
                    xHost, tHost, maskHost, muHost, condHost, spksHost);
            }
            catch
            {
                xHost?.Dispose();
                tHost?.Dispose();
                maskHost?.Dispose();
                muHost?.Dispose();
                condHost?.Dispose();
                spksHost?.Dispose();
                binding.Dispose();
                throw;
            }
        }

        public void StepAndUpdate(
            float[] x,
            float t,
            float dt,
            float cfg,
            CancellationToken cancellationToken)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);

            // Staging runs inside the retried attempt: a transient allocation failure while
            // copying inputs or rebinding gets the same backoff-and-retry the run itself gets,
            // and a retry simply rewrites the same x/t values before copying again.
            void StageInputs()
            {
                if (_xDevice is not null && _tDevice is not null)
                {
                    Span<float> xSpan = _xDevice.Span;
                    x.AsSpan(0, _slice).CopyTo(xSpan[.._slice]);
                    x.AsSpan(0, _slice).CopyTo(xSpan.Slice(_slice, _slice));
                    Span<float> tSpan = _tDevice.Span;
                    tSpan[0] = t;
                    tSpan[1] = t;
                    TensorRtRtx.TensorRtRtxTeardownGuard.InvokeWithOomPoisoning(_estimator, () =>
                        OrtEnv.Instance().CopyTensors(
                            [_xDevice.Host, _tDevice.Host],
                            [_xDevice.Device, _tDevice.Device],
                            default));
                }
                else
                {
                    Span<float> xSpan = _xHost!.Backing.AsSpan();
                    x.AsSpan(0, _slice).CopyTo(xSpan[.._slice]);
                    x.AsSpan(0, _slice).CopyTo(xSpan.Slice(_slice, _slice));
                    _tHost!.Backing[0] = t;
                    _tHost.Backing[1] = t;

                    // A device-resident session without a shared allocator stages host-bound inputs
                    // through a copy made when the input is bound, so the initial binding in Create
                    // would replay the same noise and timestep on every Euler step. Rebind after the
                    // writes; on a plain CPU session this re-records the same pointers at no cost.
                    TensorRtRtx.TensorRtRtxTeardownGuard.InvokeWithOomPoisoning(_estimator, () =>
                    {
                        _binding.BindInput("x", _xHost.Value);
                        _binding.BindInput("t", _tHost.Value);
                    });
                }
            }

            _estimator.RunWithBindingRetry(
                _runOptions, _binding, cancellationToken: cancellationToken, beforeRun: StageInputs);

            OrtValue[] outputs = [.. _binding.GetOutputValues()];
            try
            {
                ReadOnlySpan<float> estimatorOut = outputs[0].GetTensorDataAsSpan<float>();
                ReadOnlySpan<float> guided = estimatorOut[.._slice];
                ReadOnlySpan<float> unguided = estimatorOut.Slice(_slice, _slice);
                float onePlusCfg = 1f + cfg;
                for (int i = 0; i < _slice; i++)
                {
                    float dPhi = (onePlusCfg * guided[i]) - (cfg * unguided[i]);
                    x[i] += dt * dPhi;
                }
            }
            finally
            {
                foreach (OrtValue value in outputs)
                {
                    value.Dispose();
                }
            }
        }

        public void Dispose()
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            _binding.Dispose();
            _runOptions.Dispose();
            _xDevice?.Dispose();
            _tDevice?.Dispose();
            _maskDevice?.Dispose();
            _muDevice?.Dispose();
            _condDevice?.Dispose();
            _spksDevice?.Dispose();
            _xHost?.Dispose();
            _tHost?.Dispose();
            _maskHost?.Dispose();
            _muHost?.Dispose();
            _condHost?.Dispose();
            _spksHost?.Dispose();
        }

        private static OrtValue UploadConstant(OrtAllocator allocator, float[] data, long[] shape)
        {
            using var host = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, data.AsMemory(), shape);
            var device = OrtValue.CreateAllocatedTensorValue(allocator, TensorElementType.Float, shape);
            try
            {
                OrtEnv.Instance().CopyTensors([host], [device], default);
                return device;
            }
            catch
            {
                device.Dispose();
                throw;
            }
        }

        private static OrtAllocator? ResolveDeviceInputAllocator(InferenceSession session)
        {
            foreach (OrtMemoryInfo info in session.GetMemoryInfosForInputs())
            {
                if (info.Equals(OrtMemoryInfo.DefaultInstance) ||
                    string.Equals(info.Name, "Cpu", StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                OrtAllocator? allocator = OrtEnv.Instance().GetSharedAllocator(info);
                if (allocator is not null && !allocator.IsInvalid)
                {
                    return allocator;
                }
            }

            return null;
        }
    }
}
