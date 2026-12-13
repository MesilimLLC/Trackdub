using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx;

internal static partial class OnnxExecutionSessionFactory
{
    /// <summary>
    /// Engine-lifetime residency pin (audit §3A). Keeps the pooled session warm without
    /// holding an execution lease; call <see cref="AcquireAsync"/> only around each Run().
    /// </summary>
    internal sealed class PooledSingleSessionPin : IDisposable
    {
        private readonly object residencyGate = new();
        private SessionResidency residency;
        private bool disposed;
        private readonly Func<CancellationToken, Task<SingleSessionLease>> acquire;
        private readonly string requestedProvider;
        private readonly string selectedProvider;
        private readonly string? bootstrapDetail;

        internal PooledSingleSessionPin(
            SessionResidency residency,
            Func<CancellationToken, Task<SingleSessionLease>> acquire,
            string requestedProvider,
            string selectedProvider,
            string? bootstrapDetail)
        {
            this.residency = residency;
            this.acquire = acquire;
            this.requestedProvider = requestedProvider;
            this.selectedProvider = selectedProvider;
            this.bootstrapDetail = bootstrapDetail;
        }

        public string RequestedProvider => requestedProvider;
        public string SelectedProvider => selectedProvider;
        public string? BootstrapDetail => bootstrapDetail;

        public Task<SingleSessionLease> AcquireAsync(CancellationToken cancellationToken) =>
            acquire(cancellationToken);

        /// <summary>
        /// Moves the pin to a session selected by a changed pool key (tuning-dependent options)
        /// and releases the previous pin. Returns false, disposing <paramref name="replacement"/>,
        /// when this pin was already disposed.
        /// </summary>
        internal bool TryReplaceResidency(SessionResidency replacement)
        {
            SessionResidency previous;
            lock (residencyGate)
            {
                if (disposed)
                {
                    replacement.Dispose();
                    return false;
                }

                previous = residency;
                residency = replacement;
            }

            previous.Dispose();
            return true;
        }

        public void Dispose()
        {
            SessionResidency toRelease;
            lock (residencyGate)
            {
                if (disposed)
                {
                    return;
                }

                disposed = true;
                toRelease = residency;
            }

            toRelease.Dispose();
        }
    }
}
