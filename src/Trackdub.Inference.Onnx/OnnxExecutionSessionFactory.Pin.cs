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
        private SessionPoolKey? residencyKey;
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
            string? bootstrapDetail,
            SessionPoolKey? residencyKey = null)
        {
            this.residency = residency;
            this.residencyKey = residencyKey;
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

        /// <summary>The pool key the current residency actually protects; null when none.</summary>
        internal SessionPoolKey? ResidencyKey
        {
            get
            {
                lock (residencyGate)
                {
                    return residencyKey;
                }
            }
        }

        /// <summary>
        /// Moves the pin to the session selected by <paramref name="leaseKey"/> (a changed
        /// tuning-dependent pool key). The key and residency change together under one lock, so
        /// concurrent acquisitions cannot leave them disagreeing. The obsolete residency is
        /// released before the new one is pinned: in a pool full of pinned/leased entries the old
        /// pin is what keeps the replacement out of the pool. When the replacement is not pooled
        /// yet the pin is left empty and the next acquisition retries.
        /// </summary>
        internal void FollowKey(SessionPoolKey leaseKey, TryPinKey tryPin)
        {
            lock (residencyGate)
            {
                if (disposed || (residencyKey is { } held && held.Equals(leaseKey)))
                {
                    return;
                }

                residency.Dispose();
                residency = new SessionResidency(static () => { });
                residencyKey = null;

                if (tryPin(leaseKey, out SessionResidency? moved) && moved is not null)
                {
                    residency = moved;
                    residencyKey = leaseKey;
                }
            }
        }

        /// <summary>
        /// Releases the current residency when it protects a different key than the one about to
        /// be admitted, so the obsolete pin cannot block the replacement's admission. Keeps the
        /// pin when the key is unchanged or no residency is held.
        /// </summary>
        internal void ReleaseResidencyIfKeyDiffers(SessionPoolKey nextKey)
        {
            lock (residencyGate)
            {
                if (disposed || residencyKey is not { } held || held.Equals(nextKey))
                {
                    return;
                }

                residency.Dispose();
                residency = new SessionResidency(static () => { });
                residencyKey = null;
            }
        }

        internal delegate bool TryPinKey(SessionPoolKey key, out SessionResidency? residency);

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
