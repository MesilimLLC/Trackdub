namespace Trackdub.Inference.Runtime.TensorRtRtx;

public enum TensorRtRtxRegistrationSource
{
    /// <summary>The plugin was already registered when a bootstrap first looked, by a caller that recorded nothing.</summary>
    Unattributed = 0,

    /// <summary>A plugin directory the user chose (studio setting or environment variable).</summary>
    DirectoryOverride,

    /// <summary>The bundle Trackdub installs from its own manifest.</summary>
    InstalledBundle,

    /// <summary>The LinML catalog, using the runtime it vendors.</summary>
    Catalog,

    /// <summary>LinML's patched WSL2 plugin, linked against the catalog's stock runtime.</summary>
    Wsl2Plugin,
}

/// <param name="RuntimeVersion">TensorRT-RTX version of the loaded runtime, or null when it could not be verified.</param>
public sealed record TensorRtRtxRegistration(
    TensorRtRtxRegistrationSource Source,
    string? LibraryPath,
    string? RuntimeVersion)
{
    /// <summary>Whether the plugin runs on the runtime vendored by the LinML catalog.</summary>
    public bool UsesCatalogRuntime =>
        Source is not (TensorRtRtxRegistrationSource.DirectoryOverride or TensorRtRtxRegistrationSource.InstalledBundle);
}

/// <summary>
/// Which library registered the TensorRT-RTX plugin and which runtime it loaded. ORT keeps the first
/// registration of an EP name until the process exits, so the first record wins here too and every
/// bootstrap (DI-wired, CLI, shared) reads and writes <see cref="Process"/>.
/// </summary>
public sealed class TensorRtRtxRegistrationLedger
{
    private readonly Lock _gate = new();
    private readonly Func<string?, string?> _readRuntimeVersion;
    private TensorRtRtxRegistration? _current;

    public TensorRtRtxRegistrationLedger(Func<string?, string?> readRuntimeVersion)
    {
        _readRuntimeVersion = readRuntimeVersion ?? throw new ArgumentNullException(nameof(readRuntimeVersion));
    }

    public static TensorRtRtxRegistrationLedger Process { get; } = new(TensorRtRtxLoadedRuntime.ReadVersion);

    public TensorRtRtxRegistration? Current => Volatile.Read(ref _current);

    /// <summary>
    /// Records a registration that just succeeded and returns the one in effect. A later record only
    /// replaces an <see cref="TensorRtRtxRegistrationSource.Unattributed"/> one, which a bootstrap can
    /// write in the moment between another's ORT registration and its record.
    /// </summary>
    public TensorRtRtxRegistration Record(TensorRtRtxRegistrationSource source, string? libraryPath)
    {
        lock (_gate)
        {
            if (_current is { } existing
                && (existing.Source is not TensorRtRtxRegistrationSource.Unattributed
                    || source is TensorRtRtxRegistrationSource.Unattributed))
            {
                return existing;
            }

            // Read now: an install can later replace the files on disk while this process keeps the old runtime.
            var registration = new TensorRtRtxRegistration(source, libraryPath, _readRuntimeVersion(libraryPath));
            Volatile.Write(ref _current, registration);
            return registration;
        }
    }

    internal void SetForTesting(TensorRtRtxRegistration? registration)
    {
        lock (_gate)
        {
            Volatile.Write(ref _current, registration);
        }
    }
}
