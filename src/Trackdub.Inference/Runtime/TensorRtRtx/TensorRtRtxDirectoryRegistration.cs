namespace Trackdub.Inference.Runtime.TensorRtRtx;

/// <summary>
/// The TensorRT-RTX plugin this process registered from a plugin directory (a user override or the installed
/// bundle), which can carry any runtime version. Catalog registrations are not recorded here: their runtime
/// is checked against the pin when it is loaded (<see cref="TensorRtRtxProviderConstants.OutdatedRuntimeLoaded"/>).
/// </summary>
/// <param name="RuntimeVersion">Version of the loaded runtime, or null when it could not be verified.</param>
public sealed record TensorRtRtxDirectoryRegistration(string LibraryPath, string? RuntimeVersion)
{
    private static TensorRtRtxDirectoryRegistration? _current;

    public static TensorRtRtxDirectoryRegistration? Current => Volatile.Read(ref _current);

    /// <summary>
    /// Records a registration that just succeeded. The version is read now because an install can later replace
    /// the files while this process keeps the old runtime. The first record wins, as in ORT.
    /// </summary>
    public static void Record(string libraryPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(libraryPath);
        if (Current is null)
        {
            Interlocked.CompareExchange(
                ref _current, new(libraryPath, TensorRtRtxLoadedRuntime.ReadVersion(libraryPath)), null);
        }
    }

    internal static void SetForTesting(TensorRtRtxDirectoryRegistration? registration) =>
        Volatile.Write(ref _current, registration);
}
