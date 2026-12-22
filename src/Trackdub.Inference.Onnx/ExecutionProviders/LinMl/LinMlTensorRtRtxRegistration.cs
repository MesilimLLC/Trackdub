using System.Runtime.Versioning;

namespace Trackdub.Inference.Onnx.ExecutionProviders.LinMl;

/// <summary>Where this process loaded the TensorRT RTX plugin's runtime libraries from.</summary>
internal enum LinMlTensorRtRtxRegistrationSource
{
    /// <summary>A usable user-chosen plugin directory (the studio setting or <c>TRACKDUB_TRT_RTX_EP_DIR</c>).</summary>
    UserDirectory,

    /// <summary>The stock runtime directory the catalog or LinML's WSL2 build loads from.</summary>
    Stock,
}

/// <summary>
/// One plugin registration made in this process.
/// </summary>
/// <param name="Source">Which directory the libraries were loaded from.</param>
/// <param name="StockRuntimeOutdated">
/// For a <see cref="LinMlTensorRtRtxRegistrationSource.Stock"/> registration, whether the stock runtime was not the
/// pinned version when its libraries were loaded. Ignored for a user directory.
/// </param>
internal sealed record LinMlTensorRtRtxRegistration(LinMlTensorRtRtxRegistrationSource Source, bool StockRuntimeOutdated);

/// <summary>
/// Process-wide record of the plugin registration in effect. ORT keeps one registration per EP name for the
/// life of the process, so the first registration recorded is the one that is loaded. Checking the current
/// settings or the files on disk cannot tell which library a registration is using, so the bootstrap reads
/// this record instead.
/// </summary>
[SupportedOSPlatform("linux")]
internal static class LinMlTensorRtRtxRegistrationRecord
{
    private static readonly object Gate = new();
    private static LinMlTensorRtRtxRegistration? _current;
    private static bool _outdatedStockLoaded;

    /// <summary>The registration in effect, or <see langword="null"/> when this process has not recorded one.</summary>
    internal static LinMlTensorRtRtxRegistration? Current
    {
        get
        {
            lock (Gate)
            {
                return _current;
            }
        }
    }

    /// <summary>
    /// Whether outdated stock libraries have been loaded into this process, whether or not a registration then
    /// succeeded. They stay loaded until restart, so later files on disk do not change this.
    /// </summary>
    internal static bool OutdatedStockLoaded
    {
        get
        {
            lock (Gate)
            {
                return _outdatedStockLoaded;
            }
        }
    }

    /// <summary>Marks that this process is about to load outdated stock libraries.</summary>
    internal static void MarkOutdatedStockLoaded()
    {
        lock (Gate)
        {
            _outdatedStockLoaded = true;
        }
    }

    /// <summary>Records a registration made by this process. Later calls do not replace the first one.</summary>
    internal static void RecordIfUnset(LinMlTensorRtRtxRegistration registration)
    {
        ArgumentNullException.ThrowIfNull(registration);
        lock (Gate)
        {
            _current ??= registration;
        }
    }

    /// <summary>Clears the record. For tests; the process registration itself cannot be undone.</summary>
    internal static void Reset()
    {
        lock (Gate)
        {
            _current = null;
            _outdatedStockLoaded = false;
        }
    }
}
