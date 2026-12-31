using Trackdub.Contracts.Licensing;

namespace Trackdub.Composition.Runtime;

/// <summary>Per-install progress. Only report a percentage when every requested file's byte length is known.
/// Counts accepted local bytes, not network traffic spent on discarded retries.</summary>
internal sealed class ModelDownloadByteProgress(IProgress<ModelDownloadProgress> sink,
    IReadOnlyList<string> files, long?[] lengths)
{
    private readonly object gate = new();
    private readonly long[] bytes = new long[files.Count];
    private int activeIndex = -1;
    private int activeAttempt;

    public IProgress<ModelDownloadProgress> BeginFile(int index)
    {
        lock (gate)
        {
            if (activeIndex == index)
            {
                // A rejected candidate's observed Content-Length is not evidence for its replacement.
                bytes[index] = 0;
                lengths[index] = null;
            }
            activeIndex = index;
            int attempt = ++activeAttempt;
            Emit(FileMessage(index), null);
            return new FileReporter(this, index, attempt);
        }
    }

    public void FinishFile(int index, long actualLength)
    {
        lock (gate)
        {
            if (activeIndex != index) return;
            bytes[index] = actualLength;
            lengths[index] = actualLength;
            activeIndex = -1;
            Emit(FileMessage(index), null);
        }
    }

    public void ReportPhase(string message)
    {
        lock (gate)
        {
            activeIndex = -1;
            Emit(message, null);
        }
    }

    private void ReportFile(int index, int attempt, ModelDownloadProgress value)
    {
        lock (gate)
        {
            // A late callback from a finished file or a rejected mirror must not reset the current attempt.
            if (activeIndex != index || activeAttempt != attempt) return;
            bytes[index] = Math.Max(0, value.BytesDownloaded);
            if (value.TotalBytes is >= 0) lengths[index] = value.TotalBytes;
            if (lengths[index] is long length && bytes[index] > length) lengths[index] = null;
            Emit(FileMessage(index), value);
        }
    }

    private string FileMessage(int index) => $"Downloading file {index + 1} of {files.Count}: {files[index]}";

    private void Emit(string message, ModelDownloadProgress? rate)
    {
        Int128 completed = 0;
        Int128 expected = 0;
        bool allKnown = true;
        for (int i = 0; i < bytes.Length; i++)
        {
            completed += bytes[i];
            if (lengths[i] is long length) expected += length;
            else allKnown = false;
        }
        long downloaded = (long)Int128.Min(completed, long.MaxValue);
        long? total = allKnown && expected <= long.MaxValue && expected >= completed ? (long)expected : null;
        int percent = total is > 0 ? (int)Math.Clamp(100d * downloaded / total.Value, 0, 100)
            : total == 0 && activeIndex < 0 ? 100 : 0;
        sink.Report(new(downloaded, total, percent, message,
            rate?.DownloadSpeedBytesPerSecond, EstimatedTimeRemaining: null));
    }

    private sealed class FileReporter(ModelDownloadByteProgress owner, int index, int attempt) : IProgress<ModelDownloadProgress>
    {
        public void Report(ModelDownloadProgress value) => owner.ReportFile(index, attempt, value);
    }
}
