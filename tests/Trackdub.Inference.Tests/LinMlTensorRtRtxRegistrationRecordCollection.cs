namespace Trackdub.Inference.Tests;

/// <summary>
/// Puts the tests that read or write the process-wide TensorRT RTX registration record into one xunit collection,
/// so they never run at the same time.
/// </summary>
internal static class LinMlTensorRtRtxRegistrationRecordCollection
{
    internal const string Name = "LinML TensorRT RTX registration record";
}
