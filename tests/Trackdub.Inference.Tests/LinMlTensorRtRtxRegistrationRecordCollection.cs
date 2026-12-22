namespace Trackdub.Inference.Tests;

/// <summary>
/// Tests that read or write the process-wide TensorRT RTX registration record. Parallelization is off because
/// other tests read the fingerprint the record changes, and can reach the bootstrap that writes it.
/// </summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class LinMlTensorRtRtxRegistrationRecordCollection
{
    public const string Name = "LinML TensorRT RTX registration record";
}
