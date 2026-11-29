namespace Trackdub.Benchmarks.Micro;

internal sealed record ProbeIteration(int Value);

internal sealed record ProbeTarget(string Name, string Path);

internal sealed record ProbeRow(
    string Target,
    int Iteration,
    double HelloMs,
    double WarmMs,
    double FirstTtsMs,
    double SecondTtsMs,
    double ShutdownMs,
    double TotalMs,
    string OrtVersion);
