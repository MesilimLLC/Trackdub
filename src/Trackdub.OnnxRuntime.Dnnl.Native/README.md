# Trackdub.OnnxRuntime.Dnnl.Native

Trackdub-owned native package for ONNX Runtime builds with the oneDNN/DNNL execution provider enabled.

Canonical manifest runtime token: `onnxruntime-dnnl`.

Initial supported RIDs:

- `win-x64`
- `linux-x64`
- `osx-x64`

Native binaries are intentionally not checked in. Build from the ONNX Runtime tag matching `Microsoft.ML.OnnxRuntime`, then place native assets under `runtimes/<rid>/native/` and provenance under `provenance/`.

On Windows, build the application for `net11.0` with `RuntimeIdentifier=win-x64` and
`TrackdubOrtRuntimeFlavor=Dnnl`. This is a separate CPU runtime flavor, not a Windows ML
execution provider. Keep all four native DLLs together. For a Trackdub diagnostic
run, set `ONEDNN_VERBOSE=1` and verify model-sized primitive execution, not just
the readiness MatMul. Clear it when timing. The legacy input-device API does not
reliably attribute mixed DNNL/CPU graphs, so a benchmark may conservatively report
CPU even when the native trace shows oneDNN work.
