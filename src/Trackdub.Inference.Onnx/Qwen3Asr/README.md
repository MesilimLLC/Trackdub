# Qwen3-ASR 0.6B on Windows TensorRT RTX

The bundled 0.6B decoder graphs can run on TensorRT RTX with their separate prefill
and token-decode profiles. The bundled encoder uses Microsoft-specific fused
operators and falls back to DirectML.

On Windows, selecting TensorRT RTX for Qwen3-ASR 0.6B selects the `windows-rtx`
package. Model setup downloads the verified alternate encoder when it is missing.
To preinstall the package with the CLI, run:

```powershell
trackdub models download qwen3-asr-0.6b --variant windows-rtx
```

Trackdub verifies both encoder hashes before loading the alternate graph. The
default package continues to use the original encoder.
