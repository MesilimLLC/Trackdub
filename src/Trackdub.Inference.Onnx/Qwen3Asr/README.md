# Qwen3-ASR 0.6B on Windows TensorRT RTX

The bundled 0.6B decoder graphs can run on TensorRT RTX with their separate prefill
and token-decode profiles. The bundled encoder uses Microsoft-specific fused
operators and falls back to DirectML.

To run all three graphs on RTX, generate the verified alternate encoder using
Python and `onnx==1.20.1`. Run the commands with the downloaded model directory
as `$model` and the current directory at the repository root.

```powershell
Copy-Item "$model/encoder.onnx" "$model/encoder.trt-rtx.onnx"
python tools/model-lab/decompose-microsoft-contrib-ops.py "$model/encoder.trt-rtx.onnx"
```

Select TensorRT RTX explicitly for ASR. Trackdub verifies both encoder hashes
before loading the alternate graph.
