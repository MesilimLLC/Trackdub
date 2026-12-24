# Native CUDA speech qualification

Local GeForce RTX 5070 (12,227 MiB), NVIDIA driver 621.47, stock ONNX Runtime GPU 1.32.0. The Windows application used its Windows ML build and sent CUDA plans to the shipped inference worker. The WSL2 diagnostic used the matching Linux GPU ORT core and CUDA provider from the local NuGet cache. The Linux loader initially selected the CPU core for one rerun. Provider summaries distinguish those runs from CUDA runs.

The production model adapters ran with explicit CUDA plans against the cached stock model graphs. The speech and reference input was a 6.337-second mono PCM fixture. Each Windows case started a new worker. The test used an 8,957 MiB accelerator admission budget.

| Model operation | WSL2 | Windows worker |
| --- | --- | --- |
| Silero VAD, stock FP32 | Three speech regions | The same three speech regions |
| Sortformer, stock streaming export | Three turns for one speaker | Three turns for one speaker |
| OPUS-MT English→Spanish, merged decoder | Both sentences translated as expected | The same two translated sentences |
| Qwen3-TTS 0.6B CustomVoice | Valid 24 kHz mono WAV | Valid 24 kHz mono WAV |
| Qwen3-TTS 0.6B Base voice cloning | Valid 24 kHz mono WAV | Valid 24 kHz mono WAV |
| CosyVoice 300M INT8 voice cloning | Valid 22.05 kHz mono WAV | Valid 22.05 kHz mono WAV |
| Qwen3-ASR 0.6B, stock FP32 | Admission rejected the three graphs at an estimated 10,050 MB | Pending |
| Qwen3-ASR 1.7B, stock FP32 | Admission rejected the three graphs at an estimated 25,450 MB | Pending |

The English samples for OPUS-MT were “The train leaves at noon.” and “Please bring your ticket to the station.” The CUDA outputs were “El tren sale al mediodía.” and “Por favor, trae tu boleto a la estación.” Both Qwen TTS variants and CosyVoice synthesized “The train leaves at noon.” The TTS checks validate that the synthesis calls produced playable audio, with no model-wide quality or per-node placement claims.

Use `trackdub providers cuda smoke --model silero` and `trackdub providers cuda smoke --model sortformer` for the corresponding bundled-model smoke checks. Use `--execution-provider cuda` to request native CUDA in a Windows pipeline. TensorRT RTX remains available as `trt-rtx`.
