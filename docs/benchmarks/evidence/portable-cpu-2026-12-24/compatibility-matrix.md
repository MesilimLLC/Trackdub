# Trackdub Model Compatibility Matrix

Generated: `2026-12-28T23:50:34.1881154+00:00`
Catalog: **96** models across **13** stages
Evidence joined: **33** raw report(s) (0 skipped)

| Stage | Model | Variant | Backend | OS | CPU | GPU | Driver | Req -> Actual EP | Status | Quality | Mode | Cold ms | Median ms | P95 ms | RTF | Speedup vs CPU | Peak RAM MB | WER | CER |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| asr | `apple/speech-analyzer` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `argmaxinc/whisperkit-coreml` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `fluid-inference/parakeet-tdt-0.6b-v3-coreml` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `onnx-community/whisper-base` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `onnx-community/whisper-small` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `onnx-community/whisper-tiny` | default | onnx | linux | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Pass | smoke | 32661.6 | null | null | 5.154 | null | 663.5 | 0.1250 | 0.0500 |
| asr | `onnx-community/whisper-tiny` | default | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Pass | smoke | 2398.5 | null | null | 0.378 | null | 523.7 | 0.1250 | 0.0500 |
| asr | `onnx-community/whisper-tiny` | default | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | Disqualified | Fail | quick | 7740.1 | 3778.2 | null | 0.154 | 1.00x | 740.8 | 0.3816 | 0.1517 |
| asr | `onnx-community/whisper-tiny` | default | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | Disqualified | Fail | quick | 17665.7 | 15726.8 | null | 0.156 | 1.00x | 786.6 | 0.3872 | 0.1757 |
| asr | `openai/whisper-base` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `openai/whisper-large-v3` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `openai/whisper-medium` | default | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Pass | smoke | 49616.1 | null | null | 7.829 | null | 5759.8 | 0.0625 | 0.0500 |
| asr | `openai/whisper-medium` | default | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | Preliminary | Pass | quick | 44898.9 | 31456.8 | null | 1.285 | 1.00x | 6706.9 | 0.0789 | 0.0276 |
| asr | `openai/whisper-medium` | default | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Pass | smoke | 133389.8 | null | null | 1.319 | null | 6698.5 | 0.1414 | 0.0588 |
| asr | `openai/whisper-small` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `openai/whisper-tiny` | default | onnx | linux | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Pass | smoke | 21594.4 | null | null | 3.408 | null | 968.1 | 0.0625 | 0.0125 |
| asr | `openai/whisper-tiny` | default | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Pass | smoke | 3208.7 | null | null | 0.506 | null | 844.6 | 0.0625 | 0.0125 |
| asr | `openai/whisper-tiny` | default | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | Disqualified | Fail | quick | 2964.0 | 2658.4 | null | 0.109 | 1.00x | 951.9 | 0.3553 | 0.1379 |
| asr | `openai/whisper-tiny` | default | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | Disqualified | Fail | quick | 9663.9 | 8166.0 | null | 0.081 | 1.00x | 1009.0 | 0.4007 | 0.1840 |
| asr | `OpenVINO/Qwen3-ASR-0.6B-int8-ov` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `OpenVINO/Qwen3-ASR-1.7B-int8-ov` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `OpenVINO/whisper-base-int8-ov` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `OpenVINO/whisper-large-v3-turbo-int4-ov` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `OpenVINO/whisper-medium-fp16-ov` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `OpenVINO/whisper-medium-int8-ov` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `OpenVINO/whisper-small-fp16-ov` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `OpenVINO/whisper-small-int8-ov` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `parakeet-tdt-0.6b-v3-int8` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `parakeet-tdt-0.6b-v3-mixed-fp16` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `qwen3-asr-0.6b-decoder-int4` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `qwen3-asr-1.7b-decoder-int4` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `tonythethompson/nemotron-3.5-asr-streaming-0.6b-onnx` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `tonythethompson/parakeet-tdt-0.6b-v3-onnx` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `tonythethompson/qwen3-asr-0.6b-onnx` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `tonythethompson/qwen3-asr-1.7b-onnx` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `Xenova/whisper-large-v3` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| asr | `Xenova/whisper-medium` | default | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Pass | smoke | 35435.2 | null | null | 5.592 | null | 7285.4 | 0.0000 | 0.0000 |
| asr | `Xenova/whisper-medium` | default | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | Preliminary | Pass | quick | 80613.8 | 91636.1 | null | 3.742 | 1.00x | 7849.2 | 0.0132 | 0.0115 |
| asr | `Xenova/whisper-medium` | default | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Pass | smoke | 272090.0 | null | null | 2.691 | null | 7884.0 | 0.0404 | 0.0184 |
| diarization | `cgus/diar_streaming_sortformer_4spk-v2.1-onnx` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| diarization | `fluid-inference/speaker-diarization-coreml` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| face-detection | `MediaPipe/blaze-face-full-range` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| face-landmarks | `MediaPipe/face-landmarks-detector` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| forced-alignment | `qwen3-forced-aligner-0.6b-fp16-openvino` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| forced-alignment | `qwen3-forced-aligner-0.6b-fp32-onnx` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| forced-alignment | `qwen3-forced-aligner-0.6b-q4-onnx` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| forced-alignment | `wav2vec2-lv60-espeak-cv-ft-onnx` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| lip-synthesis | `ByteDance/LatentSync-1.6` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| overlap-rescue | `tonythethompson/sepformer-whamr16k-onnx` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| separation | `audio-cpp/SAM-Audio-GGUF` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| separation | `csukuangfj/sherpa-onnx-spleeter-2stems` | default | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | Preliminary | Unscored | quick | 3081.0 | 944.5 | null | 0.149 | 1.00x | 580.0 | null | null |
| separation | `sam-audio-base-bf16-gguf` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| separation | `sam-audio-base-f32-gguf` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| separation | `sam-audio-base-q8_0-gguf` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| separation | `sam-audio-large-bf16-gguf` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| separation | `sam-audio-large-f32-gguf` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| separation | `sam-audio-large-q8_0-gguf` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| separation | `tonythethompson/sam-audio-small-onnx` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| separation | `tonythethompson/sam-audio-small-tv-onnx` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| speech-enhancement | `Rikorose/DeepFilterNet3` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| text-refinement | `tonythethompson/Qwen2.5-1.5B-Instruct` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `google/madlad400-3b-mt` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `microsoft/Phi-3.5-mini-instruct-onnx` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `microsoft/Phi-4-mini-instruct-onnx` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `microsoft/phi-4-onnx` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `mlx-community/Qwen3-4B-Instruct-2507-4bit` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `onnx-community/opus-mt-en-de` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `onnx-community/opus-mt-en-es` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 2794.8 | 971.6 | null | null | null | 1211.7 | null | null |
| translation | `onnx-community/opus-mt-en-es` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 3005.3 | 1025.2 | null | null | null | 1220.6 | null | null |
| translation | `onnx-community/opus-mt-en-es` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 2946.8 | 1050.3 | null | null | null | 1221.4 | null | null |
| translation | `onnx-community/opus-mt-en-es` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 2714.8 | 905.5 | null | null | null | 1212.3 | null | null |
| translation | `onnx-community/opus-mt-en-es` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 2679.6 | 927.7 | null | null | null | 1219.8 | null | null |
| translation | `onnx-community/opus-mt-en-es` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 3699.8 | 1776.4 | null | null | null | 1219.5 | null | null |
| translation | `onnx-community/opus-mt-en-es` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 3717.0 | 1776.7 | null | null | null | 1212.7 | null | null |
| translation | `onnx-community/opus-mt-en-es` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 2954.1 | 1057.7 | null | null | null | 1212.2 | null | null |
| translation | `onnx-community/opus-mt-en-fr` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `onnx-community/opus-mt-en-it` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `onnx-community/opus-mt-en-ROMANCE` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `onnx-community/opus-mt-es-en` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 5284.9 | 3136.9 | null | null | null | 1220.7 | null | null |
| translation | `onnx-community/opus-mt-es-en` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 4935.2 | 3073.2 | null | null | null | 1213.0 | null | null |
| translation | `onnx-community/opus-mt-es-en` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 3188.1 | 1351.9 | null | null | null | 1215.1 | null | null |
| translation | `onnx-community/opus-mt-es-en` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 3352.3 | 1482.6 | null | null | null | 1217.3 | null | null |
| translation | `onnx-community/opus-mt-es-en` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 5983.0 | 4238.1 | null | null | null | 1218.8 | null | null |
| translation | `onnx-community/opus-mt-es-en` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 4777.4 | 2871.5 | null | null | null | 1218.8 | null | null |
| translation | `onnx-community/opus-mt-es-en` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 6439.3 | 4279.7 | null | null | null | 1220.4 | null | null |
| translation | `onnx-community/opus-mt-es-en` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 6139.8 | 4209.4 | null | null | null | 1220.3 | null | null |
| translation | `onnx-community/opus-mt-es-en` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 6373.0 | 3789.2 | null | null | null | 1220.3 | null | null |
| translation | `onnx-community/opus-mt-es-en` | merged-decoder | onnx | windows | AMD Ryzen 7 5700X3D 8-Core Processor | — | — | cpu → cpu | SmokeOnly | Unscored | smoke | 4974.6 | 3106.2 | null | null | null | 1219.2 | null | null |
| translation | `OpenVINO/Qwen3-4B-int4-ov` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `opus-en-de-int8` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `opus-en-de-q4` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `opus-en-es-int8` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `opus-en-es-q4` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `opus-en-fr-int8` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `opus-en-fr-q4` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `opus-es-de-int8` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `opus-es-de-q4` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `opus-es-en-int8` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `opus-es-en-q4` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `opus-es-fr-int8` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `opus-es-fr-q4` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `opus-es-it-int8` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `opus-es-it-q4` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `Qwen/Qwen3-14B` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `Qwen/Qwen3-4B` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `Qwen/Qwen3-8B` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `Xenova/opus-mt-es-de` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `Xenova/opus-mt-es-fr` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| translation | `Xenova/opus-mt-es-it` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| tts | `fluid-inference/kokoro-82m-coreml-v3` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| tts | `mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| tts | `onnx-community/chatterbox-multilingual-ONNX` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| tts | `onnx-community/chatterbox-ONNX` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| tts | `onnx-community/Kokoro-82M-v1.0-ONNX` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| tts | `OpenVINO/Kokoro-82M-int8-ov` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| tts | `ResembleAI/chatterbox-turbo-ONNX` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| tts | `tonythethompson/CosyVoice-300M-ONNX` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| tts | `tonythethompson/Qwen3-TTS-12Hz-0.6B-Base-ONNX` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| tts | `tonythethompson/Qwen3-TTS-12Hz-0.6B-CustomVoice-ONNX` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| tts | `tonythethompson/Qwen3-TTS-12Hz-1.7B-Base-ONNX` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| tts | `tonythethompson/Qwen3-TTS-12Hz-1.7B-CustomVoice-ONNX` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
| vad | `onnx-community/silero-vad` | default | onnx | — | — | — | — | — | Untested | — | — | null | null | null | null | null | null | null | null |
