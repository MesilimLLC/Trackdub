# Trackdub Model Compatibility Matrix

Generated: `2026-12-25T03:20:15.6392782+00:00`  
Catalog: **51** models across **13** stages  
Evidence joined: **36** raw report(s) (0 skipped)

| Stage | Model | Variant | OS | CPU | Req -> Actual EP | Status | Mode | Cold ms | Median ms | P95 ms | RTF | Speedup vs CPU | Peak RAM MB | WER | CER |
| --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| asr | `onnx-community/whisper-base` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| asr | `onnx-community/whisper-small` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| asr | `onnx-community/whisper-tiny` | default | linux | AMD Ryzen 7 5700X3D 8-Core Processor | cpu → cpu | SmokeOnly | smoke | 32661.6 | null | null | 5.154 | null | 663.5 | 0.1250 | 0.0500 |
| asr | `onnx-community/whisper-tiny` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cpu → cpu | SmokeOnly | smoke | 2398.5 | null | null | 0.378 | null | 523.7 | 0.1250 | 0.0500 |
| asr | `onnx-community/whisper-tiny` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cpu → cpu | Qualified | quick | 7740.1 | 3778.2 | null | 0.154 | 1.00x | 740.8 | 0.3816 | 0.1517 |
| asr | `onnx-community/whisper-tiny` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cpu → cpu | Qualified | quick | 17665.7 | 15726.8 | null | 0.156 | 1.00x | 786.6 | 0.3872 | 0.1757 |
| asr | `onnx-community/whisper-tiny` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cuda → cuda | SmokeOnly | smoke | 9075.3 | null | null | 1.432 | null | 1037.3 | 0.1250 | 0.0500 |
| asr | `onnx-community/whisper-tiny` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cuda → cuda | Qualified | quick | 6349.7 | 2150.6 | null | 0.088 | 1.76x | 1099.5 | 0.3816 | 0.1517 |
| asr | `onnx-community/whisper-tiny` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cuda → cuda | Qualified | quick | 12250.6 | 7336.8 | null | 0.073 | 2.14x | 1140.0 | 0.3872 | 0.1757 |
| asr | `onnx-community/whisper-tiny` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | directml → dml | SmokeOnly | smoke | 9693.8 | null | null | 1.530 | null | 583.2 | 0.1250 | 0.0500 |
| asr | `onnx-community/whisper-tiny` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | directml → dml | Qualified | quick | 15542.0 | 8667.2 | null | 0.354 | 0.44x | 669.7 | 0.3816 | 0.1517 |
| asr | `onnx-community/whisper-tiny` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | directml → dml | Qualified | quick | 45637.7 | 34224.7 | null | 0.339 | 0.46x | 666.4 | 0.3872 | 0.1757 |
| asr | `onnx-community/whisper-tiny` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | trt-rtx → none | Disqualified | smoke | null | null | null | null | null | 551.3 | null | null |
| asr | `onnx-community/whisper-tiny` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | trt-rtx → tensorrt-rtx | Qualified | quick | 26156.8 | 3180.2 | null | 0.130 | 1.19x | 1134.1 | 0.3816 | 0.1517 |
| asr | `onnx-community/whisper-tiny` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | trt-rtx → tensorrt-rtx | Qualified | quick | 31206.7 | 12491.5 | null | 0.124 | 1.26x | 974.8 | 0.3872 | 0.1757 |
| asr | `openai/whisper-base` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| asr | `openai/whisper-large-v3` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| asr | `openai/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cpu → cpu | SmokeOnly | smoke | 49616.1 | null | null | 7.829 | null | 5759.8 | 0.0625 | 0.0500 |
| asr | `openai/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cpu → cpu | Qualified | quick | 44898.9 | 31456.8 | null | 1.285 | 1.00x | 6706.9 | 0.0789 | 0.0276 |
| asr | `openai/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cpu → cpu | SmokeOnly | smoke | 133389.8 | null | null | 1.319 | null | 6698.5 | 0.1414 | 0.0588 |
| asr | `openai/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cuda → none | Disqualified | smoke | null | null | null | null | null | 116.4 | null | null |
| asr | `openai/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | directml → none | Disqualified | smoke | null | null | null | null | null | 121.9 | null | null |
| asr | `openai/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | trt-rtx → none | Disqualified | smoke | null | null | null | null | null | 171.7 | null | null |
| asr | `openai/whisper-small` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| asr | `openai/whisper-tiny` | default | linux | AMD Ryzen 7 5700X3D 8-Core Processor | cpu → cpu | SmokeOnly | smoke | 21594.4 | null | null | 3.408 | null | 968.1 | 0.0625 | 0.0125 |
| asr | `openai/whisper-tiny` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cpu → cpu | SmokeOnly | smoke | 3208.7 | null | null | 0.506 | null | 844.6 | 0.0625 | 0.0125 |
| asr | `openai/whisper-tiny` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cpu → cpu | Qualified | quick | 2964.0 | 2658.4 | null | 0.109 | 1.00x | 951.9 | 0.3553 | 0.1379 |
| asr | `openai/whisper-tiny` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cpu → cpu | Qualified | quick | 9663.9 | 8166.0 | null | 0.081 | 1.00x | 1009.0 | 0.4007 | 0.1840 |
| asr | `tonythethompson/nemotron-3.5-asr-streaming-0.6b-onnx` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| asr | `tonythethompson/parakeet-tdt-0.6b-v3-onnx` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| asr | `tonythethompson/qwen3-asr-0.6b-onnx` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| asr | `tonythethompson/qwen3-asr-1.7b-onnx` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| asr | `Xenova/whisper-large-v3` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| asr | `Xenova/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cpu → cpu | SmokeOnly | smoke | 35435.2 | null | null | 5.592 | null | 7285.4 | 0.0000 | 0.0000 |
| asr | `Xenova/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cpu → cpu | Qualified | quick | 80613.8 | 91636.1 | null | 3.742 | 1.00x | 7849.2 | 0.0132 | 0.0115 |
| asr | `Xenova/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cpu → cpu | SmokeOnly | smoke | 272090.0 | null | null | 2.691 | null | 7884.0 | 0.0404 | 0.0184 |
| asr | `Xenova/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cuda → cuda | SmokeOnly | smoke | 24875.3 | null | null | 3.925 | null | 7724.8 | 0.0000 | 0.0000 |
| asr | `Xenova/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cuda → cuda | Qualified | quick | 22293.8 | 14205.2 | null | 0.580 | 6.45x | 8017.4 | 0.0132 | 0.0115 |
| asr | `Xenova/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cuda → cuda | Qualified | quick | 53817.6 | 76637.5 | null | 0.758 | null | 7619.7 | 0.0404 | 0.0184 |
| asr | `Xenova/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | cuda → none | Disqualified | smoke | null | null | null | null | null | 85.6 | null | null |
| asr | `Xenova/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | directml → none | Disqualified | smoke | null | null | null | null | null | 5874.4 | null | null |
| asr | `Xenova/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | directml → none | Disqualified | quick | null | null | null | null | null | 4526.4 | null | null |
| asr | `Xenova/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | directml → none | Disqualified | quick | null | null | null | null | null | 3970.3 | null | null |
| asr | `Xenova/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | trt-rtx → tensorrt-rtx | SmokeOnly | smoke | 175697.6 | null | null | 27.725 | null | 11573.2 | 0.0000 | 0.0000 |
| asr | `Xenova/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | trt-rtx → tensorrt-rtx | Qualified | quick | 139739.7 | 27376.3 | null | 1.118 | 3.35x | 9665.8 | 0.0132 | 0.0115 |
| asr | `Xenova/whisper-medium` | default | windows | AMD Ryzen 7 5700X3D 8-Core Processor | trt-rtx → tensorrt-rtx | Qualified | quick | 192294.2 | 109798.5 | null | 1.086 | null | 10439.7 | 0.0404 | 0.0184 |
| diarization | `cgus/diar_streaming_sortformer_4spk-v2.1-onnx` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| face-detection | `MediaPipe/blaze-face-full-range` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| face-landmarks | `MediaPipe/face-landmarks-detector` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| forced-alignment | `qwen3-forced-aligner-0.6b-q4-onnx` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| forced-alignment | `wav2vec2-lv60-espeak-cv-ft-onnx` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| lip-synthesis | `ByteDance/LatentSync-1.6` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| overlap-rescue | `tonythethompson/sepformer-whamr16k-onnx` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| separation | `audio-cpp/SAM-Audio-GGUF` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| separation | `csukuangfj/sherpa-onnx-spleeter-2stems` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| separation | `tonythethompson/sam-audio-small-onnx` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| separation | `tonythethompson/sam-audio-small-tv-onnx` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| speech-enhancement | `Rikorose/DeepFilterNet3` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| text-refinement | `tonythethompson/Qwen2.5-1.5B-Instruct` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| translation | `google/madlad400-3b-mt` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| translation | `microsoft/Phi-3.5-mini-instruct-onnx` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| translation | `microsoft/Phi-4-mini-instruct-onnx` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| translation | `microsoft/phi-4-onnx` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| translation | `onnx-community/opus-mt-en-de` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| translation | `onnx-community/opus-mt-en-es` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| translation | `onnx-community/opus-mt-en-fr` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| translation | `onnx-community/opus-mt-en-it` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| translation | `onnx-community/opus-mt-en-ROMANCE` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| translation | `onnx-community/opus-mt-es-en` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| translation | `Qwen/Qwen3-4B` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| translation | `Xenova/opus-mt-es-de` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| translation | `Xenova/opus-mt-es-fr` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| translation | `Xenova/opus-mt-es-it` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| tts | `onnx-community/chatterbox-multilingual-ONNX` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| tts | `onnx-community/chatterbox-ONNX` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| tts | `onnx-community/Kokoro-82M-v1.0-ONNX` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| tts | `ResembleAI/chatterbox-turbo-ONNX` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| tts | `tonythethompson/CosyVoice-300M-ONNX` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| tts | `tonythethompson/Qwen3-TTS-12Hz-0.6B-Base-ONNX` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| tts | `tonythethompson/Qwen3-TTS-12Hz-0.6B-CustomVoice-ONNX` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| tts | `tonythethompson/Qwen3-TTS-12Hz-1.7B-Base-ONNX` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| tts | `tonythethompson/Qwen3-TTS-12Hz-1.7B-CustomVoice-ONNX` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
| vad | `onnx-community/silero-vad` | default | — | — | — | Untested | — | null | null | null | null | null | null | null | null |
