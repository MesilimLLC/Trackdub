# Windows TensorRT RTX bundled repair evidence

The repair branch started at Trackdub main 079cc9e6. This run used an NVIDIA RTX 5070 with 12,227 MiB of VRAM, driver 621.47, native provider ABI 0.5.1 cu13, and TensorRT RTX 1.8.1.40. The recorded cases use independent processes, local model copies, and the default allocator. Elapsed times are observations.

## Verified changes

- The filtered CLI now reaches both starter pack catalogs. A filter for MADLAD returned separate trt-fp16 and quantized verdicts on an isolated cache with neither installed. The default command keeps its existing catalog.
- EP-context capture retries the source session once with capture disabled when the provider reports an empty serialized engine stream. The Parakeet matrix reproduced this error with a long model path regardless of runtime cache path length. Short model paths passed at both cache path lengths. The fix passed the strict Parakeet smoke on the previous failing long model path with an empty cache and on a fresh-process repeat. Each pass required the requested provider. The follow-up runs did not capture ORT node traces or establish EP-context reuse at the long path.
- Sortformer Windows automatic routing defers TensorRT RTX behind the other providers. CPU and TensorRT RTX ran the same 29.814-second PCM and the same speech-region list directly through the diarizer. CPU emitted 15 turns and RTX 7. An independent silence measurement identified 14 pauses of at least 180 ms at minus 35 dB. CPU marked speech at 0 of the 14 pause midpoints and RTX at 11. After trimming 100 ms from each pause edge, the predictions covered 0.402 seconds on CPU and 2.890 seconds on RTX out of 3.850 seconds of interior silence. The planner tests cover automatic Windows selection, soft and hard RTX preferences, and Linux priority.
- SepFormer production separation always pads or slices to 64,000 samples. Runtime, smoke and EP-context compilation now share that fixed TensorRT shape. The strict smoke passed. The production overlap-rescue adapter selected RTX and wrote two stems for 1-, 4- and 10-second two-voice inputs with an empty cache and in a fresh-process repeat. On the synthetic mixture the permutation-invariant SI-SDR scores matched CPU within 0.01 dB. Both providers scored below the input mixture. The fallback smoke message now includes the session bootstrap reason.

## SepFormer overlap-rescue qualification

The manifest-matching separation export uses a fixed `mix:1x64000` profile. The recorded speech fixture combined independently available source recordings from the repository. The paired scores use permutation-invariant SI-SDR in dB.

| Clip duration | Input mixture | CPU | TensorRT RTX |
| --- | ---: | ---: | ---: |
| 1 second | -0.146 | -0.222 | -0.222 |
| 4 seconds | -0.033 | 2.585 | 2.585 |
| 10 seconds | 0.032 | 2.451 | 2.452 |

The comparison used a 0.5 dB maximum difference from CPU across all three lengths and improvement over the mixture on 4 and 10 seconds. The 1-second case was a parity check. Both stems were written for each run. The adapter reported possible source permutation ambiguity on the four-second clip, consistent with the manifest caveat for source identity. Region overlap rescue separates an already selected region and does not invoke the optional OSD graph. A four-second ORT profile recorded two fused `NvTensorRTRTXExecutionProvider` kernel events, one for each chunk. CUDA Compute Sanitizer memcheck reported zero errors on the same four-second clip with the default allocator. Fresh-process repeats succeeded. Engine cache reuse was not instrumented.

The Windows planner now prefers RTX for this overlap-rescue route when it is available. A headless production-composition run on the RTX 5070 used an isolated model cache and the existing NVIDIA provider license setting. With no execution provider override, the planner selected RTX and the routed engine wrote both stems. Their hashes matched the fixed-provider run. Planner regressions cover unavailable RTX, explicit DirectML, Linux CUDA priority and a Windows configuration offering QNN and DirectML.

## Release verification

The Windows Release CLI built with warnings treated as errors. The three Release suites completed with zero failures.

| Suite | Passed | Skipped |
| --- | ---: | ---: |
| Trackdub.Inference.Tests | 1,750 | 63 |
| Trackdub.Inference.Onnx.Tests | 1,995 | 28 |
| Trackdub.Composition.Tests | 1,157 | 40 |

## Original non-passing targets

The earlier sweep counted 30 non-passing targets. Its model-specific results and the partial reruns here have different coverage. Counts below reconcile to 30.

| Targets | Count | Current evidence and remaining work |
| --- | ---: | --- |
| Chatterbox standard and multilingual | 2 | Prior PR #826 changes specialize batch size and decoder profiles. The earlier multilingual candidate cleared two parser errors then timed out building a session. The current candidate still needs bounded standard and multilingual production synthesis and usable audio before promotion. |
| Qwen3-ASR 0.6B | 1 | This branch's isolated cold smoke timed out after the 240-second watchdog. Native logs showed inconsistent kMIN and kMAX shapes. The existing encoder profile is bounded and the decoders use implicit profiles. Direct inspection of the bundled export found dynamic batch, prompt length and audio length in decoder init, and dynamic batch and KV length in decoder step. An isolated bounded RTX decoder-init session loaded in 162.54 seconds and produced three outputs at each of four synthetic input sizes from 16 to 379 prompt tokens and from 1 to 364 audio tokens. A separate bounded RTX decoder-step session loaded in 90.37 seconds and returned three outputs at each of five synthetic past lengths from 16 to 739. The two observed isolated build times sum to 252.91 seconds before the encoder. The stock full smoke's watchdog is 240 seconds. Full routed decoding and labeled transcripts are still required before promotion. |
| SepFormer | 1 | The shape repair passes strict smoke and production adapter execution. The Windows production overlap-rescue route is qualified on the RTX 5070. See the evidence below. |
| Wav2Vec2 alignment | 1 | This branch's smoke fell back to DirectML after failing to build a fused TensorRT RTX engine. Production alignment currently creates CPU sessions. Representative convolution input bounds and labeled production alignment remain to be verified. |
| CosyVoice 300M | 1 | Earlier RTX evidence covered the text encoder. The full flow and vocoder path still needs per-graph placement and output evidence. |
| Chatterbox Turbo, Silero, Qwen forced alignment | 3 | Prior blockers were the bundled Turbo attention operator, Silero conditional graph shape inference, and Qwen aligner quantization with UInt8 zero points. Each needs a compatible export and isolated execution before production testing. |
| Whisper GenAI tiny through large-v3, Qwen2.5 1.5B Instruct, Phi-4 mini | 7 | The guard remains for the audited export and runtime combinations with prior native process crashes. Provider-targeted exports and a matching GenAI runtime need an isolated rerun. |
| MADLAD quantized and OPUS-MT EN→ES/FR/DE/IT/ROMANCE and ES→EN/FR/DE/IT | 10 | The earlier audit identified native import failures on the bundled exports. MADLAD's working trt-fp16 route is a separate variant. Qualify alternate exports with the matching encoder and cached and uncached decoder paths. |
| Qwen3-ASR 1.7B, Qwen3-TTS 1.7B Base and CustomVoice, LatentSync | 4 | Earlier admission failures require a smaller compatible export or a larger supported GPU. LatentSync also needs compatible attention and a full video test. |

The automatic Parakeet stage trial was stopped after the cloned project attempted model provisioning. The fixed long-path strict smoke is the new hardware evidence for Parakeet. The original production audits cover separate explicitly selected passes for Parakeet, Spleeter, MADLAD trt-fp16, Whisper-small ONNX and mixed-placement DeepFilterNet. Automatic production execution, the other Whisper ONNX sizes, the intermittent large-v3 cold OOM, Nemotron streaming output, complete Qwen3-TTS 0.6B bundles, the face-model variants, Kokoro and SAM-Audio remain separate qualification work.
