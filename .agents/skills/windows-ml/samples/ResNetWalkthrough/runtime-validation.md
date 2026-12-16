# ResNet runtime validation

Runtime observations from running this sample are recorded in the shared Tier 3 evidence store: see [observations.md](../../trackdub/observations.md). That file defines the required fields (observer, reproduction count, cause confidence, status, acted on in) and the re-test obligations for each entry.

## Summary

- **O-8 to O-16 (2026-10-10 to 2026-10-15, Windows ML 2.4.89):** dynamic-batch shape-guard fix (confirmed), CPU baseline, DirectML inference, DirectML `--cache` original-model selection, TensorRT RTX catalog state and acquisition, uncached TensorRT RTX inference, canonical EP-name cache lookup fix (confirmed), TensorRT RTX cache reuse, and the PR #484 Release build with eight shape-guard cases.
- **O-19 (2026-12-16, Windows ML 2.6.93 / ORT 1.30.1):** Release build with zero warnings and errors on .NET SDK 11.0.101; no-argument usage returned exit code 2; CPU and explicitly selected DirectML inference exited 0 with the same top-five indices and scores within 0.0001 percentage point on `resnet50-v2-7.onnx` with a synthetic PNG.

## Scope and gaps

No semantic labels were evaluated. The 2026-12-16 runs (O-19) used `resnet50-v2-7.onnx` (SHA-256 `79102261…F31`, 102 MB) and a generated PNG without labeled accuracy evaluation; O-9 and O-10 used the 2026-10-10 image. ETW/operator placement, GPU utilization and latency benchmarks were not captured. OpenVINO, QNN, VitisAI, MIGraphX, AMDGPU and WebGPU were not run. TensorRT RTX inference, compilation and cache reuse were verified only on Windows ML 2.4.89 (O-13 to O-15), not on 2.6.93. These observations do not qualify any Trackdub pipeline stage. The original model and raw console logs remain in a local run directory outside the repository. For stronger placement evidence, use the [Windows ML logging procedure](https://learn.microsoft.com/windows/ai/new-windows-ml/logs).
