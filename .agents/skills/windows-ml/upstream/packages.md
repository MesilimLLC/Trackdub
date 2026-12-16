# NuGet package facts

Tier 2. Observed in package contents and nuspec metadata, not stated on Microsoft Learn. Each fact holds for the package version named. Re-inspect the package after any version change, because names, layouts and dependencies can move.

Checked 2026-10-10; re-verified and extended 2026-12-16 in the local NuGet global-packages cache.

## Microsoft.Windows.AI.MachineLearning 2.4.89

- Native: `runtimes/win-x64/native/onnxruntime.dll` (product version `1.27.20260711.1.7b7c0e2`), `DirectML.dll`, `Microsoft.Windows.AI.MachineLearning.dll`.
- Managed: `lib/net8.0-windows10.0.17763.0/Microsoft.ML.OnnxRuntime.dll` (assembly version `0.0.0.0`) and `Microsoft.Windows.AI.MachineLearning.Projection.dll`. The package therefore ships its own managed ORT API, built to match its native ORT.
- **Consequence.** A project that also references a stock `Microsoft.ML.OnnxRuntime*` package brings in two competing copies of `Microsoft.ML.OnnxRuntime.dll`. These package files don't say which copy wins the build, so check the output folder.
- Runtime dependency: `System.Numerics.Tensors`.

## Microsoft.Windows.AI.MachineLearning 2.6.93

- Current stable release on 2026-12-16. Nuspec states it includes ONNX Runtime `1.30.1`, minimum OS Windows 10 19H1 (Build 18362), and the `net8.0-windows10.0.17763` target group depends on `System.Numerics.Tensors` `9.0.0`.
- Native (win-x64): `runtimes/win-x64/native/onnxruntime.dll` (product version `1.30.1.20261030.2.1ef9e54`), `DirectML.dll`, `Microsoft.Windows.AI.MachineLearning.dll`; `win-arm64` and `win-arm64ec` native folders are also present.
- Managed: `lib/net8.0-windows10.0.17763.0/Microsoft.ML.OnnxRuntime.dll` and `Microsoft.Windows.AI.MachineLearning.Projection.dll`; `lib/net6.0-windows10.0.17763.0/Microsoft.Windows.AI.MachineLearning.Projection.dll` is also present.
- **Consequence.** Same layout as 2.4.89: the package ships its own managed ORT API, so the competing-copy caution above still applies.

## Microsoft.ML.OnnxRuntimeGenAI.WinML 0.17.1

- Native (win-x64): `onnxruntime-genai.dll` and `onnxruntime-genai-cuda.dll`. It carries no `onnxruntime.dll`; it uses Windows ML's.
- Nuspec dependencies: `Microsoft.ML.OnnxRuntimeGenAI.Managed` `0.17.1`, and `Microsoft.Windows.AI.MachineLearning` `2.1.1` (a NuGet minimum, inclusive).
- **Consequence.** Without a direct reference to a newer Windows ML package, NuGet resolves the lowest version allowed, 2.1.1, which ships ORT 1.24.6 according to the Learn version table. Pin Windows ML explicitly. Read `requested`/`dependencies` in `packages.lock.json`; registry tools that report a "resolved latest" version can mislead.

## Microsoft.ML.OnnxRuntimeGenAI.WinML 0.18.0 to 0.20.0

- Newer versions exist in the local cache; latest observed on 2026-12-16 is `0.20.0`.
- `0.20.0` keeps the same native layout (`win-arm64` and `win-x64` each contain `onnxruntime-genai.dll` and `onnxruntime-genai-cuda.dll`, no `onnxruntime.dll`) and its nuspec still depends on `Microsoft.ML.OnnxRuntimeGenAI.Managed` `0.20.0` and `Microsoft.Windows.AI.MachineLearning` `2.1.1`.
- **Consequence.** The same explicit Windows ML pin and competing-`onnxruntime.dll` checks still apply. Learn's reviewed GenAI page does not document mixing GenAI package flavors, so inspect package contents and the output folder before adding another flavor.

## Microsoft.ML.OnnxRuntime.Gpu.Windows 1.30.0

- The `runtimes/` folder contains `win-x64` only. There is no `win-arm64` CUDA build.
