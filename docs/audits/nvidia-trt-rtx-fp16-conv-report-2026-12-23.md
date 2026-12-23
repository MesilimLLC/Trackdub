# FP16 convolution: `k_repacker` writes to a `cudaMallocAsync` buffer on another stream without synchronization

Filed on 2026-12-23 as [NVIDIA/TensorRT-RTX-EP-ABI#19](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/issues/19).
The text below is the report as filed.

A [follow-up comment](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/issues/19#issuecomment-7988363844)
describes a local provider fix that clears the errors and names a second affected
model, the DeepFilterNet3 encoder. Trackdub's results with that fix are in the
[FP16 audit](windows-fp16-conversion-2026-12-23.md#local-provider-fix-and-trackdub-retest).

## Summary

On the first inference of an FP16 convolution, the TensorRT-RTX runtime allocates a
9,728-byte buffer with `cudaMallocAsync` on the default stream. It then launches
`k_repacker`, which writes to that buffer, on a different, non-blocking stream. The
trace shows no event wait or stream synchronization between the two calls.

The CUDA programming guide says an allocation may be used from another stream only if
the access is guaranteed to occur after the allocation operation. Otherwise the
behavior is undefined.

Compute Sanitizer memcheck reports this as an invalid write. An ONNX model with one
FP16 `Conv` (16→16 channels, 3×3, stride 1) and synthetic weights reproduced it in
every run with default memcheck and provider settings. The equivalent FP32 model is
clean.

**Impact:** we have not seen a crash or wrong output without the sanitizer. A larger
FP16 model with the same pattern gave bit-identical outputs on the first and last of 50
inferences, close to the CPU results. The one-layer model also completed 50 inferences, but its output
values were not checked. The concern is that correct results depend on timing. It also
stops memcheck from being used on affected applications, because by default memcheck
destroys the CUDA context at the first error and inference then fails.

## Environment

| Component | Version |
|---|---|
| TensorRT-RTX EP ABI | 0.5.1, Windows x64, cu13 release package |
| TensorRT-RTX runtime | 1.8.1 (`tensorrt_rtx_1_8.dll` 1.8.1.40) |
| ONNX Runtime | 1.30.0 (`Microsoft.ML.OnnxRuntime` NuGet package) |
| GPU | GeForce RTX 5070, 12 GB, WDDM |
| Driver | 621.47 |
| OS | Windows 11, build 26300 |
| Compute Sanitizer | 2026.4.0.0 (build 39431206), CUDA Toolkit 13.5 |

Only this GPU, driver and OS were tested.

## Steps to reproduce

1. Put the three files from the end of this report in an empty folder.
2. Create the models and build the program (Python with `onnx` and `numpy`, .NET 11 SDK):

   ```powershell
   python make_model.py conv_fp16.onnx fp16 16 16 3 1 80 80
   python make_model.py conv_fp32.onnx fp32 16 16 3 1 80 80
   dotnet build -c Release -o out
   ```

3. Run memcheck on each model, using the path to the EP library from the release package:

   ```powershell
   $ep = "C:\path\to\onnxruntime_providers_nv_tensorrt_rtx.dll"
   compute-sanitizer --tool memcheck .\out\repro.exe $ep conv_fp16.onnx 1x16x80x80 3
   compute-sanitizer --tool memcheck .\out\repro.exe $ep conv_fp32.onnx 1x16x80x80 3
   ```

No provider options are needed.

**Expected:** 0 errors for both models.

**Actual:** the FP32 model reports 0 errors. The FP16 model reports 106 errors and the
first inference fails. The first 20 errors are invalid writes by `k_repacker`:

```text
========= Invalid __global__ write of size 2 bytes
=========     at k_repacker+0x630
=========     by thread (0,0,0) in block (0,0,0)
=========     Access to 0x22ec001400 is potentially made before memory is allocated
=========     and is inside the nearest allocation at 0x22ec001400 of size 9,728 bytes
```

The remaining errors appear to be consequences of memcheck destroying the context.

## API order

Nsight Systems trace of the same FP16 model, without the sanitizer. Stream 7 is the
default stream and stream 13 is non-blocking, so the default stream does not implicitly
synchronize with it. These are consecutive CUDA API calls:

| Time | Call | Stream |
|---|---|---|
| 0 ms | `cudaMallocAsync`, 9,728 bytes at `0x20f6001400` | 7 |
| 36.99 ms | `cuModuleLoadDataEx` | n/a |
| 37.42 ms | `cuLaunchKernel`, `k_repacker` | 13 |
| 37.54 ms | `cuLaunchKernel`, `k_conv_fp16_nhwc` | 13 |
| 37.59 ms | `cuLaunchKernelEx`, output cast | 13 |
| 37.65 ms | `cudaStreamSynchronize` | 13 |

Earlier in the same trace, a 4,992-byte `cudaMallocAsync` on stream 14 is followed by
`cudaEventRecord` on stream 14 and `cudaStreamWaitEvent` on stream 7. The trace
therefore does capture event waits, and the `k_repacker` buffer has none.

The FP32 trace has no `cudaMallocAsync` calls on the default stream and does not launch
`k_repacker`. In a larger model, the memcheck host backtrace places the launch inside
`tensorrt_rtx_1_8.dll`, and the nearest exported symbols are in cuDNN's namespace.

## What changes the result

Each row requested three inferences under memcheck. The runs with errors failed during
the first.

| Model or setting | Result |
|---|---|
| FP16, 16→16 channels, 3×3, stride 1 | 106 errors |
| FP32, same shape | 0 errors |
| FP16, same shape, stride 2 | 0 errors |
| FP16 with `enable_cuda_graph=0` | 106 errors |
| FP16 with `enable_cuda_graph=1` | 106 errors |
| FP16 with `--force-blocking-launches` | 108 errors |
| FP16 with `--track-stream-ordered-races no` | 0 errors |
| FP16 with `nv_use_sync_gpu_allocator=1` | 0 errors |

The first two rows were run with ONNX Runtime 1.30.0 from NuGet and with the 1.30.1
build that ships with Windows ML, with the same results. The other rows, the traces and
the 50-inference run used only the Windows ML build.

Turning off only the stream-ordered race check removes every error, which points to
allocation ordering rather than an out-of-bounds write.

We first saw this in a public face-detection model (SCRFD 500M, converted to FP16 at
640×640), where five buffers follow the same pattern: allocated on the default
stream, then written by `k_repacker` on stream 13 with no wait.

## Workaround and a separate failure

`nv_use_sync_gpu_allocator=1` avoids the errors on the one-layer model. On the larger
SCRFD model it works only together with `enable_cuda_graph=0`. With CUDA graphs on, or
with that option left unset, the first inference succeeds and the second fails:

```text
Myelin ([impl.cpp:2182: allocate_tensor] '288.1_95': run-time allocation failed (50)
```

This happens without the sanitizer, and with both the FP32 and FP16 versions of SCRFD,
so it looks like a separate bug. We can file it separately.

## Suggested fix

Allocate the buffer on the stream that runs `k_repacker`, or make that stream wait on an
event recorded after the allocation.

## Reproduction files

`make_model.py`

```python
import sys
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

# make_model.py <out.onnx> <fp16|fp32> <in_ch> <out_ch> <kernel> <stride> <height> <width>
out, precision = sys.argv[1:3]
ci, co, k, s, height, width = map(int, sys.argv[3:9])
half = precision == "fp16"
rng = np.random.default_rng(0)
weight = (rng.standard_normal((co, ci, k, k)) * 0.1).astype(np.float16 if half else np.float32)
bias = np.zeros(co, weight.dtype)
nodes = []
x, y = "input", "output"
if half:
    nodes.append(h.make_node("Cast", ["input"], ["x16"], to=T.FLOAT16))
    x, y = "x16", "y16"
nodes.append(h.make_node("Conv", [x, "W", "B"], [y], kernel_shape=[k, k], pads=[k // 2] * 4, strides=[s, s]))
if half:
    nodes.append(h.make_node("Cast", ["y16"], ["output"], to=T.FLOAT))
graph = h.make_graph(
    nodes, "conv",
    [h.make_tensor_value_info("input", T.FLOAT, [1, ci, height, width])],
    [h.make_tensor_value_info("output", T.FLOAT, [1, co, (height + 2 * (k // 2) - k) // s + 1, (width + 2 * (k // 2) - k) // s + 1])],
    [nh.from_array(weight, "W"), nh.from_array(bias, "B")])
model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
onnx.checker.check_model(model)
onnx.save(model, out)
```

`repro.csproj`

```xml
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net11.0</TargetFramework>
    <RuntimeIdentifier>win-x64</RuntimeIdentifier>
    <SelfContained>false</SelfContained>
    <Nullable>enable</Nullable>
    <ImplicitUsings>enable</ImplicitUsings>
  </PropertyGroup>
  <ItemGroup>
    <PackageReference Include="Microsoft.ML.OnnxRuntime" Version="1.30.0" />
  </ItemGroup>
</Project>
```

`Program.cs`

```csharp
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

// repro <EP dll> <model.onnx> <NxCxHxW> <runs> [provider_option=value ...]
int[] shape = args[2].Split('x').Select(int.Parse).ToArray();
OrtEnv env = OrtEnv.Instance();
env.RegisterExecutionProviderLibrary("NvTensorRTRTXExecutionProvider", args[0]);
OrtEpDevice[] devices = env.GetEpDevices().Where(d => d.EpName == "NvTensorRTRTXExecutionProvider").Take(1).ToArray();
if (devices.Length == 0) throw new InvalidOperationException("TensorRT RTX device not found.");

using var options = new SessionOptions();
options.AddSessionConfigEntry("session.disable_cpu_ep_fallback", "1");
options.AppendExecutionProvider(env, devices, args.Skip(4).Select(a => a.Split('=', 2)).ToDictionary(p => p[0], p => p[1]));
using var session = new InferenceSession(args[1], options);

float[] data = new float[shape.Aggregate(1, (a, b) => a * b)];
var random = new Random(0);
for (int i = 0; i < data.Length; i++) data[i] = random.NextSingle() * 2 - 1;
NamedOnnxValue[] feed = [NamedOnnxValue.CreateFromTensor(session.InputNames[0], new DenseTensor<float>(data, shape))];
for (int run = 0; run < int.Parse(args[3]); run++)
{
    using var results = session.Run(feed);
    Console.WriteLine($"run {run}: ok, {results.Count} outputs");
}
```
