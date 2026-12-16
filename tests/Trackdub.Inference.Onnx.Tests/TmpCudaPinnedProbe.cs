using Microsoft.ML.OnnxRuntime;
using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Onnx.Tests.Fixtures;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class TmpCudaPinnedProbe(ITestOutputHelper output)
{
    [Fact]
    public void Probe_native_cuda_pinned_resolution()
    {
        using var sessionOptions = new SessionOptions();
        try
        {
            using var cudaProviderOptions = new OrtCUDAProviderOptions();
            cudaProviderOptions.UpdateOptions(new Dictionary<string, string>
            {
                ["device_id"] = "0",
                ["enable_cuda_graph"] = "0",
            });
            sessionOptions.AppendExecutionProvider_CUDA(cudaProviderOptions);
        }
        catch (Exception ex)
        {
            output.WriteLine($"CUDA append failed: {ex.GetType().Name}: {ex.Message}");
            return;
        }

        byte[] model = MinimalOnnxBuilder.BuildModel("probe", gb =>
        {
            gb.AddInput("x", MinimalOnnxBuilder.ElemFloat, 1, 4);
            gb.AddOutput("y", MinimalOnnxBuilder.ElemFloat, 1, 4);
            gb.AddNode("Identity", ["x"], ["y"]);
        });

        InferenceSession session;
        try
        {
            session = new InferenceSession(model, sessionOptions);
        }
        catch (Exception ex)
        {
            output.WriteLine($"CUDA session creation failed: {ex.GetType().Name}: {ex.Message}");
            return;
        }

        using (session)
        {
            OrtEnv env = OrtEnv.Instance();
            IReadOnlyList<OrtEpDevice> devices = env.GetEpDevices();
            output.WriteLine($"EP devices: {devices.Count}");
            foreach (OrtEpDevice d in devices)
            {
                string desc;
                try
                {
                    OrtMemoryInfo? mem = d.GetMemoryInfo(OrtDeviceMemoryType.DEFAULT);
                    OrtMemoryInfo? hostMem = d.GetMemoryInfo(OrtDeviceMemoryType.HOST_ACCESSIBLE);
                    desc = $"default={(mem?.Name ?? "null")}/{mem?.Id.ToString() ?? "-"} host={(hostMem?.Name ?? "null")}/{hostMem?.Id.ToString() ?? "-"}";
                }
                catch (Exception ex)
                {
                    desc = $"error: {ex.Message}";
                }
                output.WriteLine($"  device: {desc}");
            }

            foreach (OrtMemoryInfo info in session.GetMemoryInfosForInputs())
            {
                output.WriteLine($"input mem: name={info.Name} id={info.Id}");
            }
            foreach (OrtMemoryInfo info in session.GetMemoryInfosForOutputs())
            {
                output.WriteLine($"output mem: name={info.Name} id={info.Id}");
            }

            OrtAllocator? resolved = PinnedHostAllocatorResolver.TryResolve(session);
            output.WriteLine($"resolver result: {(resolved is null ? "null" : $"non-null invalid={resolved.IsInvalid}")}");
            Assert.NotNull(resolved);
        }
    }
}
