using Microsoft.ML.OnnxRuntime;
using Trackdub.Inference.Onnx.CosyVoice;
using Trackdub.Inference.Onnx.Tests.Fixtures;

namespace Trackdub.Inference.Onnx.Tests.CosyVoice;

public sealed class CosyVoiceFlowMatchingTests
{
    [Fact]
    public void Solve_MatchesReferenceEulerCfgTrajectoryAcrossAllSteps()
    {
        const int channels = CosyVoiceConstants.MelBins;
        const int melLength = 4;
        int slice = channels * melLength;

        var mu = new float[slice];
        var cond = new float[slice];
        var speaker = new float[channels];
        for (int i = 0; i < slice; i++)
        {
            mu[i] = 0.1f * ((i % 7) - 3);
            cond[i] = 0.05f * ((i % 5) - 2);
        }

        for (int c = 0; c < channels; c++)
        {
            speaker[c] = 0.02f * (c % 4);
        }

        byte[] modelBytes = BuildFlowEstimatorModel(channels, melLength);
        using var estimator = new InferenceSession(modelBytes);

        float[] actual = CosyVoiceFlowMatching.Solve(
            estimator, mu, melLength, speaker, cond, CancellationToken.None);

        float[] expected = ComputeReferenceTrajectory(channels, melLength, mu, cond, speaker);

        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], actual[i], 1e-4f);
        }
    }

    private static float[] ComputeReferenceTrajectory(
        int channels,
        int melLength,
        float[] mu,
        float[] cond,
        float[] speaker)
    {
        int slice = channels * melLength;
        var x = new float[slice];
        var random = new Random(0);
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (float)((random.NextDouble() * 2d) - 1d);
        }

        Span<float> tSpan = stackalloc float[CosyVoiceConstants.CfmSteps + 1];
        for (int i = 0; i < tSpan.Length; i++)
        {
            tSpan[i] = 1f - (float)Math.Cos((i / (float)CosyVoiceConstants.CfmSteps) * 0.5d * Math.PI);
        }

        float dt = tSpan[1] - tSpan[0];
        float t = tSpan[0];
        float cfg = CosyVoiceConstants.CfmCfgRate;

        for (int step = 1; step < tSpan.Length; step++)
        {
            for (int c = 0; c < channels; c++)
            {
                for (int m = 0; m < melLength; m++)
                {
                    int idx = (c * melLength) + m;
                    float guided = x[idx] + mu[idx] + cond[idx] + t + speaker[c];
                    float unguided = x[idx] + t;
                    float dPhi = ((1f + cfg) * guided) - (cfg * unguided);
                    x[idx] += dt * dPhi;
                }
            }

            t += dt;
            if (step < tSpan.Length - 1)
            {
                dt = tSpan[step + 1] - tSpan[step];
            }
        }

        return x;
    }

    private static byte[] BuildFlowEstimatorModel(int channels, int melLength) =>
        MinimalOnnxBuilder.BuildModel("cosyvoice-flow-estimator", gb =>
        {
            gb.AddInput("x", MinimalOnnxBuilder.ElemFloat, 2, channels, melLength);
            gb.AddInput("mask", MinimalOnnxBuilder.ElemFloat, 2, 1, melLength);
            gb.AddInput("mu", MinimalOnnxBuilder.ElemFloat, 2, channels, melLength);
            gb.AddInput("t", MinimalOnnxBuilder.ElemFloat, 2);
            gb.AddInput("spks", MinimalOnnxBuilder.ElemFloat, 2, channels);
            gb.AddInput("cond", MinimalOnnxBuilder.ElemFloat, 2, channels, melLength);
            gb.AddOutput("output", MinimalOnnxBuilder.ElemFloat, 2, channels, melLength);

            gb.AddInt64Initializer("t_shape", [3], [2, 1, 1]);
            gb.AddInt64Initializer("spks_shape", [3], [2, channels, 1]);

            gb.AddNode("Add", ["x", "mu"], ["sum1"]);
            gb.AddNode("Add", ["sum1", "cond"], ["sum2"]);
            gb.AddNode("Mul", ["sum2", "mask"], ["masked"]);
            gb.AddNode("Reshape", ["t", "t_shape"], ["t3d"]);
            gb.AddNode("Add", ["masked", "t3d"], ["with_t"]);
            gb.AddNode("Reshape", ["spks", "spks_shape"], ["spks3d"]);
            gb.AddNode("Add", ["with_t", "spks3d"], ["output"]);
        });
}
