namespace Trackdub.Inference.Onnx.FaceAnalysis;

/// <summary>MediaPipe face mesh indices. Left and right are as seen in the image.</summary>
internal static class FaceMeshTopology
{
    public const int ForeheadTop = 10;
    public const int Chin = 152;
    public const int FaceSideLeft = 234;
    public const int FaceSideRight = 454;
    public const int EyeOuterLeft = 33;
    public const int EyeOuterRight = 263;
    public const int MouthCornerLeft = 61;
    public const int MouthCornerRight = 291;
}
