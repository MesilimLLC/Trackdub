using System.Globalization;
using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Inference.Onnx.FaceAnalysis;
using Trackdub.Inference.Onnx.LipSynthesis;
using Trackdub.Inference.Onnx.Runtime;

string bundle=args[0],clip=args[1],output=Path.GetFullPath(args[2]),detectorPath=args[3],landmarksPath=args[4];
int shift=args.Length>5?int.Parse(args[5]):0;
int width=args.Length>7?int.Parse(args[7],CultureInfo.InvariantCulture):1280;
int height=args.Length>8?int.Parse(args[8],CultureInfo.InvariantCulture):720;
const int res=256;
if(width<=0||height<=0||(long)width*height>16_777_216)throw new ArgumentException("Invalid bounded frame dimensions.");
Directory.CreateDirectory(output);
string staging=Path.Combine(output,"staging-frames");
CancellationToken ct=CancellationToken.None;
WindowsCudaRuntimeDiscovery.EnsureCudaRuntimeDiscoverable();
var source=Directory.GetFiles(Path.Combine(clip,"frames"),"frame_*.rgba").Order().ToArray();
float[] keep=File.ReadAllBytes(Path.Combine(clip,"keep-mask.bin")).Select(x=>x/255f).ToArray();
var extractor=new NoExtractor();
var detector=new BlazeFaceOnnxFaceDetector(extractor,()=>detectorPath,null);
var landmarks=new MediaPipeFaceLandmarkProvider(detector,extractor,()=>landmarksPath,null);
LipSynthesisFaceAnchor? anchor = null;
if (args.Length > 9 && args[9] != "none")
{
    if(args[6]!="none")throw new ArgumentException("Choose a manual pixel box or an explicitly selected anchor file, not both.");
    anchor=JsonSerializer.Deserialize<LipSynthesisFaceAnchor>(File.ReadAllText(args[9]),new JsonSerializerOptions{PropertyNameCaseInsensitive=true})
        ?? throw new InvalidDataException("Missing selected anchor in file.");
    var first=new TurnFrame(File.ReadAllBytes(source[0]),width,height);
    if(!LatentSyncApprovedFaceTrack.TryResolveAnchor(anchor,first,out _))
        throw new InvalidDataException("Selected anchor does not match the decoded first frame.");
    var candidates=await detector.DetectCandidatesAsync(first,ct);
    File.WriteAllText(Path.Join(output,"manual-anchor.json"),JsonSerializer.Serialize(new {anchor,candidates,
        scope="Explicit developer-selected discovery candidate, not automatic speaker attribution."},
        new JsonSerializerOptions{WriteIndented=true}));
}
else if (args.Length > 6 && args[6] != "none")
{
    double[] box = args[6].Split(',').Select(v => double.Parse(v, CultureInfo.InvariantCulture)).ToArray();
    if (box.Length != 4) throw new ArgumentException("Anchor must be x,y,width,height in first-frame pixels.");
    byte[] first = File.ReadAllBytes(source[0]);
    anchor = new LipSynthesisFaceAnchor(box[0]/width, box[1]/height, box[2]/width, box[3]/height,
        Convert.ToHexString(SHA256.HashData(first)));
    var candidates = await detector.DetectCandidatesAsync(new TurnFrame(first,width,height),ct);
    File.WriteAllText(Path.Join(output,"manual-anchor.json"),JsonSerializer.Serialize(new {anchor,candidates,
        scope="Manual developer selection on the inspected first frame, not automatic speaker attribution."},
        new JsonSerializerOptions{WriteIndented=true}));
}
float[] samples=LatentSyncWavAudioReader.ReadMono16Khz(File.ReadAllBytes(Path.Combine(clip,"speech-16k.wav")));
string unet=Directory.GetFiles(bundle,"*unet*.onnx").Single();
var result=await LatentSyncVideoTurnPipeline.RunAsync(new FrameExtractionResult(Path.Combine(clip,"frames"),width,height,source.Length,25),
    samples,keep,res,16,detector,landmarks,
    ()=>{using var opts=new SessionOptions{IntraOpNumThreads=2,InterOpNumThreads=1};return new InferenceSession(Path.Combine(bundle,"whisper_encoder.onnx"),opts);},
    phase=>LatentSyncNativeCudaSessions.Open(phase switch{
        LatentSyncTemporalTurnRunner.Phase.Encoder=>Path.Combine(bundle,"vae_encoder.onnx"),
        LatentSyncTemporalTurnRunner.Phase.Denoiser=>unet,
        LatentSyncTemporalTurnRunner.Phase.Decoder=>Path.Combine(bundle,"vae_decoder.onnx"),
        _=>throw new InvalidOperationException()},phase,0,Path.Combine(output,phase.ToString())),
    staging,25+shift,2026,ct,anchor);
if(!result.Completed)
{
    var skipped=new {scope="private development pilot",status="skipped",result.SkipReason,result.Frames,acceptedFrames=result.Observations.Count,anchor};
    File.WriteAllText(Path.Combine(output,"turn-report.json"),JsonSerializer.Serialize(skipped,new JsonSerializerOptions{WriteIndented=true}));
    Console.WriteLine(JsonSerializer.Serialize(skipped));
    return;
}
var changes=new List<object>();
for(int i=0;i<source.Length;i++){
    byte[] raw=File.ReadAllBytes(source[i]),repaired=File.ReadAllBytes(Path.Combine(staging,Path.GetFileName(source[i])));
    int modified=0,protectedPixels=0,violations=0,alphaChanges=0;
    // Independent readback check against all non-target detected boxes, not only
    // the mask math. This does not claim protection of an undetected face.
    FaceRegion[] otherFaces = anchor is null ? [] : (await detector.DetectCandidatesAsync(new TurnFrame(raw,width,height),ct))
        .Where(d => d.PrimaryFace != result.Observations[i].Region && d.PrimaryFace is not null)
        .Select(d => d.PrimaryFace!).ToArray();
    int otherFacePixels=0,otherFaceChanges=0;
    for(int y=0;y<height;y++)for(int x=0;x<width;x++){
        int o=((y*width)+x)*4;
        Vector2 a=Vector2.Transform(new(x,y),result.Observations[i].Transform);
        bool outside=a.X<0||a.Y<0||a.X>res-1||a.Y>res-1;
        if(!outside){
            int ax=(int)a.X,ay=(int)a.Y,ar=Math.Min(ax+1,res-1),ab=Math.Min(ay+1,res-1);
            outside=keep[(ay*res)+ax]>=1f&&keep[(ay*res)+ar]>=1f&&keep[(ab*res)+ax]>=1f&&keep[(ab*res)+ar]>=1f;
        }
        bool diff=!repaired.AsSpan(o,3).SequenceEqual(raw.AsSpan(o,3));
        if(outside){protectedPixels++;if(diff)violations++;}
        if(diff)modified++;
        if(repaired[o+3]!=raw[o+3])alphaChanges++;
    }
    foreach (var b in otherFaces)
    {
        int x0=Math.Max(0,(int)Math.Floor(b.X-(b.Width*.1))),x1=Math.Min(width-1,(int)Math.Ceiling(b.X+(b.Width*1.1)));
        int y0=Math.Max(0,(int)Math.Floor(b.Y-(b.Height*.1))),y1=Math.Min(height-1,(int)Math.Ceiling(b.Y+(b.Height*1.1)));
        for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++)
        {
            int o=((y*width)+x)*4;
            otherFacePixels++;
            if(!repaired.AsSpan(o,4).SequenceEqual(raw.AsSpan(o,4)))otherFaceChanges++;
        }
    }
    if(violations!=0||alphaChanges!=0||modified==0||otherFaceChanges!=0)throw new InvalidDataException($"frame {i}: protected pixel failure");
    changes.Add(new{frame=i,protectedPixels,modified,violations,alphaChanges,otherFacePixels,otherFaceChanges,otherFaces});
}
string final=Path.Combine(output,"repaired-frames");Directory.Move(staging,final);
var observations=result.Observations.Select((x,i)=>new{frame=i,x.IntersectionOverUnion,x.Region,x.Yaw,x.Pitch,x.Roll,mouth=new[]{x.AlignedMouth.X,x.AlignedMouth.Y},transform=new[]{x.Transform.M11,x.Transform.M12,x.Transform.M21,x.Transform.M22,x.Transform.M31,x.Transform.M32}});
var report=new{scope="actual LatentSyncVideoTurnPipeline and staged managed runner using stock native CUDA worker assembly; not production app or quality qualification",shift,anchor,result.TrackingSeconds,result.WhisperSeconds,result.Synthesis,observations,changes};
File.WriteAllText(Path.Combine(output,"turn-report.json"),JsonSerializer.Serialize(report,new JsonSerializerOptions{WriteIndented=true}));
Console.WriteLine(JsonSerializer.Serialize(new{result.TrackingSeconds,result.WhisperSeconds,result.Synthesis,shift,protectedViolations=0}));
sealed class NoExtractor:IVideoFrameExtractor{
    public Task<FrameExtractionResult> ExtractTurnFramesAsync(string path,double start,double end,string output,CancellationToken ct)=>throw new InvalidOperationException("The staged pilot already has raw frames.");
}
