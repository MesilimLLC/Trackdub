"""Export the pinned Falcon small graph for developer-only overlap evaluation."""
import argparse
import pathlib, sys, json, hashlib, types, subprocess
import numpy as np
import torch
import torch.nn.functional as F
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', type=pathlib.Path, required=True)
parser.add_argument('--weights', type=pathlib.Path, required=True)
parser.add_argument('--output', type=pathlib.Path, required=True)
parser.add_argument('--fixture-audio', type=pathlib.Path)
parser.add_argument('--fixture-mouth', type=pathlib.Path)
args = parser.parse_args()
if bool(args.fixture_audio) != bool(args.fixture_mouth):
    parser.error('Supply both optional fixture audio and mouth data, or neither.')
source = args.source.resolve(strict=True)
weights = args.weights.resolve(strict=True)
revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
if revision != '398f92215b13476e5a11c9dd583dd6f8b32483b5':
    raise ValueError('Unexpected Falcon source revision')
if subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
    raise ValueError('Falcon tracked source must be clean')
with weights.open('rb') as stream:
    weight_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
if weight_hash != 'a1888b5a3484a38a68c42d1a0e73334b1f2e7924c6e6444b2cfdd27becce928c':
    raise ValueError('Unexpected Falcon checkpoint SHA-256')
sys.path.insert(0, str(source / 'studio'))
from falcon_runtime import FalconRuntime, preprocess_mouth
runtime = FalconRuntime('small', weights).load('cpu')
enc=runtime.audio_model.encoder
dec=runtime.audio_model.decoder
win=enc.win
hop=enc.hop_length
n=32000
assert win==256 and hop==128 and n%hop==0
phase=2*np.pi*np.arange(win//2+1)[:,None]*np.arange(win)[None,:]/win
cos=torch.from_numpy(np.cos(phase).astype('float32'))
sin=torch.from_numpy(np.sin(phase).astype('float32'))
window=enc.window
enc.register_buffer('real_dft',(cos*window)[:,None,:])
enc.register_buffer('imag_dft',(-sin*window)[:,None,:])
weights=torch.full((win//2+1,1),2/win)
weights[0]=weights[-1]=1/win
dec.register_buffer('inverse_dft',torch.cat((cos*weights,-sin*weights),dim=0)[:,None,:]*window)
frame_count=n//hop+1
denom=F.conv_transpose1d(torch.ones(1,1,frame_count),window.square().reshape(1,1,-1),stride=hop)
dec.register_buffer('ola_denom',denom[:,:,win//2:win//2+n])
class Graph(torch.nn.Module):
    def __init__(self,r):
        super().__init__()
        self.audio=r.audio_model
        self.video=r.video_model
    def forward(self,mix,mouth):
        return self.audio(mix,self.video(mouth))[:,0,:]
graph=Graph(runtime)
rng=np.random.default_rng(17)
inputs=[(torch.from_numpy((rng.standard_normal((1,n))*.06).astype(np.float32)),preprocess_mouth(rng.integers(0,255,(50,96,96),dtype=np.uint8))) for _ in range(3)]
# Optional real control; synthetic inputs are only numerical checks.
if args.fixture_audio:
    from scipy.io import wavfile
    rate, pcm = wavfile.read(args.fixture_audio)
    if rate != 16000 or pcm.ndim != 1 or pcm.dtype != np.int16 or len(pcm) < n:
        raise ValueError('Expected 16 kHz mono PCM16 fixture of at least 2 seconds')
    actual = pcm.astype(np.float32) / 32768.0
    crops = np.load(args.fixture_mouth, allow_pickle=False)
    if crops.dtype != np.uint8 or crops.ndim != 3 or crops.shape[1:] != (96, 96) or len(crops) < 50:
        raise ValueError('Expected at least 50 96x96 uint8 mouth crops')
    inputs.append((torch.from_numpy(actual[:n].reshape(1,n).copy()), preprocess_mouth(crops[:50])))
with torch.inference_mode(): refs=[graph(*x).numpy() for x in inputs]
def encode(self,x):
    x=F.pad(x.reshape(1,1,-1),(win//2,win//2),mode='reflect')
    r=F.conv1d(x,self.real_dft,stride=hop)
    i=F.conv1d(x,self.imag_dft,stride=hop)
    return self.conv(torch.stack((r,i,(r*r+i*i+self.eps).sqrt()),1).transpose(2,3).contiguous())
def decode(self,x,input_shape):
    x=x.reshape(1,self.in_chan,*x.shape[-2:])
    if self.causal: x=F.pad(x,(0,0,self.kernel_size-1,0))
    x=self.decoder(x)
    if self.causal: x=x[:,:,:-self.padding,:]
    spec=torch.cat((x[:,0],x[:,1]),-1).transpose(1,2).contiguous()
    out=F.conv_transpose1d(spec,self.inverse_dft,stride=hop)[:,:,win//2:win//2+n]/self.ola_denom
    return out
enc.forward=types.MethodType(encode,enc)
dec.forward=types.MethodType(decode,dec)
out=args.output; out.mkdir(parents=True, exist_ok=False)
with torch.inference_mode(): patched=[graph(*x).numpy() for x in inputs]
errors=[float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-9)) for a,b in zip(refs,patched)]
print('DFT parity',errors,flush=True)
if max(errors)>.01: raise RuntimeError("DFT parity beyond 1 percent")
for i,(x,y) in enumerate(zip(inputs,refs)): np.savez(out/f'reference-{i}.npz',mix=x[0].numpy(),mouth=x[1].numpy(),target=y)
with torch.no_grad():
    torch.onnx.export(graph,inputs[0],str(out/'model.onnx'),input_names=['mix','mouth'],output_names=['target'],opset_version=17,dynamo=False)
import onnx
onnx.checker.check_model(str(out/'model.onnx'))
report={'model':'falcon','sourceRevision':revision,'checkpointSha256':weight_hash,'dftRelativeRmsErrors':errors,'sha256':hashlib.sha256((out/'model.onnx').read_bytes()).hexdigest(),'size':(out/'model.onnx').stat().st_size,'status':'GraphCheckedNotRuntimeQualified'}
(out/'export-report.json').write_text(json.dumps(report,indent=2))
print(report,flush=True)

