import importlib.util,pathlib,os,onnx
root=pathlib.Path(r"D:\Temp\td-chatterbox-batch1-60d24d7d")
spec=importlib.util.spec_from_file_location("runner",root/"run-placement-audit.py")
r=importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
r.prepare()
models=r.isolated_models(pathlib.Path(r"D:\Temp\tdp-cb1-60d24d7d\1a7c0fb3"),["tts-chatterbox-multilingual"])
p=models/"onnx-community/chatterbox-multilingual-ONNX/onnx/conditional_decoder.onnx"
m=onnx.load(p,load_external_data=False)
count=0
for v in m.graph.input:
 for d in v.type.tensor_type.shape.dim:
  if d.dim_param=="batch_size":
   d.dim_value=1
   count+=1
assert count==3,count
stage=p.with_suffix(".batch1.tmp")
onnx.save(m,stage)
os.replace(stage,p)
print("Specialized batch=1 on",count,"inputs:",p)
