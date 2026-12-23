import onnx
p=r"D:\Trackdub\model-cache\onnx-community\chatterbox-multilingual-ONNX\onnx\conditional_decoder.onnx"
m=onnx.load(p,load_external_data=False)
print("opsets",[(x.domain,x.version) for x in m.opset_import])
for x in m.graph.input:
 print("INPUT",x.name,str(x.type))
for n in m.graph.node:
 if n.op_type == "If":
  print("IF",n.name,list(n.input),list(n.output))
  for a in n.attribute:
   print("BRANCH",a.name,"OUTPUT",str(a.g.output))
   for s in a.g.node: print(s.op_type,s.name,list(s.input),list(s.output))
  for nn in m.graph.node:
   if any(v in nn.input for v in n.output): print("CONSUMER",nn.op_type,nn.name,list(nn.input),list(nn.output))
