"""Pack two pinned OpenCV Zoo graphs for the fixed, local SIMD interpreter."""
import hashlib, json, struct, sys
from pathlib import Path

import numpy as np
import onnx

zoo = Path(sys.argv[1])
out = Path(sys.argv[2])
data = bytearray()
blocks = []
base = 131072
cursor = base

def block(arr, quantize=False):
    global cursor
    ptr = cursor
    arr = np.asarray(arr, dtype=np.float32)
    cursor += 4 * arr.size
    if quantize:
        # Per-output weight quantization, with the channel axis innermost.
        scale = np.maximum(1e-12, np.max(abs(arr), axis=0) / 127)
        value = np.rint(arr / scale).clip(-127,127).astype('i1')
        data.extend(scale.astype('<f4').tobytes())
        data.extend(value.tobytes())
    else:
        value = arr.astype('<f2')
        assert np.isfinite(value).all()
        data.extend(value.tobytes())
    blocks.append([int(arr.size), int(arr.shape[-1]) if quantize else 0])
    return ptr

def graph(file, digest, size, detector):
    path = zoo / file
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    g = onnx.load(path).graph
    weights = {v.name:onnx.numpy_helper.to_array(v) for v in g.initializer}
    if not detector and len(sys.argv)>3:
        custom = np.load(sys.argv[3],allow_pickle=False)
        for key in ['weight','bias']:
            assert custom[key].shape == weights['fc.'+key].shape

    # The two graphs share one scratch arena. Reuse a span only after its
    # final consumer. Activations use HWC, flatten/transpose nodes are views.
    start = 6*1024*1024
    spans = {}
    def reserve(s,c,step):
        length = s*s*c*4
        p = start
        for old, (end, death) in sorted(spans.items()):
            if death<step: continue
            if p+length<=old: break
            p=end
        assert p+length<=16777216
        spans[p]=(p+length,step)
        return p
    entry = reserve(size,3,-1)
    lookup = {g.input[0].name:(entry,size,3)}
    last = {key:i for i,n in enumerate(g.node) for key in n.input}
    for val in g.output: last[val.name]=9999
    spans[entry]=(spans[entry][0],last[g.input[0].name])
    ops = []
    sigmoid = set()
    features = None
    for i,n in enumerate(g.node):
        x,s,c = lookup[n.input[0]]
        dest = n.output[0]
        attr = {a.name:onnx.helper.get_attribute_value(a) for a in n.attribute}
        op = n.op_type
        if op in ('Reshape','Flatten','Transpose','Sigmoid'):
            if op=='Transpose': assert attr['perm']==[0,2,3,1]
            if op=='Sigmoid' or n.input[0] in sigmoid: sigmoid.add(dest)
            y=x
        elif op in ('Conv','Gemm'):
            w = weights[n.input[1]]
            if op=='Gemm':
                assert s==1 and attr['transB']==1
                features=x
                w=w[:,:,None,None]
            co,ci,k,_ = w.shape
            stride = attr.get('strides',[1])[0]
            pad = attr.get('pads',[0])[0]
            next_size = (s+2*pad-k)//stride+1
            assert ci==c or ci==1 and co==c
            y = reserve(next_size,co,i)
            b = block(weights[n.input[2]])
            if k==1:
                assert stride==1 and pad==0 and ci==c
                p=block(w[:,:,0,0].T,not detector)
                ops.append(['point',x,y,p,b,s*s,c,co])
            else:
                p=block(w.transpose(2,3,1,0))
                ops.append(['spatial',x,y,p,b,s,c,co,k,stride,pad,int(ci==1)])
            s,c = next_size,co
        elif op in ('PRelu','Relu'):
            y=reserve(s,c,i)
            slope=weights[n.input[1]].ravel() if op=='PRelu' else np.zeros(c)
            ops.append(['rectify',x,y,block(slope),s*s*c,c])
        elif op=='Add':
            y=reserve(s,c,i)
            ops.append(['sum',x,y,lookup[n.input[1]][0],s*s*c])
        elif op in ('MaxPool','Resize'):
            after = s//2 if op=='MaxPool' else s*2
            y=reserve(after,c,i)
            ops.append(['pool' if op=='MaxPool' else 'up',x,y,s,c])
            s=after
        else: raise ValueError(op)
        lookup[dest]=(y,s,c)
        spans[y]=(spans[y][0],max(spans[y][1],last[dest]))
    outputs={}
    for val in g.output:
        ptr,s,c=lookup[val.name]
        outputs[val.name]=[ptr,s*s*c,val.name in sigmoid]
    if features is not None:
        outputs['features']=[features,512,False]
        if len(sys.argv)>3:
            # Evaluate both heads against the very same frozen feature vector.
            # Allocate beyond the graph arena to keep the final layer input intact.
            ptr = 16777216 - 32
            assert max(end for end,_ in spans.values()) <= ptr
            ops.append(['point',features,ptr,block(custom['weight'].T,True),
                        block(custom['bias']),1,512,7])
            outputs['adapted']=[ptr,7,False]
    return dict(entry=entry,ops=ops,outputs=outputs)

face=graph('yunet.onnx','ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0',192,True)
fer=graph('facial_expression_recognition_mobilefacenet_2022july.onnx','4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9',112,False)
assert cursor<6*1024*1024
meta=json.dumps(dict(base=base,blocks=blocks,face=face,fer=fer),separators=(',',':')).encode()
out.write_bytes(struct.pack('<I',len(meta))+meta+data)
print(len(out.read_bytes()),hashlib.sha256(out.read_bytes()).hexdigest())
