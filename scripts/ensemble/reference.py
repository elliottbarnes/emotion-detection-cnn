"""Build the independent ONNX evaluation graph in memory from pinned weights."""
import hashlib
import json

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h, numpy_helper as nh, TensorProto as T

from pack import REV, sources

LABELS = ["neutral", "happy", "sad", "angry", "fearful", "disgusted", "surprised"]


def weights(entries, shard):
    offset, out = 0, {}
    for entry in entries:
        q = entry.get("quantization")
        item = np.frombuffer(shard, np.uint8 if q else '<f4', count=np.prod(entry['shape']), offset=offset)
        offset += item.nbytes
        item = item.reshape(entry['shape'])
        if item.ndim == 4:
            # TF depthwise HWIM -> grouped ONNX [I,1,H,W], regular HWIO -> OIHW.
            item = item.transpose(2,3,0,1) if 'depthwise' in entry['name'] else item.transpose(3,2,0,1)
        out[entry["name"]] = (item, q)
    assert offset == len(shard)
    return out


def network(upstream):
    entries, shard, license = sources(upstream)
    params = weights(entries, shard)
    nodes, init = [], []

    def const(name, array):
        init.append(nh.from_array(np.asarray(array), name))
        return name

    def op(kind, *xs, target=None, **attrs):
        y = target or 't%d' % len(nodes)
        nodes.append(h.make_node(kind, list(xs), [y], **attrs))
        return y

    def param(name):
        value, q = params.pop(name)
        if not q:
            return const(name, value)
        zero = round(-q['min']/q['scale'])
        assert 0 <= zero <= 255 and abs(zero*q['scale'] + q['min']) < 1e-9
        return op('DequantizeLinear', const(name+'.q', value),
                  const(name+'.scale', np.float32(q['scale'])),
                  const(name+'.zero', np.uint8(zero)), target=name)

    def conv(x, block, layer):
        key = 'dense%d/conv%d/' % (block, layer)
        stride = 1 if layer else 2
        # SAME_UPPER on even inputs pads only bottom and right at stride 2.
        settings = dict(strides=[stride]*2, pads=[2-stride]*2+[1,1])
        if key+'filters' in params:
            return op('Conv', x, param(key+'filters'), param(key+'bias'), **settings)
        channels = params[key+'depthwise_filter'][0].shape[0]
        z = op('Conv', x, param(key+'depthwise_filter'), group=channels, **settings)
        return op('Conv', z, param(key+'pointwise_filter'), param(key+'bias'))

    def residual(*xs):
        y = xs[-1]
        for x in reversed(xs[:-1]):
            y = op('Add', x, y)
        return op('Relu', y)

    mean = const('mean', np.array([122.782,117.001,104.298], np.float32).reshape(1,3,1,1))
    x = op('Div', op('Sub', 'rgb', mean), const('denominator', np.float32(255)))
    for i in range(4):
        a = op('Relu', conv(x, i, 0))
        b = conv(a, i, 1)
        c = conv(residual(a,b), i, 2)
        d = conv(residual(a,b,c), i, 3)
        x = residual(a,b,c,d)
    z = op('Flatten', op('GlobalAveragePool', x), axis=1)
    logits = op('Gemm', z, param('fc/weights'), param('fc/bias'))
    op('Softmax', logits, axis=1, target='probabilities')
    assert not params
    graph = h.make_graph(nodes, 'FaceExpressionNet', [h.make_tensor_value_info('rgb', T.FLOAT, ['N',3,112,112])],
                         [h.make_tensor_value_info('probabilities', T.FLOAT, ['N',7])], init)
    model = h.make_model(graph, opset_imports=[h.make_opsetid('',13)], ir_version=8)
    h.set_model_props(model, {'labels':json.dumps(LABELS), 'source':'https://github.com/justadudewhohacks/face-api.js/tree/'+REV,
        'input':'RGB 0..255. Center-padded square face crop resized to 112x112. Channel mean and divide by 255 embedded.',
        'notice':license.decode()})
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


def session(upstream):
    graph = network(upstream)
    if hashlib.sha256(graph).hexdigest() != 'fa852d9e9307d48af5f9af720e5e90b1591bcd390c1c99167601b1a26d947108':
        raise ValueError('Unexpected reference graph. Check the pinned package versions.')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(graph, options, providers=['CPUExecutionProvider'])
