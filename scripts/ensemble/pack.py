"""Pack FaceExpressionNet 0.22.2 from its MIT release, no downloads or retraining."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

REV = '8609b25a15f417398a4d2b95dc91985cd1e0c0c3'


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Unexpected upstream source: ' + path.name)
    return data


def sources(upstream):
    manifest = checked(upstream / 'face_expression_model-weights_manifest.json',
                       '960cbe959fe0328965dd18662d839f197df6e27607da4f726cd0c826e47fc936')
    shard = checked(upstream / 'face_expression_model-shard1',
                    '9a9840f2cf1f4c7eab95f197512569345c00d2426754d4608b92af30e0300f3d')
    license = checked(upstream / 'LICENSE',
                      'd5480b4d4e46880107a56db666697ec3e90def81a8fc829e530b1c291e3172a5')
    return json.loads(manifest)[0]['weights'], shard, license


def packed(entries, shard):
    # Keep the original HWIO shard verbatim, including all 17 FP32 biases.
    # The quantization table mirrors ONNX DequantizeLinear with fp32 scale.
    header = bytearray(b'FXN1')
    size = 0
    for item in entries:
        count = math.prod(item['shape'])
        q = item.get('quantization')
        zero, scale = 0, 0
        if q:
            zero = round(-q['min'] / q['scale'])
            scale = q['scale']
            assert 0 <= zero <= 255 and abs(zero * scale + q['min']) < 1e-9
        size += count if q else count * 4
        header.extend(struct.pack('<IIf', count, zero, scale))
    assert len(header) == 592 and size == len(shard)
    return bytes(header) + shard


def pack(upstream, out):
    entries, shard, license = sources(upstream)
    blob = packed(entries, shard)
    if Path(__file__).resolve().parents[2] in (out.resolve(), *out.resolve().parents):
        raise ValueError("Stage outside the repository")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (out / 'tiny.bin').open('xb') as f:
        f.write(blob)
    notice = ('FaceExpressionNet weights from face-api.js 0.22.2\n'
              'https://github.com/justadudewhohacks/face-api.js/tree/' + REV +
              '/weights\nUnchanged quantized shard with an added scale table.\n\n')
    with (out / 'NOTICE.txt').open('xb') as f:
        f.write(notice.encode() + license)
    print('tiny.bin', len(blob), hashlib.sha256(blob).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('upstream', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    pack(args.upstream, args.out)
