"""Convert only the original checkpoint's inference tensors to little-endian float32."""
import argparse
import hashlib
import io
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "out/emotion_model.h5"
TARGET = ROOT / "demo/weights.bin"
SHA256 = "d18b1e7259d2dc7dc012ec1fd19e743ce3f17268d4ac5c321df492ead26f5e0c"


def layout():
    """Keras kernels use HWIO for Conv2D and input × output for Dense."""
    for i, (inputs, outputs) in enumerate(((1, 32), (32, 64), (64, 64), (64, 128))):
        layer = "conv2d" + (f"_{i}" if i else "")
        yield layer, "kernel", (3, 3, inputs, outputs)
        yield layer, "bias", (outputs,)
        if i in (0, 2):
            norm = "batch_normalization" if i == 0 else "batch_normalization_1"
            for field in ("gamma", "beta", "moving_mean", "moving_variance"):
                yield norm, field, (outputs,)
    for i, (inputs, outputs) in enumerate(((128, 128), (128, 64), (64, 32), (32, 2))):
        layer = "dense" + (f"_{i}" if i else "")
        yield layer, "kernel", (inputs, outputs)
        yield layer, "bias", (outputs,)


def export():
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected checkpoint. Refusing to open it.")
    output = bytearray()
    # Open the same verified bytes. Do not load a serialized model or optimizer.
    with h5py.File(io.BytesIO(raw), "r") as h5:
        for layer, field, shape in layout():
            tensor = h5[f"model_weights/{layer}/{layer}/{field}:0"]
            if tensor.shape != shape or tensor.dtype != np.dtype("<f4"):
                raise ValueError(f"Invalid {layer}/{field} shape or dtype")
            values = tensor[...]
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite {layer}/{field}")
            output.extend(values.astype("<f4", copy=False).tobytes(order="C"))
    if len(output) != 156898 * 4:
        raise ValueError("Unexpected parameter count")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare the export without writing files")
    args = parser.parse_args()
    payload = export()
    if args.check:
        if not TARGET.is_file() or TARGET.read_bytes() != payload:
            raise SystemExit("Run python scripts/export-weights.py to refresh demo/weights.bin")
    else:
        TARGET.write_bytes(payload)
    print(f"{TARGET.name}  {len(payload)} bytes  sha256 {hashlib.sha256(payload).hexdigest()}")
