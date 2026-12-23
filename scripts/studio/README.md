# Reproduce the earlier synthetic comparison

For the current release, see the [acted-clip method](../real/METHOD.md).
These steps reproduce the archived synthetic baseline.

The optional seven-class model evaluates the original classifier and a classifier
adapted to synthetic poses on the same 512 features. See [the method and
limitations](METHOD.md) and [aggregate results](report.json). The separate
two-class lesson does not depend on these steps.

Run the following blocks in one shell from the repository root. Use Node 24,
Python 3.9–3.12 and a fresh directory outside the checkout. The reference run
used Python 3.9.6 on Apple silicon. Keep the virtual environment, model sources,
images, embeddings and intermediate weights in the staging directory.

## 1. Set up and download the two original checkpoints

```sh
STAGE=$(mktemp -d)
SRC=scripts/studio
python3 -m venv "$STAGE/venv"
PY="$STAGE/venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export ZIG_GLOBAL_CACHE_DIR="$STAGE/zig-global" ZIG_LOCAL_CACHE_DIR="$STAGE/zig-local"
"$PY" -m pip install numpy==1.26.4 scipy==1.13.1 onnx==1.17.0 Pillow==11.3.0 ziglang==0.13.0
ZOO=https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models
FER=facial_expression_recognition_mobilefacenet_2022july.onnx
curl --fail --location --proto '=https' "$ZOO/face_detection_yunet/face_detection_yunet_2026may.onnx" -o "$STAGE/yunet.onnx"
curl --fail --location --proto '=https' "$ZOO/facial_expression_recognition/$FER" -o "$STAGE/$FER"
"$PY" "$SRC/pack.py" "$STAGE" "$STAGE/base.bin"
```

The packer checks both SHA-256 digests before parsing the models. Use regular
Python with assertions enabled. This first pass packs the original classifier
alone for generating baseline scores.

## 2. Compile the engine and obtain the synthetic subset

```sh
"$PY" -m ziglang cc -target wasm32-freestanding -O3 -msimd128 -ffast-math -fno-builtin -nostdlib -c "$SRC/engine.c" -o "$STAGE/engine.o"
"$PY" -m ziglang wasm-ld --no-entry --export=__heap_base --initial-memory=16777216 --max-memory=16777216 --strip-all "$STAGE/engine.o" -o "$STAGE/engine.wasm"
"$PY" "$SRC/acquire.py" "$STAGE"
```

The sampler requests about 460 MB of selected ZIP ranges from Zenodo. It
checks the archive index, entry headers, sizes and CRCs. If interrupted, rerun
the acquisition command to reuse completed images. It writes a local manifest
and PNGs in `$STAGE/dataset`.

## 3. Fit, repack both classifiers and compare with the release

```sh
"$PY" "$SRC/samples.py" "$STAGE"
"$PY" "$SRC/fit.py" "$STAGE"
"$PY" "$SRC/pack.py" "$STAGE" "$STAGE/studio.bin" "$STAGE/head.npz"
cmp "$STAGE/engine.wasm" demo/engine.wasm
git show 789e13dbf62d01d5d2465160239030bd884d2410:demo/studio.bin > "$STAGE/avatar.bin"
cmp "$STAGE/studio.bin" "$STAGE/avatar.bin"
cmp "$STAGE/report.json" "$SRC/report.json"
```

The Python sampler sends the ordered frames directly to Node. The helper
verifies their combined digest before calling the same Studio engine as the
web worker. Only synthetic training inputs are supported. No webcam or private
photo is needed. The comparisons check byte identity. Compiler or numerical
library differences can change the bytes, so inspect any discrepancy before
using a different build.

## Sources and changes

- OpenCV Zoo [YuNet, May 2026](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
  uses the MIT license. The packer fixes the detector input to 192 × 192.
  [Progressive Teacher / MobileFaceNet, July 2022](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition)
  uses Apache 2.0. Both models use a channel-last layout with reduced weight
  precision in Studio. See [license texts and notices](../../demo/credits.txt).
- [UIBVFEDPlus-Light](https://ugivia.uib.es/uibvfed-plus-light/) by Miquel Mascaró
  Oliver, Esperança Amengual Alcover, Maria Francesca Roig-Maimó and Ramon
  Mas-Sansó is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  From [AboveLight.zip, version 1.0](https://zenodo.org/records/10377462), we
  selected IDs 1, 4 and 7 in each block of ten, remapped the seven pose labels,
  resized each frame to 180 × 320 and extended the edges by 70 pixels on both
  sides. The sampler scales each square to 256 × 256 before five-point alignment.
  The model consumes the aligned 112 × 112 RGB crop.
