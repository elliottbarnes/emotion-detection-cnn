# Reproducing the compact pair

The pair matched viewers on **283 of 452 clips**. The previous classifier matched
247. Combining the models corrected 55 misses and introduced 19 new ones. For
example, anger improved from 17 to 35 matches out of 65, while disgust fell
from 31 to 26 out of 51.

These results are exploratory. The test actors were separate from the fitting
and calibration actors. We fixed the candidate weights before scoring the test
set, then compared several candidates and chose this pair after seeing the
results. A fresh actor sample would be needed to confirm that choice.

## What the test measured

The target is the unique plurality of viewers' **face-only** votes on an acted
clip. The evaluation averages three seven-way probability vectors before
choosing a label. It excludes 28 ties from 480 clips. All 1,440 sampled frames
had a detection. A clip with no accepted frame would count as a miss. The
reconstruction stops if detections differ from this run.

| Model | Correct | Accuracy | Macro recall | Log loss |
|---|---:|---:|---:|---:|
| Original MobileFaceNet | 212 | 46.90% | 42.58% | 1.954 |
| Earlier CREMA-D head | 247 | 54.65% | 49.75% | 1.286 |
| FaceExpressionNet alone | 250 | 55.31% | 46.62% | 2.312 |
| Calibrated pair | 283 | 62.61% | 55.61% | 1.092 |

| Viewer label | Clips | Original | Earlier head | FaceExpressionNet | Pair |
|---|---:|---:|---:|---:|---:|
| Angry | 65 | 8 | 17 | 12 | 35 |
| Disgust | 51 | 27 | 31 | 18 | 26 |
| Fearful | 60 | 9 | 13 | 14 | 20 |
| Happy | 82 | 76 | 72 | 71 | 69 |
| Neutral | 151 | 79 | 98 | 119 | 119 |
| Sad | 43 | 13 | 16 | 16 | 14 |

The second table gives correct counts. Macro recall averages the six per-label
recalls equally. Log loss is the mean negative natural log probability of the
plurality label, with a floor of 10⁻¹⁵. Against the earlier CREMA-D head, the
pair gained 7.96 percentage points of accuracy. A paired 95% percentile interval
was +3.10 to +12.92 points. Each of 10,000 draws resampled 20 actors with
replacement and retained their scored clips for both models. The NumPy seed
was 20261223. This interval does not adjust for multiple comparisons or model
selection. CREMA-D has no surprise target. The same scripted lines recur
across splits. These results cannot establish live camera accuracy or a
person's feelings.

## Inputs and calibration

The [first-stage method](../real/METHOD.md) describes the 56 actors used to
fit the earlier head and the pinned [OpenCV models](https://github.com/opencv/opencv_zoo/tree/main/models).
The 15 actors previously used for validation became the calibration set.
Ranks 56–70 supplied 360 clips, including 338 with an untied vote. Ranks
71–90 supplied the 480 test clips. The [existing collector](../real/collect.py)
selects three frames per clip at 30%, 50% and 70%, crops a central square
and resizes it to 256 × 256. Audio and actor IDs never enter the classifier.

Both networks use the same YuNet detection. MobileFaceNet uses five-point
alignment. FaceExpressionNet receives the clipped detection rectangle resized
directly to 112 × 112 with Pillow bilinear interpolation. The browser implements
the same two rounded passes in [cropRGB](../../demo/tiny.js). Generic square
padding in the original model's input description is not applied to this
benchmark. The second network subtracts RGB means [122.782, 117.001, 104.298]
and divides by 255. Its native output columns become [3, 5, 4, 1, 0, 2, 6]
in project order, ending in surprise.

For each frame let **a** and **b** be the earlier head and compact model
probabilities, **m** their arithmetic mean and **x** the concatenation
[a, b, 1]. The 15 × 6 correction matrix **W** gives

```text
z = log(m[0:6] + 1e-7) + x @ W
p[0:6] = (1 - m[6]) * softmax(z)
p[6] = m[6]
```

The [replay script](replay.py) fits only this matrix. Each of the three
frames gets its clip's plurality target. Starting from zero, L-BFGS-B
minimizes summed six-class cross-entropy plus λ/2 times the sum of squared
coefficients, including the bias. Five folds group actors by rank modulo
five. Compare the raw mean and λ values 30, 6 and 1 by out-of-fold clip
accuracy, breaking ties by lower log loss. The winning penalty, 30, matched
210 of 338 clips. The final fit uses those 338 clips and stores coefficients
rounded to ten decimal places in [tiny.js](../../demo/tiny.js). The previously
selected first-stage head also used these actors for validation, so this
fold result describes development performance.

## Rebuild outside the repository

Run from the repository root with Node 24 and Python 3.9. Keep assertions
enabled. The reference used PyAV with libavcodec 61.19.101 and libswscale
8.3.100. Only the reproduction tools use Python and ONNX Runtime. The browser
uses two local WebAssembly modules.

```sh
set -eu
umask 077
STAGE=$(mktemp -d)
SRC=scripts/ensemble
UP="$STAGE/upstream"
mkdir "$UP"
python3 -m venv "$STAGE/venv"
PY="$STAGE/venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$PY" -m pip install ziglang==0.13.0 numpy==1.26.4 scipy==1.13.1 onnx==1.17.0 onnxruntime==1.19.2 Pillow==11.3.0 av==15.1.0
REV=8609b25a15f417398a4d2b95dc91985cd1e0c0c3
ROOT="https://raw.githubusercontent.com/justadudewhohacks/face-api.js/$REV"
for file in face_expression_model-weights_manifest.json face_expression_model-shard1
do
  curl --fail --location --proto '=https' "$ROOT/weights/$file" -o "$UP/$file"
done
curl --fail --location --proto '=https' "$ROOT/LICENSE" -o "$UP/LICENSE"
"$PY" "$SRC/pack.py" "$UP" "$STAGE"
PY="$PY" sh "$SRC/build.sh" "$STAGE"
cmp "$STAGE/tiny.bin" demo/tiny.bin
cmp "$STAGE/tiny.wasm" demo/tiny.wasm
"$PY" "$SRC/replay.py" "$UP" synthetic
```

[pack.py](pack.py) checks the source digests, adds a 592-byte scale table
to the unchanged 329,468-byte shard and extracts its license notice.
[tiny.c](tiny.c) implements the four residual blocks in fixed memory with
SIMD. [reference.py](reference.py) reconstructs an independent ONNX graph
in memory and checks its digest. The synthetic test compared the two paths
on 64 seeded RGB tensors. All top labels agreed and the maximum absolute
probability error was below 0.0000012. On the test clips the final JS/WASM
and ONNX-reference pairs agreed on all 452 scored labels.

The optional commands below request public CREMA-D clips. The first runs the
calibration reconstruction on 360 clips. The second scores the 480 test
clips with the already published matrix. Neither command updates the model
or writes frames, per-clip predictions or features to disk.

```sh
REV=1658cd342dff90010aa843eaeebd53610a08b1dc
curl --fail --location --proto '=https' "https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/$REV/processedResults/tabulatedVotes.csv" -o "$STAGE/votes.csv"
"$PY" "$SRC/replay.py" "$UP" calibrate --votes "$STAGE/votes.csv"
"$PY" "$SRC/replay.py" "$UP" test --votes "$STAGE/votes.csv"
```

## Attribution

The [face-api.js 0.22.2 weights](https://github.com/justadudewhohacks/face-api.js/tree/8609b25a15f417398a4d2b95dc91985cd1e0c0c3/weights)
come from Vincent Mühler's [MIT-licensed release](https://github.com/justadudewhohacks/face-api.js/blob/8609b25a15f417398a4d2b95dc91985cd1e0c0c3/LICENSE).
See [the distribution notices](../../demo/credits.txt). The release does not
provide a complete inventory of the original training images.

Contains information from [CREMA-D by Cao et al.](https://doi.org/10.1109/TAFFC.2014.2336244)
under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Individual
contents use [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/).
The derived database is offered under ODbL 1.0 through these reconstruction
instructions and the full transformation code. The public repository contains
aggregate evaluation results and model parameters. Source clips remain with
[the dataset authors](https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc).
