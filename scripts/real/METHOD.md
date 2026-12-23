# Comparing seven expression scores on acted clips

The goal is to predict the facial expression viewers selected most often for a
clip. For example, if six viewers picked neutral and three picked sad, the
plurality target is neutral and the soft target gives neutral two thirds of the
mass. An actor's intended label can differ from either. These scores describe
visual impressions of acted clips. They cannot establish what a person feels.

## Data, attribution and changes

Contains information from [CREMA-D by Cao et al. (2014)](https://doi.org/10.1109/TAFFC.2014.2336244),
available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
Individual contents are available under the
[Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/).
See the [source notice](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/README.md#license).
The reconstruction algorithm for the derived records is available in
[collect.py](collect.py) and [worker.mjs](worker.mjs). The derived database is
offered under ODbL 1.0 through these instructions and the full transformation
code. Only aggregate reports and the packed classifier are published here.

The collector uses the [tabulated votes](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/processedResults/tabulatedVotes.csv)
and [source videos](https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc/VideoFlash)
from one fixed revision. It takes the 7,442 face-only rows whose unnamed
index starts with 2, keeping the A, D, F, H, N and S vote counts. It ranks
actors by ascending SHA-256 of the ASCII string `harbour-v1-` followed by
the actor ID. The subset includes every DFA, IOM and IWW clip plus IEO
clips with HI or XX intensity. Each actor contributes 24 clips.

Decode video frames in order. At fractions 0.30, 0.50 and 0.70, choose
`round(fraction × (frame count − 1))` using Python rounding. Center-crop
to the shorter side with integer floor offsets. Resize to 256 × 256 with
Pillow bilinear interpolation and convert to RGBA without mirroring. Run
the [Studio pipeline](../../demo/studio.js) with the frozen YuNet detector,
five-point alignment and MobileFaceNet classifier. The training inputs are
the resulting 512 visual features. Audio, text, actor ID and intended pose
never enter the classifier as inputs or targets.

| Actor ranks | Role | Actors | Clips |
|---|---|---:|---:|
| 0–55 | Fit coefficients | 56 | 1,344 |
| 56–70 | Choose one fitted model | 15 | 360 |
| 71–90 | Final evaluation only | 20 | 480 |

The original and previous synthetic-avatar heads are reported as provided
by the packed runtime. Only the original is eligible as a fallback because
the avatar head also changes the surprise probability.

## Rebuild from the repository root

Run these blocks in one POSIX shell with a full Git checkout. The reference
run used Node 24.22.3 and Python 3.9.6 on Apple silicon with the package
versions below. PyAV used libavcodec 61.19.101 and libswscale 8.3.100.
Keep all intermediate data outside the repository. The scripts need no
credentials, external inference API or camera access.

### 1. Prepare the original inputs

```sh
set -eu
umask 077
STAGE=$(mktemp -d)
SRC=scripts/real
VECTORS="$STAGE/vectors"
python3 -m venv "$STAGE/venv"
PY="$STAGE/venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" -m pip install av==15.1.0 Pillow==11.3.0 numpy==1.26.4 onnx==1.17.0 scipy==1.13.1
REV=1658cd342dff90010aa843eaeebd53610a08b1dc
curl --fail --location --proto '=https' "https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/$REV/processedResults/tabulatedVotes.csv" -o "$STAGE/votes.csv"
git show 789e13dbf62d01d5d2465160239030bd884d2410:demo/studio.bin > "$STAGE/historical.bin"
ZOO=https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models
FER=facial_expression_recognition_mobilefacenet_2022july.onnx
ONNX="$STAGE/$FER"
curl --fail --location --proto '=https' "$ZOO/facial_expression_recognition/$FER" -o "$ONNX"
curl --fail --location --proto '=https' "$ZOO/face_detection_yunet/face_detection_yunet_2026may.onnx" -o "$STAGE/yunet.onnx"
"$PY" "$SRC/collect.py" --votes "$STAGE/votes.csv" --historical "$STAGE/historical.bin" --vectors "$VECTORS" --check
```

The preflight verifies the vote file, original two-head pack and engine
against pinned SHA-256 digests, then sends a blank frame through the binary
pipe. It downloads no clips. The [July 2022 MobileFaceNet](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition)
and [May 2026 YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
checkpoints are hash-checked by the trainer or packer before use. Keep Python
assertions enabled. The [Studio build guide](../studio/README.md) documents
the C build for the unchanged engine.

### 2. Collect development clips and select the classifier

```sh
"$PY" "$SRC/collect.py" --votes "$STAGE/votes.csv" --historical "$STAGE/historical.bin" --vectors "$VECTORS" --split development
"$PY" "$SRC/train.py" --vectors "$VECTORS" --model "$ONNX" --out "$STAGE"
cmp "$STAGE/validation.json" "$SRC/validation.json"
```

Collection requests 1,704 development videos and later 480 test videos.
Video bytes and cropped frames stay in memory. Only derived features, logits,
vote counts and intended labels go into the private cache. Resume an interrupted
collection with the same command and fresh inputs only in a new staging directory.
Review [validation.json](validation.json) before continuing.

### 3. Check the frozen selection once and rebuild the release

```sh
"$PY" "$SRC/collect.py" --votes "$STAGE/votes.csv" --historical "$STAGE/historical.bin" --vectors "$VECTORS" --split test
"$PY" "$SRC/evaluate.py" --vectors "$VECTORS" --model "$ONNX" --head "$STAGE/head.npz" --out "$STAGE"
cmp "$STAGE/test.json" "$SRC/test.json"
"$PY" scripts/studio/pack.py "$STAGE" "$STAGE/studio.bin" "$STAGE/head.npz"
cmp "$STAGE/studio.bin" demo/studio.bin
```

Compare against [test.json](test.json). The evaluator checks the locked
float32 coefficient digest before opening test vectors. The final pack contains
the original and selected heads. Build tools and numerical libraries can change
floating-point results across machines. If a comparison fails, investigate the
difference before proceeding. Keep the holdout separate from further tuning.

## Training

Each clip divides its training weight equally across valid frames. A clip with
no valid frames contributes no training gradient. The fixed grid compares 24
fits with L-BFGS and two temperatures for each fit.

- **Targets** use either normalized human vote counts including ties or the
  unique plurality label with tied clips excluded.
- **Class weighting** either leaves the target mass alone or divides each class
  by the square root of its total mass over eligible training clips. This
  partially offsets class imbalance without full inverse-frequency weighting.
- **Prior** starts with zeros for a linear probe or one third of the original
  six rows for a residual fit. Scaling down the prior softens strong scores.
- **Regularization** minimizes weighted mean six-way cross-entropy plus
  λ‖Δ‖²/2. The change Δ includes weights and biases. λ takes 0.05, 0.01 or
  0.002. After optimization, scale down any change larger in Frobenius norm
  than the six original rows. The cap limits drift on this small actor sample.
- **Calibration** divides the fitted rows by 1 or 1.5 before packing. The
  second option reduces confidence without reversing the six-way ranking.
  Temperature is already included in the exported weights and bias.

## Deployment and measurement

`head.npz` stores float32 `weight` (7 × 512) and `bias` (7). Score every candidate
after rounding the weights per output channel to int8 and bias to float16,
accumulating in float32 in the same order as the browser. Let *s* be the
original seven-way softmax probability for surprise. Apply a **six-way**
softmax to the first six alternative logits. Multiply each by (1 − *s*), then
append *s*. The last stored row is a copy of the original for shape compatibility.
CREMA-D cannot measure or train surprise recognition.

Average probabilities across detected frames before ranking all seven classes.
For top-1 accuracy, use clips with a unique plurality of face-only votes and
count an undetected clip as a miss. Macro recall averages the six observed
classes equally. Plurality log loss covers detected unique-plurality clips.
Vote cross-entropy includes all detected clips, including ties. Both use
natural logs with a probability floor of 10⁻¹⁵.

Choose the largest validation correct count, breaking ties by higher macro
recall, then lower vote cross-entropy, then the first candidate in grid order
(original first). `validation.json` records aggregate scores and the grid.
The trainer opens only the training and validation ranks. Keep the selected
coefficients fixed for held-out evaluation. Validation is optimistic after
selection. The same lines recur across splits, and a few acted expressions
cannot establish generalization to spontaneous webcam use.

## Locked validation choice

All 1,344 training clips and 360 validation clips had three usable frames.
The selected fit used the 1,268 training clips with an untied plurality. It
used equal clip weights, the residual prior, λ = 0.002 and temperature 1.
The norm cap scaled the update by 0.5911. Twenty-two validation ties left 338
clips for top-1 accuracy. The export preserved the original surprise probability
on every validation frame.

| Validation result | Original | Avatar | Selected |
|---|---:|---:|---:|
| Top-1 correct | 171/338 | 178/338 | 185/338 |
| Accuracy | 50.59% | 52.66% | 54.73% |
| Macro recall | 48.70% | 51.16% | 52.36% |
| Plurality log loss | 1.906 | 1.647 | 1.344 |
| Vote cross-entropy | 2.497 | 2.217 | 1.636 |

Relative to the original head, the largest gain came from neutral (+10 correct).
Happy lost four correct predictions and sad lost one. Validation selected the
classifier, so its scores alone do not establish the expected improvement.

## Held-out comparison

The evaluator checks the SHA-256 digest of the locked coefficients before
opening the last 20 actors. It reads the original and avatar predictions from
the same frozen feature records used for scoring the selected head. Keep
`train.py` and `evaluate.py` in the same folder and use an external directory
for the local outputs. The evaluator creates `test.json` once and refuses
to replace an existing result.

The input directory contains one NumPy archive per clip, named
`{rank:02}-{line}-{intended}.npz`. Intended categories are numbered 0–5 in
the table order below. Each file holds the integer `label`, seven face-only
vote counts in `votes` (zero for surprise), and three `frames` rows. Each row
has a detection flag, 512 features, seven original logits and seven avatar
logits. Keep these files private. The reports contain only aggregate results.

All 1,440 sampled frames produced detections. Of 480 clips, 28 tied for
the most votes, leaving 452 for the primary comparison.

| Held-out metric | Original | Avatar | Selected |
|---|---:|---:|---:|
| Top-1 correct | 212/452 | 229/452 | 247/452 |
| Accuracy | 46.90% | 50.66% | 54.65% |
| Macro recall | 42.58% | 45.35% | 49.75% |
| Plurality log loss | 1.954 | 1.615 | 1.286 |
| Vote cross-entropy | 2.651 | 2.261 | 1.620 |

| Plurality label | Clips | Original correct | Avatar correct | Selected correct |
|---|---:|---:|---:|---:|
| Angry | 65 | 8 | 16 | 17 |
| Disgust | 51 | 27 | 27 | 31 |
| Fearful | 60 | 9 | 9 | 13 |
| Happy | 82 | 76 | 73 | 72 |
| Neutral | 151 | 79 | 91 | 98 |
| Sad | 43 | 13 | 13 | 16 |

The selected classifier corrected 47 original mistakes and introduced 12.
It improved for 14 actors, tied for two and declined for four. It lost four
correct happy predictions. Anger and fear remained particularly difficult.

Paired bootstrap resampling draws 20 actors with replacement 10,000 times
(seed 20261223), preserving all their clips. The estimated accuracy gain
was 7.74 percentage points over the original (95% percentile interval 3.14 to
12.20) and 3.98 over the avatar head (0.23 to 7.79). These intervals describe
sampling uncertainty within this experiment. They do not cover changes in
lighting, cameras, languages or populations.
