# Expression Lab

**[Try Expression Lab](https://elliottbarnes.ca/emotion-detection-cnn/)** · [Explore the original training run](https://elliottbarnes.ca/emotion-detection-cnn/lesson.html)

## Channel 07

Pick a cue. Try **Surprised** when the humpback breaches beside the boat. Tap **Start front camera**, allow video and hold one expression for a moment in even light. A check appears if the chosen label stays on top with a score of at least 45% for over half a second. Try the other cues, then tap **Stop camera** or press Escape. No video is recorded or broadcast.

The live model compares poses with seven labels — Happy, Neutral, Surprised, Sad, Fearful, Angry and Disgust. The percentages split the model’s score between those labels. A photograph can also trigger the detector. This is a camera experiment, and the scores cannot establish what a person feels.

Choose **Compare original** to see both predictions from the same frame. The numbers read from the base model to the tuned one. The meters and headline follow the tuned result. **Hide original** hides the comparison.

### What changed since university

The [original two-output CNN](#explore-without-a-camera) and its weights are intact. A separate pipeline brings real-time detection to the same page. All assets are first-party requests from the host. There is no per-frame cloud service, external SDK or npm runtime dependency.

1. The [camera controller](demo/camera.js) requests video after a visitor taps Start. It prefers 640 × 480 at 24 fps, rejects a reported rear-camera fallback and mirrors the largest square. It skips the pixel read if the worker is busy and sends up to eight 256 × 256 frames per second. The browser needs [HTTPS or localhost](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia).
2. [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) finds a single face on a 192-pixel preview. Five landmarks align an RGB crop to 112 × 112. Missing or multiple accepted faces clear the prediction. The detector can miss people, so only use a frame of yourself.
3. [Progressive Teacher / MobileFaceNet](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition) produces 512 features for the original and tuned heads. The [worker](demo/worker.js) checks model hashes and runs a [small WebAssembly SIMD engine](scripts/studio/engine.c). Both heads share the expensive part and a single fixed 16 MiB memory. The packed studio graph is about 1.42 MB. A [second network](demo/tiny.js) uses the detector box without landmark warping, resized to 112 × 112 with a separable triangular filter. FaceExpressionNet adds 330,060 bytes of parameters and a 3,987-byte import-free WASM module. The two opinions are combined with a small correction learned from validation actors. Each displayed score averages the last displayed value and the current score.
4. The worker returns scores and a box. It zeroes its image input and scratch arena after each prediction. Camera use does not request audio, upload frames, identify people, train on visitors or store images. Stopping or hiding the page releases tracks and clears the preview, scores and matches. A cancelled permission request cannot restart a session on its own. The original interactive experiment still runs without a camera or SIMD.

### Does a second model help?

The two networks together matched the most common face-only vote on 36 more clips than the previous single network. All models used the same actor split. The new result is exploratory. We compared multiple candidates on this test set and chose the compact pair after looking at the results.

| Same held-out clips | Correct | Accuracy | Macro recall | Mean log loss ↓ |
| --- | ---: | ---: | ---: | ---: |
| Original OpenCV | 212 | 46.9% | 42.6% | 1.954 |
| Earlier avatar fine-tune | 229 | 50.7% | 45.3% | 1.615 |
| Earlier CREMA-D fine-tune | 247 | 54.6% | 49.8% | 1.286 |
| **Tuned pair** | **283** | **62.6%** | **55.6%** | **1.092** |

I sampled 2,184 acted clips from [CREMA-D by Cao et al.](https://github.com/CheyneyComputerScience/CREMA-D) ([ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/), [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/)). I used separate actors for fitting (56), validation (15) and testing (20). Each prediction averages three frames. Of the 480 test clips, 28 had tied votes and were excluded from the table. This benchmark does not measure live webcam accuracy.

Compared with the previous fine-tune, anger improved from 17 to 35 matches out of 65, fear from 13 to 20 of 60, and neutral from 98 to 119 of 151. Disgust lost five, happy three and sad two. CREMA-D has no surprise label. Surprise retains the mean probability of the two networks. See [the compact benchmark and reproduction steps](scripts/ensemble/METHOD.md) and [the single-network baseline](scripts/real/METHOD.md).

Open **Behind the broadcast → Test this device** to time real worker round trips with a synthetic portrait. Three warm-ups precede 20 samples. A p95 within 125 ms fits the worker time budget for eight updates per second. This excludes camera capture, cold model downloads and sustained thermal load. The test uses no camera or uploads.

The earlier [17/42 result](scripts/studio/METHOD.md) used synthetic poses. You can compare the models on the same clips above. The two test sets differ in both subjects and labels.

## Explore without a camera

Can lighting change a classifier’s answer without changing the smile? Use the light switch next to the lighting slider, or set **Smile** to **+35** on the pixel harbour seal. The 2021 network gives its Happy label about **64%** under even light and **33%** at full side lighting. The drawing has the same expression in both cases. A seal is deliberately outside the model’s human training data. It makes the forced choice between two labels easy to see.

The portfolio dial passes its current synthetic setting through a fragment such as [smile +35](https://elliottbarnes.ca/emotion-detection-cnn/#smile=35). The browser reads it locally. The switch always uses +35 so lighting can be compared at the same setting.

The network learned two dataset labels, **Happy** and **Neutral**. Its softmax always divides the score between them, even for a blank image. These scores cannot tell how a person feels.

## Three experiments

1. **Find the tipping point.** Select a point on either curve to replay it. The plot covers 41 smile settings at each of two lighting levels. [The generator](scripts/export-curve.mjs) runs the checkpoint on the same synthetic portrait used in the lab.
2. **Inspect the learned features.** Switch between the four pooling blocks. Each grid shows the 16 channels with the highest peaks for this input. Later blocks combine more of the image and retain less spatial detail.
3. **Scan 36 patches.** The worker replaces one 8 × 8 square at a time with the image’s mean gray value. A large change in the Happy score shows sensitivity to that particular edit. It does not establish what a feature means.

For an optional photo test, choose a JPEG or PNG of yourself up to 8 MB, at least 48 pixels per side and no more than 24 megapixels. The browser takes a centre crop, converts it to 48 × 48 grayscale and runs inference in a dedicated web worker. The page downloads code, data and model weights from the same origin. It sends no photo or pixel data to a server. The drawing and file picker work without camera permission, an account or an API key.

## Run locally

Use Node.js 24. The demo has no npm dependencies and ships with its inference weights.

```sh
npm test
npm run check
npm start
```

Open [the local lab](http://127.0.0.1:4177/). The server binds to loopback by default. Use HTTP here so the browser can load the modules and worker. Use HTTPS when hosting the lab.

The local server also supports a **synthetic-only** probe for scripts. Both inputs are integers from −100 to 100. The response has `smile`, `light` and `scores` in Happy, Neutral order.

```sh
curl 'http://127.0.0.1:4177/api/probe?smile=25&light=0'
```

The probe accepts no request body. The browser works without this endpoint. The public site is static. The [Dockerfile](Dockerfile) is available for a separate Cloud Run deployment if an API is needed.

## From checkpoint to browser

| Asset | Provenance and checks |
| --- | --- |
| [Weights](demo/weights.bin) | [The exporter](scripts/export-weights.py) checks the original [HDF5 file](out/emotion_model.h5) against its pinned SHA-256 and reads only 24 inference tensors. The 156,898 little-endian float32 values occupy 627,592 bytes. The worker checks the digest before inference. |
| [Inference](demo/inference.js) | [Training code](src/main.py) selected labels 3 and 6. [Preprocessing](src/data.py) remaps them in sorted order to 0 and 1 and divides pixel values by 255. The browser reproduces the [network](src/model.py) with dropout off and stored batch normalization statistics. |
| [Feature maps](demo/worker.js) | Post-pool tensors are 23 × 23 × 32, 10 × 10 × 64, 4 × 4 × 64 and 1 × 1 × 128. They are captured before any following batch normalization. [Parity tests](test_ml/inference_test.py) compare all pooled values and both scores on five synthetic images against Keras. |
| [Original lesson](demo/lesson.html) | Three hand-selected kernels illustrate convolution, ReLU and pooling. The shape calculator follows all 26 layer outputs, including redundant Flatten layers. Sizes other than 48 × 48 are hypothetical. |
| [Training history](demo/history.json) | The 49 epochs come from [the run recorded on 11 March 2021](out/out.txt). The export includes the source file’s SHA-256. No new accuracy evaluation is implied. |

## Verify and release

The [workflow](.github/workflows/pages.yml) runs read-only checks on this repository. After review, the public files in `demo/` go into the [portfolio release](https://github.com/elliottbarnes/my-website/actions/workflows/site.yml) for Firebase Hosting. The full HDF5 checkpoint, Python code and tests stay outside the website. The [old Pages version](https://elliottbarnes.github.io/emotion-detection-cnn/) is historical.

`npm run check` verifies the release file list, module tags, asset sizes, checkpoint digest and both curves. The following checks cover the historical log and synthetic training path. Use a clean Python 3.12 environment with the [pinned packages](requirements.txt), including TensorFlow 2.21.0 and Keras 3.15.1. Keep Node 24 available for browser parity.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python scripts/export-history.py --check
python scripts/export-weights.py --check
python -m unittest discover -s test -p '*_test.py' -v
python -m unittest discover -s test_ml -p '*_test.py' -v
```

On Windows, activate with `.venv\Scripts\activate`. To regenerate an export, omit `--check` from its command. Rebuild the curves with `node scripts/export-curve.mjs`. The tests cover log chronology, malformed logs, normalization, augmentation, cached arrays, one training epoch, callbacks, checkpoint reload and synthetic predictions. They require no camera or FER2013 download.

## Historical training and limitations

The original project used Python 3.7 and TensorFlow 2.4-era packages. Those pins remain in Git history. The FER2013 CSV is absent and must be obtained under its [dataset terms](https://www.kaggle.com/ashishpatel26/facial-expression-recognitionferchallenge). The historical workflow runs `python3 main.py` from `src/`, reads `data/fer2013.csv` and writes results under `out/`. Use a separate working copy to protect the original checkpoint.

- The code uses **PrivateTest for validation** and **PublicTest for final evaluation**. The old log calls the final evaluation “Validation.”
- The saved checkpoint records categorical cross-entropy. The current source uses binary cross-entropy with a two-output softmax. Keep this difference in mind when comparing runs.
- The modern runtime was previously checked on Python 3.12.14 and macOS ARM64 using synthetic data. Full FER2013 training, historical accuracy and webcam behavior have not been revalidated. Generalization, calibration and fairness remain unestablished.
- Load only trusted checkpoints. `compile=False` skips obsolete optimizer state but does not make arbitrary HDF5 models safe. The legacy Python webcam demo remains off by default. [Coursework reports](documents/) describe the original project.
