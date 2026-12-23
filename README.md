# Expression Lab

**[Try Expression Lab](https://elliottbarnes.ca/emotion-detection-cnn/)** · [Explore the original training run](https://elliottbarnes.ca/emotion-detection-cnn/lesson.html)

## Try the front camera

Choose **Start front camera** and allow video in your browser. Fill the outlined square with your own face. Smile, relax, then keep still and turn toward a window. Watch the two expression scores and the learned filters change in real time. **Stop camera** releases the video track. Leaving the tab or page also stops it. Returning never restarts it automatically.

The lab uses a centred crop. It has no face detector or identity matching. A background, another person in the square or low light can change the result. Use one face in even light. The network estimates how much the input resembles its two training labels. It cannot establish feelings or intent.

- **Local processing.** The [camera controller](demo/camera.js) requests video only after a click and prefers the front camera. It rejects a reported rear-facing fallback. No audio, recording, cookies, frame uploads or server inference. The camera needs [HTTPS or localhost](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia).
- **Bounded work.** The preview prefers 24 fps at 640 × 480 and accepts the frame rates the device supports. It mirrors the middle 72% of the shorter dimension, converts that square to 48 × 48 grayscale and submits up to eight inputs per second to a local worker. Only one inference can be outstanding. While the worker is busy, the browser skips the crop and pixel read entirely. Live scores average each new estimate equally with the previous displayed estimate. No video history is needed.
- **Controls.** A denied or absent camera leaves the drawing and local file picker usable. A late permission grant is stopped if the request was cancelled. Stop clears the preview, current scores and feature maps before restoring the drawing. To change a remembered browser permission, use site settings.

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
