# Adapting the seven-class expression model

The experiment asks whether changing only the last layer improves recognition of
posed expressions on unseen **synthetic avatars**. The separate 2021 two-class
CNN, YuNet detector and MobileFaceNet feature extractor stay frozen.

## Data and split

Each of 30 avatars in the [UIBVFEDPlus-Light AboveLight subset](https://zenodo.org/records/10377462)
contributes one image per pose. In model order, Mad maps to angry, Disgust to
disgust, Afraid to fearful, SmilingOpenMouthed to happy, Neutral to neutral,
Sad to sad and Surprise to surprised. After sorting the avatar IDs numerically,
the first 18 enter training (126 images), the next six enter validation (42)
and the final six enter testing (42). No avatar crosses splits. No augmentation
or test-time fitting is used.

## Fitting and selection

For each detection, take the browser's 512 features and append a constant 1.
Starting from the July 2022 OpenCV Zoo MobileFaceNet classifier, fit a change
Δ to the seven rows of weights and biases using L-BFGS. The objective is mean
softmax cross-entropy plus λ‖Δ‖²/2, summing squares over every changed parameter.
A fourfold grid (64, 16, 4, 1, 0.25) spans strong to mild shrinkage in five fits.
A hard cap at 20% of the original parameter norm limits drift from the pretrained
classifier on this small, uniform sample.

Compare each eligible candidate and the unchanged head on validation macro
recall. Break ties by lower log loss on detected samples, then by retaining
the earlier choice (unchanged first, then stronger penalties). Keep the selected
head without refitting. Only the original and selected heads see the test split.
Score after rounding weights
to signed int8 per output and biases to float16, using the browser's ordered
float32 accumulation. The script checks reconstructed baseline logits against
the supplied browser output for every detection.

## Results on synthetic poses

All 210 images produced detections. Validation accuracy tied at 17/42 and
the log-loss tiebreak selected λ = 1 (2.732 → 1.863). The parameter change
was 17.50% of the original norm. On the six held-out avatars, balanced accuracy
rose from **16/42 (38.1%) to 17/42 (40.5%)**, and mean log loss fell from
2.642 to 1.965. The only gain was a sad pose on one avatar. All previously
correct predictions stayed correct.

| Held-out poses correct, six per class | Angry | Disgust | Fearful | Happy | Neutral | Sad | Surprised |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 0 | 3 | 0 | 6 | 1 | 1 | 5 |
| Adapted | 0 | 3 | 0 | 6 | 1 | 2 | 5 |

The sample uses one lighting condition and a single pose per class. Six
independent test avatars give little evidence of generalization, especially
when two classes scored zero. These labels describe rendered poses. The
experiment establishes neither real-camera accuracy nor a person's feelings.
