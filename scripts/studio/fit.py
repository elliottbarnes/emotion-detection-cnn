"""Adapt the final MobileFaceNet classifier using frozen browser features."""
import csv
import hashlib
import json

import numpy as np
import onnx
from scipy.optimize import minimize
from scipy.special import log_softmax

from stage import stage

LABELS = ("angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised")
PENALTIES = (64., 16., 4., 1., .25)
DRIFT_LIMIT = .20
MODEL = "facial_expression_recognition_mobilefacenet_2022july.onnx"
DIGEST = "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9"


def original_head(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the original OpenCV Zoo July 2022 checkpoint")
    graph = onnx.load(path, load_external_data=False).graph
    fc = {v.name: onnx.numpy_helper.to_array(v) for v in graph.initializer
          if v.name in ("fc.weight", "fc.bias")}
    return np.column_stack((fc["fc.weight"], fc["fc.bias"]))


def packed(head):
    # Match pack.py, with output channels on rows here instead of columns.
    w = head[:, :-1].astype(np.float32)
    scale = np.maximum(1e-12, np.max(np.abs(w), axis=1, keepdims=True) / 127)
    q = np.rint(w / scale).clip(-127, 127).astype("i1")
    return np.column_stack((q * scale, head[:, -1].astype("f2"))).astype("f4")


def predict(head, features):
    # engine.c starts with the rounded bias and accumulates in channel order.
    deployed = packed(head)
    scores = np.tile(deployed[:, -1], (len(features), 1))
    for col in range(features.shape[1]):
        scores += features[:, col, None] * deployed[:, col]
    return scores


def read_splits(manifest, embeddings):
    with manifest.open(newline="", encoding="utf-8") as source:
        keys = [(r["subject"], r["label"]) for r in csv.DictReader(source)]
    subjects = sorted({s for s, _ in keys}, key=int)
    expected = {(s, label) for s in subjects for label in LABELS}
    if len({int(s) for s in subjects}) != 30 or len(keys) != 210 or set(keys) != expected:
        raise ValueError("Expected 30 avatars with exactly one sample for each of seven labels")
    rows = json.loads(embeddings.read_text(encoding="utf-8"))
    index = {(r["subject"], r["label"]): r for r in rows}
    if len(rows) != len(keys) or set(index) != expected:
        raise ValueError("Missing or duplicate embedding records. Mark rejected rows detected=false")
    for start, end in ((0, 18), (18, 24), (24, 30)):
        yield [index[s, label] for s in subjects[start:end] for label in LABELS]


def tensors(rows, base):
    used = [r for r in rows if r.get("detected", True)]
    x = np.array([r["features"] for r in used], dtype="f4")
    y = np.array([LABELS.index(r["label"]) for r in used], dtype=int)
    z = np.array([r["logits"] for r in used], dtype="f4")
    if x.shape != (len(used), 512) or z.shape != (len(used), 7) or not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("Expected finite, nonempty 512-feature and seven-logit records")
    if not np.allclose(predict(base, x), z, atol=2e-5, rtol=1e-6):
        raise ValueError("Supplied logits do not match the original packed classifier")
    return x, y


def fit(base, x, y, penalty):
    # Append a constant feature so the regularizer covers bias changes as well.
    design = np.column_stack((x, np.ones(len(x))))
    targets = np.eye(len(LABELS))[y]

    def objective(delta):
        scores = design @ (base + delta.reshape(base.shape)).T
        logp = log_softmax(scores, axis=1)
        loss = -(logp * targets).sum() / len(x) + penalty * (delta @ delta) / 2
        grad = (np.exp(logp) - targets).T @ design / len(x)
        return loss, grad.ravel() + penalty * delta

    result = minimize(objective, np.zeros(base.size), method="L-BFGS-B", jac=True,
                      options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 400})
    if not result.success:
        raise RuntimeError(result.message)
    return (base + result.x.reshape(base.shape)).astype("f4")


def metrics(scores, y, rows):
    correct = scores.argmax(axis=1) == y
    totals = np.bincount([LABELS.index(r["label"]) for r in rows], minlength=7)
    hits = np.bincount(y[correct], minlength=7)
    recalls = hits / totals  # A rejected image remains in its class denominator.
    loss = -log_softmax(scores.astype("f8"), axis=1)[np.arange(len(y)), y].mean()
    return dict(samples=len(rows), detected=len(y), correct=int(hits.sum()),
                balanced_accuracy=float(recalls.mean()), detected_accuracy=float(correct.mean()),
                detected_log_loss=float(loss), recall=dict(zip(LABELS, recalls.tolist())))


def select(base, train, validation):
    x, y = tensors(train, base)
    if len(np.unique(y)) != len(LABELS):
        raise ValueError("At least one training class has no detected samples")
    vx, vy = tensors(validation, base)
    before = metrics(predict(base, vx), vy, validation)
    chosen, best, penalty, drift = base, before, None, 0.
    for strength in PENALTIES:
        candidate = fit(base, x, y, strength)
        change = float(np.linalg.norm(candidate - base) / np.linalg.norm(base))
        if change > DRIFT_LIMIT:
            continue
        result = metrics(predict(candidate, vx), vy, validation)
        # Equal class counts give exactly the same ranking by hits as macro recall.
        if (result["correct"], -result["detected_log_loss"]) > (best["correct"], -best["detected_log_loss"]):
            chosen, best, penalty, drift = candidate, result, strength, change
    return chosen, dict(training_samples=len(train), training_detected=len(y), penalties=PENALTIES,
                        relative_change_limit=DRIFT_LIMIT, selected_penalty=penalty,
                        relative_change=drift, validation=dict(original=before, selected=best))


def main():
    out = stage()
    base = original_head(out / MODEL)
    splits = read_splits(out / "dataset/manifest.csv", out / "embeddings.json")
    chosen, report = select(base, next(splits), next(splits))
    test = next(splits)
    x, y = tensors(test, base)
    original, selected = predict(base, x), predict(chosen, x)
    report["test"] = dict(original=metrics(original, y, test), selected=metrics(selected, y, test))
    # Compare predictions in pairs. Frames of the same avatar share appearance.
    gain = (selected.argmax(1) == y).astype(int) - (original.argmax(1) == y).astype(int)
    changes = np.zeros(len(test), dtype=int)
    changes[[r.get("detected", True) for r in test]] = gain
    by_avatar = changes.reshape(-1, len(LABELS)).sum(axis=1)
    report["test"]["paired"] = dict(corrections=int(sum(gain > 0)), regressions=int(sum(gain < 0)),
                                    avatars_improved=int(sum(by_avatar > 0)),
                                    avatars_unchanged=int(sum(by_avatar == 0)),
                                    avatars_declined=int(sum(by_avatar < 0)))
    np.savez(out / "head.npz", weight=chosen[:, :-1].copy(), bias=chosen[:, -1].copy())
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
