"""Fit six conditional expression logits on frozen, actor-disjoint CREMA-D data."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import onnx
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

LABELS = ("angry", "disgust", "fearful", "happy", "neutral", "sad")
LINES = ("DFA", "IEO", "IOM", "IWW")
DIGEST = "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9"
TRAIN = range(56)
VALIDATION = range(56, 71)
GRID = (("votes", "plurality"), (False, True), ("residual", "probe"), (.05, .01, .002))
TEMPERATURES = (1., 1.5)


def external(raw):
    path = Path(raw).resolve()
    repo = Path(__file__).resolve().parents[2]
    if path == repo or repo in path.parents:
        raise argparse.ArgumentTypeError("Keep intermediate outputs outside the repository")
    return path


def original(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the July 2022 OpenCV Zoo float32 checkpoint")
    graph = onnx.load(path, load_external_data=False).graph
    fc = {v.name: onnx.numpy_helper.to_array(v) for v in graph.initializer
          if v.name in ("fc.weight", "fc.bias")}
    return np.column_stack((fc["fc.weight"], fc["fc.bias"]))


def packed_logits(head, features):
    # Match pack.py's per-output int8 quantization, FP16 bias and engine.c's
    # float32 accumulation in channel order. Do not use a fused dot product.
    w = head[:, :-1].astype("f4")
    scale = np.maximum(1e-12, np.max(np.abs(w), axis=1, keepdims=True) / 127)
    deployed = np.rint(w / scale).clip(-127, 127).astype("i1") * scale
    bias = head[:, -1].astype("f2").astype("f4")
    z = np.tile(bias, (len(features), 1))
    for col in range(512):
        z += features[:, col, None] * deployed[:, col]
    return z


class Clips:
    """Load exactly the specified actor ranks, never enumerate the vector tree."""

    def __init__(self, root, actors, base):
        frames, votes = [], []
        for rank, line, intended in product(actors, LINES, range(6)):
            path = root / f"{rank:02}-{line}-{intended}.npz"
            if path.is_symlink():
                raise ValueError("Unexpected indirect sample")
            with np.load(path, allow_pickle=False) as sample:
                if int(sample["label"].item()) != intended:
                    raise ValueError("Mismatched intended label")
                frames.append(sample["frames"])
                votes.append(sample["votes"])
        n = len(actors) * 24
        f = np.asarray(frames, dtype="f4")
        v = np.asarray(votes, dtype="f8")
        if (f.shape != (n, 3, 527) or not np.isfinite(f).all()
                or not np.isin(f[:, :, 0], [0, 1]).all()):
            raise ValueError("Expected three finite frame records per clip")
        if (v.shape != (n, 7) or not np.isfinite(v).all() or np.any(v < 0)
                or np.any(v % 1) or np.any(v[:, 6]) or np.any(v.sum(axis=1) == 0)):
            raise ValueError("Expected six-class visual votes")
        self.actors = len(actors)
        self.votes = v[:, :6] / v.sum(axis=1, keepdims=True)
        self.unique = (v == v.max(axis=1, keepdims=True)).sum(axis=1) == 1
        self.target = v.argmax(axis=1)
        valid = f[:, :, 0] == 1
        self.clip = np.nonzero(valid)[0]
        self.count = valid.sum(axis=1)
        self.detected = self.count > 0
        rows = f[valid]
        self.x = np.ascontiguousarray(rows[:, 1:513])
        if not np.allclose(packed_logits(base, self.x), rows[:, 513:520], atol=2e-5, rtol=1e-6):
            raise ValueError("Base logits do not match the deployed model")
        self.base = softmax(rows[:, 513:520].astype("f8"), axis=1)
        self.avatar = softmax(rows[:, 520:527].astype("f8"), axis=1)

    def conditional(self, head):
        logits = packed_logits(head[:6], self.x)
        scores = softmax(logits.astype("f8"), axis=1)
        surprise = self.base[:, 6:7]
        return np.column_stack(((1 - surprise) * scores, surprise))

    def evaluate(self, probs):
        if (probs.shape != (len(self.x), 7) or not np.isfinite(probs).all()
                or not np.allclose(probs.sum(axis=1), 1) or np.any(probs < 0)):
            raise ValueError("Expected seven probabilities per detected frame")
        p = np.zeros((len(self.target), 7))
        np.add.at(p, self.clip, probs)
        p /= np.maximum(self.count[:, None], 1)
        predicted = np.where(self.detected, p.argmax(axis=1), -1)
        correct = self.unique & (predicted == self.target)
        support = np.bincount(self.target[self.unique], minlength=6)
        hits = np.bincount(self.target[correct], minlength=6)
        if not support.all() or not (self.unique & self.detected).any():
            raise ValueError("Not enough observations for six-way evaluation")
        logp = np.log(np.maximum(1e-15, p))
        hard_loss = -logp[np.arange(len(p)), self.target]
        vote_loss = -(self.votes * logp[:, :6]).sum(axis=1)
        by_class = {name: {"count": int(total), "correct": int(hit), "recall": float(hit / total)}
                    for name, total, hit in zip(LABELS, support, hits)}
        return dict(correct=int(correct.sum()), accuracy=float(correct.sum() / self.unique.sum()),
                    macro_recall=float((hits / support).mean()),
                    plurality_log_loss=float(hard_loss[self.detected & self.unique].mean()),
                    vote_cross_entropy=float(vote_loss[self.detected].mean()), per_class=by_class)

    def summary(self):
        return dict(actors=self.actors, clips=len(self.target), frames=3 * len(self.target),
                    valid_frames=len(self.clip), detected_clips=int(self.detected.sum()),
                    unique_pluralities=int(self.unique.sum()), ties=int((~self.unique).sum()),
                    abstentions_on_unique=int((self.unique & ~self.detected).sum()))


class Trainer:
    def __init__(self, train, base):
        self.train, self.base = train, base
        self.design = np.column_stack((train.x, np.ones(len(train.x))))
        self.radius = np.linalg.norm(base[:6].astype("f8"))

    def fit(self, labels, balance, prior, penalty):
        data = self.train
        if labels == "votes":
            target = data.votes.copy()
        else:
            target = np.eye(6)[data.target] * data.unique[:, None]
        if balance:
            target /= np.sqrt(target[data.detected].sum(axis=0))
        # A clip's mass is split across its valid frames, regardless of count.
        t = target[data.clip] / data.count[data.clip, None]
        t /= t.sum()
        mass = t.sum(axis=1, keepdims=True)
        anchor = self.base[:6].astype("f8") / 3 if prior == "residual" else np.zeros((6, 513))

        def objective(delta):
            logp = log_softmax(self.design @ (anchor + delta.reshape(anchor.shape)).T, axis=1)
            loss = -(t * logp).sum() + penalty * (delta @ delta) / 2
            gradient = (mass * np.exp(logp) - t).T @ self.design
            return loss, gradient.ravel() + penalty * delta

        solve = minimize(objective, np.zeros(anchor.size), method="L-BFGS-B", jac=True,
                         options={"ftol": 1e-10, "gtol": 1e-7, "maxiter": 300})
        if not solve.success or not np.isfinite(solve.x).all():
            raise RuntimeError(solve.message)
        delta = solve.x.reshape(anchor.shape)
        scale = min(1., self.radius / max(np.linalg.norm(delta), 1e-12))
        return anchor + delta * scale, float(scale)


def rank(scores):
    # Exact count is equivalent to accuracy on this fixed validation set.
    return scores["correct"], scores["macro_recall"], -scores["vote_cross_entropy"]


def select(train, validation, base):
    trainer = Trainer(train, base)
    baseline = validation.evaluate(validation.base)
    best, head, spec = baseline, base.copy(), {"prior": "original"}
    trials = []
    for labels, balanced, prior, penalty in product(*GRID):
        fitted, scale = trainer.fit(labels, balanced, prior, penalty)
        for temperature in TEMPERATURES:
            candidate = base.copy()
            candidate[:6] = fitted / temperature
            scores = validation.evaluate(validation.conditional(candidate))
            config = dict(labels=labels, balanced=balanced, prior=prior, penalty=penalty,
                          projection_scale=scale, temperature=temperature)
            trials.append(dict(**config, **{k: v for k, v in scores.items() if k != "per_class"}))
            if rank(scores) > rank(best):
                best, head, spec = scores, candidate, config
    report = dict(train=train.summary(), validation=validation.summary(), original=baseline,
                  avatar=validation.evaluate(validation.avatar), selected=best, config=spec, trials=trials)
    return head, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vectors", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=external)
    args = parser.parse_args()
    if any((args.out / filename).is_symlink() for filename in ("head.npz", "validation.json")):
        parser.error("Refusing indirect output paths")
    base = original(args.model)
    train = Clips(args.vectors, TRAIN, base)
    validation = Clips(args.vectors, VALIDATION, base)
    head, report = select(train, validation, base)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "head.npz", weight=head[:, :-1].copy(), bias=head[:, -1].copy())
    (args.out / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                              encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("validation", "config", "selected")}, indent=2))


if __name__ == "__main__":
    main()
