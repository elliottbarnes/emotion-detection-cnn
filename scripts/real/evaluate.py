"""Evaluate the frozen validation choice once on the held-out CREMA-D actors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from train import Clips, external, original

# Digest the coefficients themselves, independent of NPZ container metadata.
LOCK = "0452b2ff46303e82d25b9d3205d72c38f4a20e99e9bc4cfa31701e4ac856d87b"


def load_head(path, base):
    with np.load(path, allow_pickle=False) as data:
        weights = np.column_stack((data["weight"], data["bias"])).astype("<f4")
    if (weights.shape != base.shape or not np.array_equal(weights[6], base[6])
            or hashlib.sha256(weights.tobytes()).hexdigest() != LOCK):
        raise ValueError("Expected the frozen validation-selected head")
    return weights


def paired(data, reference, alternative):
    def hits(probs):
        scores = np.zeros((len(data.target), 7))
        np.add.at(scores, data.clip, probs)
        # Sum and mean give the same argmax when frame counts are positive.
        return data.unique & data.detected & (scores.argmax(axis=1) == data.target)

    before, after = hits(reference), hits(alternative)
    change = after.astype(int) - before.astype(int)
    gain = change.reshape(data.actors, 24).sum(axis=1)
    total = data.unique.reshape(data.actors, 24).sum(axis=1)
    # Resample actors, preserving all their clips and both predictions together.
    draws = np.random.default_rng(20261223).integers(data.actors, size=(10000, data.actors))
    difference = gain[draws].sum(axis=1) / total[draws].sum(axis=1)
    return dict(corrections=int((change > 0).sum()), regressions=int((change < 0).sum()),
                actors_improved=int((gain > 0).sum()), actors_unchanged=int((gain == 0).sum()),
                actors_declined=int((gain < 0).sum()), accuracy_change=float(gain.sum() / total.sum()),
                actor_bootstrap_95_pct=np.quantile(difference, [.025, .975]).tolist())


def evaluate(data, head):
    selected = data.conditional(head)
    if not np.array_equal(selected[:, 6], data.base[:, 6]):
        raise ValueError("Changed surprise probability")
    report = {"sample": data.summary(), "head_sha256": LOCK,
              "original": data.evaluate(data.base), "avatar": data.evaluate(data.avatar),
              "selected": data.evaluate(selected)}
    for name, probs in (("original", data.base), ("avatar", data.avatar)):
        result = paired(data, probs, selected)
        if result["corrections"] - result["regressions"] != report["selected"]["correct"] - report[name]["correct"]:
            raise ValueError("Inconsistent paired counts")
        report["selected_vs_" + name] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vectors", "model", "head"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--out", type=external, required=True)
    args = parser.parse_args()
    if (args.out / "test.json").exists():
        parser.error("A test report already exists")
    base = original(args.model)
    head = load_head(args.head, base)
    data = Clips(args.vectors, range(71, 91), base)
    report = evaluate(data, head)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "test.json").open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
