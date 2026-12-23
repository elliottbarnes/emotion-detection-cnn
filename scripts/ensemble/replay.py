"""Reproduce one locked ensemble using only CREMA-D. No frame or feature files."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.special import softmax

from reference import session

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'real'))
from collect import plan, tiles

ORDER = [3, 5, 4, 1, 0, 2, 6]
NAMES = ('original', 'adapted', 'compact', 'ensemble')


def coefficients():
    js = (HERE.parents[1] / 'demo/tiny.js').read_text()
    matrix, _ = json.JSONDecoder().raw_decode(js.split('const correction = ', 1)[1])
    w = np.asarray(matrix)
    assert w.shape == (15, 6) and np.isfinite(w).all()
    return w


def request(child, data, count):
    child.stdin.write(data)
    child.stdin.flush()
    row = np.frombuffer(child.stdout.read(4 * count), '<f4')
    if row.size != count or not np.isfinite(row).all():
        raise ValueError('Incomplete or invalid response')
    return row


def reference(net, x):
    return net.run(None, {'rgb': x[None]})[0][0, ORDER]


def synthetic(net, child):
    rng = np.random.default_rng(20261223)
    error = 0
    for i in range(64):
        rgb = rng.uniform(0, 255, (3, 112, 112)).astype('<f4')
        if i < 32:
            np.rint(rgb, out=rgb)
        actual = request(child, rgb.tobytes(), 7)
        expected = reference(net, rgb)
        assert actual.argmax() == expected.argmax()
        error = max(error, float(np.abs(actual - expected).max()))
    assert error < 3e-5
    print('64/64 matching top labels. Maximum absolute error', error)


def matrix(current, second):
    mean = np.mean([current, second], axis=0, dtype=float)
    x = np.column_stack([current, second, np.ones(len(mean))])
    return mean, x, np.log(mean[:, :6] + 1e-7)


def combine(current, second, w):
    mean, x, offset = matrix(current, second)
    if w is None:
        return mean
    conditional = softmax(offset + x @ w, axis=1)
    return np.c_[conditional * (1 - mean[:, 6:]), mean[:, 6:]]


def fit(y, current, second, train, penalty):
    _, x, offset = matrix(current[train], second[train])
    target = np.eye(6)[y[train]]

    def objective(z):
        w = z.reshape(15, 6)
        p = softmax(offset + x @ w, axis=1)
        loss = -np.sum(target * np.log(p + 1e-15)) + penalty * (z @ z) * .5
        return loss, (x.T @ (p - target)).ravel() + penalty * z

    return minimize(objective, np.zeros(90), jac=True, method='L-BFGS-B').x.reshape(15, 6)


def calibrate(y, actors, current, second):
    valid = y >= 0
    labels, folds = np.repeat(y, 3), np.repeat(actors, 3) % 5
    best = None
    for penalty in (None, 30, 6, 1):
        out = combine(current, second, None)
        if penalty:
            for fold in range(5):
                mask = folds == fold
                w = fit(labels, current, second, (labels >= 0) & ~mask, penalty)
                out[mask] = combine(current[mask], second[mask], w)
        p = out.reshape(-1, 3, 7).mean(axis=1)
        n = int((p.argmax(axis=1) == y).sum())
        score = np.log(p[valid, y[valid]] + 1e-7).mean()
        print('Penalty', penalty, 'out-of-fold correct', n, '/', valid.sum())
        if best is None or (n, score) > best[:2]:
            best = n, score, penalty
    assert best[0] == 210 and best[2] == 30
    w = fit(labels, current, second, labels >= 0, best[2])
    np.testing.assert_allclose(w, coefficients(), atol=1e-6, rtol=0)
    print('Calibration agrees with published correction matrix.')


def evaluate(y, actors, base, current, second, deployed):
    pred = combine(current, second, coefficients())
    valid = y >= 0
    y = y[valid]
    support = np.bincount(y)
    print('Support in canonical order', support)
    hits = []
    for name, scores in zip(NAMES, [base, current, second, pred]):
        p = scores.astype(float).reshape(-1, 3, 7).mean(axis=1)[valid]
        hit = p.argmax(axis=1) == y
        hits.append(hit.astype(int))
        counts = np.bincount(y[hit], minlength=6)
        loss = -np.log(p[np.arange(len(y)), y].clip(min=1e-15)).mean()
        print(name, 'correct', counts, hit.sum(), '/', len(y),
              'macro recall', (counts/support).mean(), 'log loss', loss)
    live = deployed.astype(float).reshape(-1, 3, 7).mean(axis=1)[valid]
    print('Max frame error', np.abs(pred - deployed).max())
    print('Browser top-label matches against reference', (p.argmax(1) == live.argmax(1)).sum(), '/', len(y))
    np.testing.assert_array_equal(p.argmax(1), live.argmax(1))
    change = hits[3] - hits[1]
    _, groups = np.unique(actors[valid], return_inverse=True)
    size = np.bincount(groups)
    gain = np.bincount(groups, weights=change)
    draws = np.random.default_rng(20261223).integers(len(size), size=(10000, len(size)))
    paired = gain[draws].sum(axis=1) / size[draws].sum(axis=1)
    print('Corrections', (change > 0).sum(), 'regressions', (change < 0).sum())
    print('Change in percentage points', change.mean()*100, '95% interval', np.quantile(paired, [.025, .975])*100)


def dataset(net, child, votes, split):
    ranks = range(56, 71) if split == 'calibrate' else range(71, 91)
    labels, actors, rows = [], [], []
    for (rank, _, _), (url, counts) in plan(votes):
        if rank not in ranks:
            continue
        actors.append(rank)
        labels.append(counts.index(max(counts)) if counts.count(max(counts)) == 1 else -1)
        for attempt in range(3):
            try:
                frames = tuple(tiles(url))
                break
            except (OSError, ValueError):
                if attempt == 2:
                    raise RuntimeError('Unable to retrieve a benchmark clip') from None
        for frame in frames:
            row = request(child, frame, 32)
            x, y, w, h = row[:4] * 256
            l, t, r, b = [int(np.clip(round(float(v)), 0, 256)) for v in (x, y, x+w, y+h)]
            rgba = np.frombuffer(frame, np.uint8).reshape(256, 256, 4)
            crop = Image.fromarray(rgba[t:b, l:r, :3]).resize((112, 112), Image.Resampling.BILINEAR)
            rgb = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1)
            second = reference(net, np.ascontiguousarray(rgb))
            rows.append((row[4:11], row[11:18], second, row[25:32]))
    labels, actors = np.asarray(labels), np.asarray(actors)
    assert len(labels) == 24 * len(ranks) and len(rows) == 3 * len(labels)
    assert (labels >= 0).sum() == (338 if split == 'calibrate' else 452)
    base, current, second, deployed = np.stack(rows).transpose(1, 0, 2)
    if split == 'calibrate':
        calibrate(labels, actors, current, second)
    else:
        evaluate(labels, actors, base, current, second, deployed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('upstream', type=Path)
    parser.add_argument('action', choices=('synthetic', 'calibrate', 'test'))
    parser.add_argument('--votes', type=Path)
    args = parser.parse_args()
    net = session(args.upstream)
    command = ['node', str(HERE / 'bridge.mjs')]
    if args.action == 'synthetic':
        command.append('--synthetic')
    elif not args.votes:
        parser.error('Pass --votes for calibration or test')
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        if args.action == 'synthetic':
            synthetic(net, child)
        else:
            dataset(net, child, args.votes, args.action)
