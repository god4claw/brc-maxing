"""Measure and adjust straight runs vs sharp corners without generating tremor."""

import sys
import json
from pathlib import Path
import numpy as np
import torch
from training.stylus_score import profile, corrections, metrics, ink, _edit_rate


def turns(q):
    d = q[1:, :2].astype(float)
    lengths = np.linalg.norm(d, axis=1)
    valid = (q[:-1, 2] < 0.5) & (lengths > 1.0e-6)
    d /= np.maximum(lengths[:, None], 1.0e-6)
    arc = np.linalg.norm(d[1:] - d[:-1], axis=1)[valid[:-1] & valid[1:]]
    return np.percentile(arc, [50, 95]) if len(arc) else np.zeros(2)


def flatten(q, tolerance):
    if tolerance <= 0:
        return q
    p = q[:, :2].astype(float).cumsum(0)
    z = p.copy()
    starts = np.r_[0, np.flatnonzero(q[:-1, 2] > 0.5) + 1, len(p)]
    stack = [(i, j - 1) for i, j in zip(starts[:-1], starts[1:]) if j - i >= 3]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        v = p[j] - p[i]
        h = p[i + 1 : j] - p[i]
        # Bound actual point displacements, including at a reversal.
        alpha = np.clip((h @ v) / max(1.0e-12, v @ v), 0.0, 1.0)
        delta = h - alpha[:, None] * v
        square = (delta * delta).sum(1)
        k = int(np.argmax(square))
        if (
            square[k] > tolerance * tolerance
            or np.any(np.diff(alpha) <= 0)
            or alpha[0] <= 0
            or alpha[-1] >= 1
        ):
            mid = i + 1 + k
            stack.extend([(i, mid), (mid, j)])
        else:
            z[i + 1 : j] -= delta
    result = q.copy()
    result[1:, :2] = np.diff(z, axis=0)
    return result


def examples(root, indices, control):
    config = json.loads((root / "width.json").read_text())
    old = json.loads(control.read_text())
    for i in indices:
        path = root / "pred" / f"{i}-16.npz"
        if not path.exists():
            if len(np.load(root / "local" / f"{i}.npz")["words"]) >= 16:
                raise FileNotFoundError(path)
            continue
        scores = json.loads((root / "scores" / f"{i}.json").read_text())["16"]["rows"][
            "personal"
        ]
        with np.load(root / "local" / f"{i}.npz") as data, np.load(path) as pred:
            person = profile(data, 16, config["model"])
            target = np.median([turns(data[f"r{j}"]) for j in range(16)], axis=0)
            for j, w in enumerate(data["targets"]):
                a = config["weight"]
                q = pred[f"q{j}"]
                if not scores[j][-1]:
                    q = corrections(q, w, person, config["model"], old, [a])[a]
                yield i, j, w, q, data[f"t{j}"], target, scores[j]


def adjust(q, target, k):
    tol = (
        k
        * np.clip(1.0 - target[0] / max(0.001, turns(q)[0]), 0, 1)
        * np.ptp(q[:, 1].cumsum())
    )
    return flatten(q, tol)


def discrepancy(q, t):
    return float(np.mean(abs(turns(q) - turns(t))))


@torch.no_grad()
def evaluate(root, old, dev):
    config = root / "corners.json"
    if dev:
        rows = list(examples(root, range(32), old))
        losses = {
            k: float(
                np.mean(
                    [
                        discrepancy(adjust(q, target, k), t)
                        for _, _, _, q, t, target, _ in rows
                    ]
                )
            )
            for k in [0, 0.003, 0.006, 0.009, 0.012, 0.018, 0.024]
        }
        config.write_text(json.dumps(dict(dev=losses, k=min(losses, key=losses.get))))
        print(config.read_text())
        return
    k = json.loads(config.read_text())["k"]
    model = ink.pen_model()
    pairs = {}
    for i, j, w, q, t, target, base in examples(root, range(32, 94), old):
        new = adjust(q, target, k)
        ids = [model.stoi[c] for c in w]
        err = _edit_rate(ids, model._read([new])[0])
        if err > base[4]:
            new, err = q, base[4]
        pairs.setdefault(i, []).append(
            [
                *base[:2],
                discrepancy(q, t),
                base[3],
                *metrics(new, t, w, err)[:2],
                discrepancy(new, t),
                int(not err),
                *turns(t),
                *turns(q),
                *turns(new),
            ]
        )
    a = np.array([np.mean(row, 0) for row in pairs.values()])
    assert len(a) == 60
    stats = np.stack(
        [
            np.sqrt(a[:, 0] * a[:, 1]),
            a[:, 2],
            a[:, 3],
            np.sqrt(a[:, 4] * a[:, 5]),
            a[:, 6],
            a[:, 7],
        ],
        1,
    )
    idx = np.random.default_rng(945).integers(0, len(a), (10000, len(a)))
    draws = stats[idx].mean(1)
    res = dict(
        n=len(a),
        before_after=stats.mean(0).tolist(),
        turns=a[:, 8:].mean(0).tolist(),
        interval=np.percentile(
            draws[:, 3:5] / draws[:, :2] - 1, [2.5, 97.5], axis=0
        ).tolist(),
    )
    print(res)
    (root / "corners-test.json").write_text(json.dumps(res))


if __name__ == "__main__":
    torch.set_num_threads(1)
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]), "--dev" in sys.argv)
