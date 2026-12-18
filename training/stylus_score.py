"""Fit letter-conditioned proportions on development references and score nested runs."""

import argparse
import json
import string
import time
from pathlib import Path
import numpy as np
import torch

from app import ink
from app.transfer import features
from training.stylus_calibration import apply, geometry, learn, metrics, shape, variants
from training.contour import distance
from scrawler.site_model import _edit_rate


def design(word):
    return [
        *shape(word),
        *(word.count(c) / len(word) for c in string.ascii_lowercase),
        *[
            float(word[i] in chars)
            for i in [0, -1]
            for chars in ["bdfhklt", "gjpqy", "il", "mw"]
        ],
    ]


def expected(word, state):
    z = (np.array(design(word)) - state["mean"]) / state["scale"]
    return z @ state["coef"] + state["bias"]


def profile(data, n, state):
    widths, residual, motion = [], [], []
    for j, w in enumerate(data["words"][:n]):
        r = data[f"r{j}"]
        widths.append(geometry(r, w))
        residual.append(widths[-1] - expected(w, state))
        f = features(r)
        if f is not None:
            motion.append(f)
    if not motion:
        raise ValueError("Missing movements")
    return np.r_[np.median(widths), np.median(motion, axis=0)], np.median(
        residual
    ) * n / (n + 5)


def corrections(q, w, person, state, old, weights):
    targets, shift = person
    f = features(q)
    if f is None:
        return {name: q for name in ["base", "g18", "population", *weights]}
    x = np.r_[geometry(q, w), shape(w), f, targets]
    delta = expected(w, state) - x[0]
    tilt = 0.45 * (targets[1] - f[0])
    return {
        "base": q,
        "g18": variants(q, x, old)["tilted"],
        "population": apply(q, weights[0] * delta),
        **{a: apply(q, a * (delta + shift), tilt) for a in weights},
    }


def unit(q):
    p = q.copy()
    p[:, :2] /= np.maximum(1e-5, np.ptp(p[:, :2].cumsum(0), axis=0))
    return p


def score(rows):
    a = np.mean(rows, 0)
    return float(np.sqrt(a[0] * a[1]))


def select(root, old):
    # No held targets enter the width regression. Tune strength on dev-16 only.
    x, y = [], []
    for i in range(32):
        with np.load(root / "local" / f"{i}.npz") as data:
            for j, w in enumerate(data["words"]):
                x.append(design(w))
                y.append(geometry(data[f"r{j}"], w))
    state = learn(np.array(x), np.clip(y, -2, 1), 0.08)
    grid = [0.35, 0.55, 0.75, 1.0]
    scores = {a: [] for a in grid}
    for i in range(32):
        path = root / "pred" / f"{i}-16.npz"
        if not path.exists():
            if len(np.load(root / "local" / f"{i}.npz")["words"]) >= 16:
                raise FileNotFoundError(path)
            continue
        with np.load(root / "local" / f"{i}.npz") as data, np.load(path) as pred:
            person = profile(data, 16, state)
            rows = {a: [] for a in grid}
            for j, w in enumerate(data["targets"]):
                qs = corrections(pred[f"q{j}"], w, person, state, old, grid)
                for a in grid:
                    rows[a].append(metrics(qs[a], data[f"t{j}"], w, 0))
            for a in grid:
                scores[a].append(score(rows[a]))
    avg = {a: float(np.mean(z)) for a, z in scores.items()}
    return dict(model=state, dev=avg, weight=min(avg, key=avg.get), train_words=len(y))


@torch.no_grad()
def grade(root, old, config, i, arms):
    model = ink.pen_model()
    a = config["weight"]
    out = {}
    with np.load(root / "local" / f"{i}.npz") as data:
        if set(data["targets"]) & set(data["words"]):
            raise ValueError("Target overlap")
        for arm in arms:
            n = 16 if arm == "lora" else int(arm)
            start = time.perf_counter()
            person = profile(data, min(n, len(data["words"])), config["model"])
            seconds = time.perf_counter() - start
            rows = {k: [] for k in ["base", "g18", "population", "personal"]}
            with np.load(root / "pred" / f"{i}-{arm}.npz") as pred:
                assert np.array_equal(pred["words"], data["targets"])
                for j, w in enumerate(data["targets"]):
                    base, t = pred[f"q{j}"], data[f"t{j}"]
                    qs = corrections(base, w, person, config["model"], old, [a])
                    ids = [model.stoi[c] for c in w]
                    errors = [
                        _edit_rate(ids, read) for read in model._read(list(qs.values()))
                    ]
                    for name, q, err in zip(rows, qs.values(), errors, strict=True):
                        reject = err > errors[0]
                        if reject:
                            q, err = base, errors[0]
                        rows[name].append(
                            [
                                *metrics(q, t, w, err),
                                distance(unit(q), unit(t)),
                                int(reject),
                            ]
                        )
                out[arm] = dict(
                    infer=pred["seconds"].tolist(), profile=seconds, rows=rows
                )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("--wait", action="store_true")
    p.add_argument(
        "--scale", action="store_true", help="Use frozen primary weights, without LoRA."
    )
    p.add_argument("--count", type=int, default=94)
    args = p.parse_args()
    root = args.root
    torch.set_num_threads(1)
    old = json.loads(args.control.read_text())
    folder = root / "scores"
    folder.mkdir(exist_ok=True)
    state = root / "width.json"
    if args.scale and not state.exists():
        raise FileNotFoundError("Copy the primary width.json first")
    if not state.exists():
        while args.wait and not (root / "b03p.done").exists():
            time.sleep(2)
        state.write_text(json.dumps(select(root, old)))
    config = json.loads(state.read_text())
    print(config["dev"], flush=True)
    for i in range(args.count):
        path = folder / f"{i}.json"
        if path.exists():
            continue
        suffix = "p" if args.scale else "l"
        while args.wait and not (root / f"b{i // 8:02}{suffix}.done").exists():
            time.sleep(2)
        arms = next(
            r["times"]
            for r in map(json.loads, (root / "prepare.jsonl").read_text().splitlines())
            if r["group"] == i
        )
        if not args.scale and "16" in arms:
            arms["lora"] = None
        start = time.perf_counter()
        path.write_text(json.dumps(grade(root, old, config, i, arms)))
        print(i, round(time.perf_counter() - start, 2), flush=True)
