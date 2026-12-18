"""Cross-writer evaluation of a lightweight, OCR-guarded tablet calibration."""

import argparse
import json
from pathlib import Path
import numpy as np
from app import ink
from app.transfer import features
from training.condition_study import signature
from training.contour import distance
from scrawler.site_model import _edit_rate


def geometry(q, word):
    xy = q[:, :2].cumsum(0)
    width, height = np.maximum(1e-4, np.ptp(xy, axis=0))
    return np.log(width / height / len(word))


def shape(word):
    return [
        1 / len(word),
        float(any(c in "bdfhkltбвёий" for c in word)),
        float(any(c in "gjpqyдруфцщз" for c in word)),
        sum(c in "mwжшщыю" for c in word) / len(word),
        sum(c in "ilг" for c in word) / len(word),
    ]


def describe(q, w, fit):
    g = geometry(q, w)
    fv = features(q)
    if fv is None:
        raise ValueError("Invalid generated word")
    widths = np.array([geometry(r, s) for r, s in fit])
    fs = [f for r, s in fit if (f := features(r)) is not None]
    if not fs:
        raise ValueError("Missing tablet movements")
    target = np.median(fs, axis=0)
    word_features = np.r_[g, shape(w), fv]
    person = np.r_[np.median(widths), target]
    return np.r_[word_features, person]


def learn(x, y, strength=0.65):
    """Fit bounded ridge to predict the correction to the original word, dev only."""
    mu = x.mean(0)
    sd = x.std(0).clip(min=1e-5)
    v = (x - mu) / sd
    penalty = len(x) * strength * np.eye(v.shape[1])
    coef = np.linalg.solve(v.T @ v + penalty, v.T @ (y - y.mean()))
    return dict(
        mean=mu.tolist(), scale=sd.tolist(), coef=coef.tolist(), bias=float(y.mean())
    )


def apply(q, log_width, tilt=0.0):
    # Work in pen deltas. One smooth global transform, including lifted movements.
    result = q.copy()
    result[:, 0] = (
        np.exp(np.clip(log_width, -0.27, 0.27)) * q[:, 0]
        - np.clip(tilt, -0.17, 0.17) * q[:, 1]
    )
    return result


def variants(q, x, state):
    z = (x - state["mean"]) / state["scale"]
    weights = np.array(state["coef"])
    pred = z @ weights + state["bias"]
    tilt = 0.45 * (x[-5] - x[6])
    return dict(
        base=q,
        constant=apply(q, state["bias"]),
        no_profile=apply(q, z[:-6] @ weights[:-6] + state["bias"]),
        profile=apply(q, pred),
        tilted=apply(q, pred, tilt),
    )


def records(root, gen=None):
    for file in sorted(root.glob("*.npz")):
        group, w = file.stem.split("-", 1)
        with np.load(file, allow_pickle=False) as data:
            base = (
                data["base"]
                if gen is None
                else np.load(gen / (file.stem + ".npy"), allow_pickle=False)
            )
            fit = [(data[f"r{i}"], s) for i, s in enumerate(data["words"].tolist())]
            if any(w.casefold() == s.casefold() for _, s in fit):
                raise ValueError("Leaked target")
            yield int(group), w, base, describe(base, w, fit), data["truth"]


def fit(rows):
    x = np.array([r[3] for r in rows])
    y = np.array([geometry(t, w) - geometry(q, w) for _, w, q, _, t in rows])
    return learn(x, y.clip(-0.65, 0.65))


def metrics(q, t, w, cer):
    gap = np.linalg.norm(np.sqrt(signature(q)) - np.sqrt(signature(t))) / np.sqrt(2)
    return [
        distance(q, t),
        float(gap),
        float(abs(geometry(q, w) - geometry(t, w))),
        int(not cer),
        float(cer),
    ]


def evaluate(rows, state=None, save=None):
    model = ink.pen_model()
    if save:
        save.mkdir(exist_ok=True, parents=True)
    bygroup = {}
    fallback = {}
    for group in sorted({r[0] for r in rows}):
        local = state or fit([r for r in rows if r[0] != group])
        bygroup[group] = {}
        for i, (_, w, base, x, t) in enumerate(r for r in rows if r[0] == group):
            variants_by_name = variants(base, x, local)
            ids = [model.stoi[c] for c in w]
            errors = [
                _edit_rate(ids, read)
                for read in model._read(list(variants_by_name.values()))
            ]
            selected = {}
            for (method, q), err in zip(variants_by_name.items(), errors, strict=True):
                if err > errors[0]:
                    q, err = base, errors[0]
                    fallback[method] = fallback.get(method, 0) + 1
                selected[method] = q
                bygroup[group].setdefault(method, []).append(metrics(q, t, w, err))
            if save:
                np.savez_compressed(
                    save / f"{group}-{i}.npz", word=w, truth=t, **selected
                )
    return summarize(bygroup, fallback)


def summarize(groups, fallback):
    def array(m):
        return np.array([np.mean(row[m], axis=0) for row in groups.values()])

    base = array("base")
    idx = np.random.default_rng(128).integers(0, len(base), size=(10000, len(base)))
    results = {}
    for method in next(iter(groups.values())):
        arr = array(method)
        delta = arr - base
        interval = np.percentile(delta[idx].mean(1), [2.5, 97.5], axis=0)
        results[method] = dict(
            mean=arr.mean(0).tolist(),
            delta=delta.mean(0).tolist(),
            interval=interval.T.tolist(),
            better=(delta < 0).sum(0).tolist(),
            fallback=fallback.get(method, 0),
        )
        print(
            method,
            np.round(arr.mean(0), 5),
            np.round(interval[:, 0], 5),
            sum(delta[:, 0] < 0),
            flush=True,
        )
    return dict(
        metrics=["outline", "turn", "log_aspect_error", "exact", "cer"],
        groups=len(groups),
        n=sum(len(g["base"]) for g in groups.values()),
        results=results,
        per_group=groups,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("state", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--generated", type=Path)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    rows = list(records(args.data, args.generated))
    if args.fit:
        with args.state.open("x") as f:
            json.dump(fit(rows), f)
    out = evaluate(
        rows, None if args.fit else json.loads(args.state.read_text()), args.save
    )
    args.report.write_text(json.dumps(out))
