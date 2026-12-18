"""Reproducible selection, replay and fresh-word audit for the stroke-break prior."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from training.stylus_rank import MotionProfile, choose, describe, design, lifts, tune
from training.stylus_score import metrics, unit, distance


def references(prior, i):
    with np.load(prior / "local" / f"{i}.npz") as data:
        return [(w, data[f"r{j}"]) for j, w in enumerate(data["words"].tolist())]


def position(q):
    xy = q[:, :2].cumsum(0)
    x = (xy[:, 0] - xy[:, 0].min()) / max(1e-6, np.ptp(xy[:, 0]))
    cuts = x[:-1][q[:-1, 2] > 0.5]
    hist = np.histogram(cuts, bins=32, range=(0, 1))[0]
    return np.r_[np.cumsum(hist), np.cumsum(hist[::-1])]


def grade(q, t, w, cer, retime):
    contour, turn, width, exact, err = metrics(q, t, w, cer)
    return [
        abs(lifts(q) - lifts(t)),
        contour,
        turn,
        width,
        exact,
        err,
        float(retime),
        distance(unit(q), unit(t)),
        float(abs(position(q) - position(t)).mean()),
    ]


def compute(root, prior, state, ids):
    results = []
    for i in ids:
        refs = references(prior, i)
        profile = MotionProfile.fit(refs, state)
        with np.load(root / "eval" / f"{i}.npz") as test:
            seen = set(w for w, _ in refs)
            assert seen.isdisjoint(test["words"])
            old = json.loads((prior / "scores" / f"{i}.json").read_text())[
                str(len(refs))
            ]["rows"]["personal"]
            for j, w in enumerate(test["words"].tolist()):
                with np.load(root / "pool" / f"{i}-{j}.npz") as raw:
                    batch = dict(raw)
                clock = time.perf_counter()
                item = describe(profile, w, batch)
                dt = time.perf_counter() - clock
                target = test[f"t{j}"]
                rows = [
                    grade(q, target, w, item["cer"][k], item["retime"][k])
                    for k, q in enumerate(batch["lines"])
                ]
                match = j >= 4 or np.allclose(
                    rows[item["base"]][1:6], old[j][:5], atol=1.0e-4
                )
                results.append(
                    dict(
                        writer=i,
                        word=j,
                        count=len(refs),
                        info=item,
                        scores=rows,
                        match=bool(match),
                        timing=[float(batch["gen"]), float(batch["checks"]), dt],
                    )
                )
    return results


def per_author(rows, policy):
    groups = {}
    for row in rows:
        item = row["info"]
        index = choose(item, *policy) if policy else item["base"]
        groups.setdefault(row["writer"], []).append(row["scores"][index])
    values = np.array([np.mean(group, axis=0) for group in groups.values()])
    return np.c_[values, np.sqrt(values[:, 1] * values[:, 2])]


def select(rows):
    x = per_author(rows, None).mean(0)
    grid = []
    for weight in [0.0, 2.0, 6.0, 12.0]:
        for margin in [0.0, 0.2, 0.5]:
            y = per_author(rows, ("personal", weight, margin)).mean(0)
            a, b = y[[0, -1]] / x[[0, -1]] - 1
            grid.append(
                dict(
                    weight=weight,
                    margin=margin,
                    loss=float(a + b),
                    gain=float(a),
                    shape=float(b),
                )
            )
    options = [e for e in grid if e["shape"] <= 0.02]
    if not options:
        raise ValueError("All variants exceeded dev quality margin")
    picked = min(options, key=lambda e: e["loss"])
    return dict(weight=picked["weight"], margin=picked["margin"], grid=grid)


def compare(rows, state):
    policies = {
        "baseline": None,
        "population": ("prior", 0.0, state["margin"]),
        "local": ("personal", 0.0, state["margin"]),
        "rank": ("personal", state["weight"], state["margin"]),
    }
    base = per_author(rows, None)
    idx = np.random.default_rng(952).integers(len(base), size=(10000, len(base)))
    before = base[idx].mean(1)
    results = dict(writers=len(base), words=len(rows))
    for name, p in policies.items():
        val = per_author(rows, p)
        after = val[idx].mean(1)
        low, high = np.percentile(
            after[:, [0, -1]] / before[:, [0, -1]] - 1, [2.5, 97.5], axis=0
        )
        changed = (
            sum(choose(r["info"], *p) != r["info"]["base"] for r in rows) if p else 0
        )
        results[name] = dict(
            mean=val.mean(0).tolist(),
            lo=low.tolist(),
            hi=high.tolist(),
            changed=changed,
            better=int(sum(val[:, 0] < base[:, 0])),
            worse=int(sum(val[:, 0] > base[:, 0])),
        )
    return results


def main(root, prior, action):
    torch.set_num_threads(1)
    checkpoint = root / "rank.json"
    if action == "fit":
        state = tune([design(references(prior, i)) for i in range(32)])
        (root / "prior.json").write_text(json.dumps(state))
        return
    if action == "select":
        state = json.loads((root / "prior.json").read_text())
        data = compute(root, prior, state, range(32))
        state.update(select([r for r in data if r["word"] >= 4]))
        checkpoint.write_text(json.dumps(state, allow_nan=False))
        (root / "dev.json").write_text(json.dumps(data))
        print(state["weight"], state["margin"], state["loo"])
        return
    state = json.loads(checkpoint.read_text())
    data = compute(root, prior, state, range(32, 94))
    (root / "test.json").write_text(json.dumps(data, allow_nan=False))
    fresh = [r for r in data if r["word"] >= 4]
    replay = [r for r in data if r["word"] < 4]
    sections = dict(
        fresh=fresh,
        replay=replay,
        small=[r for r in fresh if r["count"] < 64],
        large=[r for r in fresh if r["count"] >= 64],
    )
    report = {k: compare(v, state) for k, v in sections.items() if v}
    report["keys"] = [
        "lifts",
        "contour",
        "turn",
        "width",
        "exact",
        "cer",
        "retime",
        "shape",
        "position",
        "joint",
    ]
    report["state"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    report["replicated"] = sum(r["match"] for r in replay)
    report["timing"] = np.median([r["timing"] for r in fresh], axis=0).tolist()
    (root / "audit.json").write_text(json.dumps(report, allow_nan=False))
    print(report["fresh"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fit", "select", "audit"])
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    a = p.parse_args()
    main(a.root, a.prior, a.action)
