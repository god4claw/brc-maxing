"""Frozen G20/G21 replay and G22 shape calibration on the same ink."""

from pathlib import Path
import argparse
import time
import json
import numpy as np
import torch

from app import ink
from training.stylus_motion import (
    variants,
    guard,
    measures,
    Personal,
    train_prior,
    matrices,
)
from training.stylus_rank_study import grade, references

KEYS = "lifts contour turn width exact cer retime shape position tilt bend wiggle levels joint".split()


def fit(root, g19):
    root.mkdir(exist_ok=True, parents=True)
    groups = []
    for i in range(94):
        x, y = matrices(references(g19, i))
        groups.append((x, y))
        np.savez(root / f"fit{i}.npz", x=x, y=y)
    (root / "prior.json").write_text(json.dumps(train_prior(groups[:32])))


def compare(q, t, w, cer, retime):
    a, b = measures(q, w), measures(t, w)
    diff = abs(a - b)
    return grade(q, t, w, cer, retime) + [
        diff[1],
        diff[7:9].mean(),
        diff[9],
        diff[2:7].mean(),
    ]


def replay(root, g20, g21, split):
    prior = json.loads((root / "prior.json").read_text())
    rows = json.loads((g21 / f"{split}-rows.json").read_text())
    model = ink.pen_model()
    result = []
    dest = root / split
    dest.mkdir(exist_ok=True)
    for r in rows:
        i, j = r["group"], r["j"]
        if (split == "dev") != (i < 32):
            raise ValueError("Writer leakage")
        with np.load(root / f"fit{i}.npz") as f:
            p = Personal.from_stats((f["x"], f["y"]), prior)
        w = json.loads((g21 / "inputs" / f"{i}.json").read_text())["words"][j]
        with np.load(g20 / "pool" / f"{i}-{j}.npz") as f:
            batch = dict(f)
        start = time.perf_counter()
        candidates = variants(w, batch, r["picks"]["g20"], p)
        passed = guard(model, w, candidates)
        seconds = time.perf_counter() - start
        if r["replaced"]["64"]:
            with np.load(g21 / split / f"{i}-{j}-64.npz") as f:
                k = r["picks"]["64"]
                passed["g21"] = (f["lines"][k], f["cer"][k], f["retime"][k], True)
        else:
            passed["g21"] = passed["g20"]
        # The real trajectory is never available to the calibration function.
        with np.load(g20 / "eval" / f"{i}.npz") as f:
            if w != str(f["words"][j]):
                raise ValueError("Mismatched target")
            t = f[f"t{j}"]
        np.savez_compressed(
            dest / f"{i}-{j}.npz", **{k: v[0] for k, v in passed.items()}
        )
        scores = {
            k: compare(q, t, w, cer, retime)
            for k, (q, cer, retime, _) in passed.items()
        }
        for k, old in [("g20", "g20"), ("g21", "guard64")]:
            if not np.allclose(scores[k][:9], r["metrics"][old], atol=0.0001):
                raise ValueError(
                    f"Failed control replay for {i}.{j} {k} {scores[k][:9]} {r['metrics'][old]}"
                )
        result.append(
            dict(
                group=i,
                j=j,
                size=r["size"],
                seconds=seconds,
                word=w,
                scores=scores,
                changed={
                    k: not np.array_equal(v[0], passed["g20"][0])
                    for k, v in passed.items()
                },
            )
        )
        if len(result) % 25 == 0:
            print(len(result), flush=True)
    return result


def panel(rows, k):
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r["scores"][k])
    x = np.array([np.mean(group, axis=0) for group in groups.values()])
    return np.c_[x, np.sqrt(x[:, 1] * x[:, 2])]


def summarize(rows):
    x = panel(rows, "g20")
    samples = np.random.default_rng(11604).integers(len(x), size=(10000, len(x)))
    baseline = x[samples].mean(1)
    results = {}
    for k in rows[0]["scores"]:
        y = panel(rows, k)
        rate = y.mean(0) / x.mean(0).clip(min=1e-8) - 1
        gains = y[samples].mean(1) / baseline.clip(min=1e-8) - 1
        results[k] = dict(
            mean=y.mean(0).tolist(),
            relative=rate.tolist(),
            ci=np.percentile(gains, [2.5, 97.5], axis=0).T.tolist(),
            loss=float(rate[-1] + 0.15 * sum(rate[[9, 10, 0]])),
            better=int(sum(y[:, -1] < x[:, -1])),
            changed=sum(r["changed"][k] for r in rows),
        )
    return dict(words=len(rows), writers=len(x), arms=results)


def run(root, g20, g21, split):
    torch.set_num_threads(2)
    frozen = root / "selected.json"
    start = time.perf_counter()
    if split == "test":
        selected = json.loads(frozen.read_text())["name"]
    rows = replay(root, g20, g21, split)
    summary = summarize(rows)
    if split == "dev":
        arms = summary["arms"]
        eligible = [
            k
            for k, m in arms.items()
            if k != "g21" and m["relative"][-1] <= 0.01 and m["relative"][0] <= 0.03
        ]
        selected = min(eligible, key=lambda k: arms[k]["loss"])
        frozen.write_text(json.dumps(dict(name=selected)))
    else:
        flags = set((root / "flags").read_text().split())
        for label, subset in [
            ("small", [r for r in rows if r["size"] < 64]),
            ("large", [r for r in rows if r["size"] >= 64]),
            (
                "sensitivity",
                [r for r in rows if str(r["group"]) + "." + str(r["j"]) not in flags],
            ),
        ]:
            summary[label] = summarize(subset)
    summary.update(keys=KEYS, selected=selected, elapsed=time.perf_counter() - start)
    for name, value in [("summary", summary), ("rows", rows)]:
        (root / f"{split}-{name}.json").write_text(json.dumps(value, allow_nan=False))
    print(split, selected, summary["elapsed"], flush=True)
    for k, v in summary["arms"].items():
        print(
            k,
            np.round(
                np.array(v["relative"])[[0, 1, 2, 4, 8, 9, 10, 11, 12, 13]] * 100, 2
            ),
            round(v["loss"], 4),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "dev", "test"])
    for k in ["root", "data"]:
        p.add_argument(k, type=Path)
    p.add_argument("g21", type=Path, nargs="?")
    a = p.parse_args()
    if a.stage == "fit":
        fit(a.root, a.data)
    else:
        run(a.root, a.data, a.g21, a.stage)
