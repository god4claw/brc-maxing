"""G23 controlled replay and deployment policy."""

import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

from app import ink
from training.stylus_motion import Personal
from training.stylus_motion_study import summarize, compare
from training.stylus_rank_study import references
from training.stylus_rank import MotionProfile
from training.stylus_continuity import train, Local, options, assess


def measure(rows):
    # The G22 reducer uses "g20" as key of the matched control.
    summary = summarize(rows)
    for name, val in summary["arms"].items():
        val["utility"] = float(
            np.dot(np.array(val["relative"])[[13, 0, 8, 10]], [1, 0.2, 0.2, 0.1])
        )
    return summary


def choose(summary):
    entries = summary["arms"]
    valid = [
        k
        for k, m in entries.items()
        if m["relative"][-1] <= 0.01
        and m["utility"] < -0.01
        and max(m["relative"][5:7]) <= 1e-8
    ]
    return min(valid, key=lambda k: entries[k]["utility"], default="g20")


def read(path):
    return json.loads(path.read_text())


def evaluate(mode, root, g19, g20, g21, g22):
    start = time.monotonic()
    torch.set_num_threads(2)
    root.mkdir(exist_ok=True, parents=True)
    if mode == "fit":
        prior = train([references(g19, i) for i in range(32)])
        np.savez(root / "prior.npz", **prior)
        print(prior["pairs"], time.monotonic() - start)
        return
    selected = None if mode == "dev" else read(root / "choice.json")["selected"]
    with np.load(root / "prior.npz") as f:
        prior = dict(f)
    state = read(g20 / "rank.json")
    shape = read(g22 / "prior.json")
    extra = mode == "extra"
    folder = g22 / "extra" if extra else g20
    manifest = read(g22 / ("extra-rows.json" if extra else f"hybrid-{mode}-rows.json"))
    model = ink.pen_model()
    dest = root / mode
    dest.mkdir(exist_ok=True)
    prev = None
    rows = []
    for row in manifest:
        i, j, w = row["group"], row["j"], row["word"]
        if (mode == "dev") != (i < 32):
            raise ValueError("Mixed author splits")
        if prev != i:
            refs = references(g19, i)
            seen = {s for s, q in refs}
            stats = MotionProfile.fit(refs, state)
            local = Local.fit(refs, prior)
            with np.load(g22 / f"fit{i}.npz") as f:
                person = Personal.from_stats((f["x"], f["y"]), shape)
            prev = i
        if w in seen or w != read(folder / "inputs" / f"{i}.json")["words"][j]:
            raise ValueError("Reference overlap or mismatched word")
        second = (
            root / "extra64" / f"{i}-{j}.npz"
            if extra
            else g21 / mode / f"{i}-{j}-64.npz"
        )
        with np.load(folder / "pool" / f"{i}-{j}.npz") as a, np.load(second) as b:
            pools = [dict(a), dict(b)]
        baseline = None
        if not extra:
            baseline = (
                np.load(g22 / ("hybrid-" + mode) / f"{i}-{j}.npy"),
                *row["scores"]["hybrid"][5:7],
            )
        tick = time.monotonic()
        trials = options(model, w, pools, stats, state, person, local, baseline)
        checks = assess(model, w, trials)
        elapsed = time.monotonic() - tick
        with np.load(folder / "eval" / f"{i}.npz") as f:
            if f["words"][j] != w:
                raise ValueError("Label mismatch")
            t = f[f"t{j}"]
        checks = {"g20": checks.pop("control"), **checks}
        cached = []
        scores = {}
        for name, (q, c, r, _) in checks.items():
            same = next((k for k in cached if np.array_equal(checks[k][0], q)), None)
            scores[name] = scores[same] if same else compare(q, t, w, c, r)
            cached.append(name)
        if not extra and not np.allclose(
            scores["g20"], row["scores"]["hybrid"], atol=1e-4
        ):
            raise ValueError(
                f"G22c replay mismatch {i}.{j} {scores['g20']} {row['scores']['hybrid']}"
            )
        np.savez_compressed(
            dest / f"{i}-{j}.npz", **{k: v[0] for k, v in checks.items()}
        )
        rows.append(
            dict(
                group=i,
                j=j,
                word=w,
                size=len(refs),
                seconds=elapsed,
                scores=scores,
                changed={
                    k: not np.array_equal(checks["g20"][0], v[0])
                    for k, v in checks.items()
                },
            )
        )
        if len(rows) % 50 == 0:
            print(len(rows), round(time.monotonic() - start, 1), flush=True)
    result = measure(rows)
    if mode == "dev":
        selected = choose(result)
        (root / "choice.json").write_text(json.dumps(dict(selected=selected)))
    if mode == "test":
        flags = set((g22 / "flags").read_text().split())
        for label, subset in [
            ("small", [r for r in rows if r["size"] < 64]),
            ("large", [r for r in rows if r["size"] >= 64]),
            ("clean", [r for r in rows if f"{r['group']}.{r['j']}" not in flags]),
        ]:
            result[label] = measure(subset)
    result.update(seconds=time.monotonic() - start, selected=selected)
    for key, value in [("summary", result), ("rows", rows)]:
        (root / f"{mode}-{key}.json").write_text(json.dumps(value, allow_nan=False))
    for k, m in result["arms"].items():
        print(
            k,
            m["changed"],
            np.round(100 * np.array(m["relative"])[[13, 0, 8, 10, 5, 6]], 2),
            round(m["utility"], 4),
        )
    print(mode, selected, result["seconds"])


if __name__ == "__main__":
    evaluate(sys.argv[1], *map(Path, sys.argv[2:]))
