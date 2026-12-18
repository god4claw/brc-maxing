"""Evaluate long conditioning, with direct and separate two-pass decision rules."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from training.stylus_minutes import STEPS
from training.stylus_rank import MotionProfile, choose, describe
from training.stylus_rank_study import grade, references

METRICS = [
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


def prefer(old, new):
    """No use of real test ink or labels beyond the requested text."""
    if new["cer"] > old["cer"] or new["retime"] > old["retime"]:
        return False
    return (
        new["cer"] < old["cer"]
        or new["retime"] < old["retime"]
        or new["cost"] + 0.2 < old["cost"]
    )


def select(profile, state, word, batch):
    desc = describe(profile, word, batch)
    k = choose(desc, "personal", state["weight"], state["margin"])
    return dict(
        pick=k,
        cer=desc["cer"][k],
        retime=desc["retime"][k],
        cost=abs(desc["lifts"][k] - desc["personal"])
        + state["weight"] * desc["motion"][k],
    )


def evaluate(root, g19, g20, steps, dev):
    state = json.loads((g20 / "rank.json").read_text())
    folder = root / ("dev" if dev else "test")
    rows = []
    for i in range(32) if dev else range(32, 94):
        with np.load(g20 / "eval" / f"{i}.npz") as original:
            words = original["words"].tolist()
            if len(words) <= 4:
                continue
            refs = references(g19, i)
            assert set(words).isdisjoint(w for w, _ in refs)
            profile = MotionProfile.fit(refs, state)
            for j in range(4, min(7, len(words)) if dev else len(words)):
                w = words[j]
                base = g20 / "pool" / f"{i}-{j}.npz"
                paths = {
                    "g20": base,
                    **{str(k): folder / f"{i}-{j}-{k}.npz" for k in steps},
                }
                choices = {}
                timings = {}
                for name, p in paths.items():
                    with np.load(p) as data:
                        batch = dict(data)
                    choice = select(profile, state, w, batch)
                    choices[name] = choice
                    if name == "g20":
                        b = int(batch["base"])
                        choices["g19"] = dict(
                            pick=b,
                            cer=float(batch["cer"][b]),
                            retime=float(batch["retime"][b]),
                        )
                    else:
                        choices["guard" + name] = (
                            choice if prefer(choices["g20"], choice) else choices["g20"]
                        )
                    timings[name] = float(batch["gen"] + batch["checks"])
                # Targets are read only after selection is complete.
                t = original[f"t{j}"]
                metrics = {}
                for name, p in paths.items():
                    with np.load(p) as b:
                        lines = b["lines"]
                    for tag in [name, "g19"] if name == "g20" else [name]:
                        info = choices[tag]
                        metrics[tag] = grade(
                            lines[info["pick"]], t, w, info["cer"], info["retime"]
                        )
                for k in steps:
                    tag = str(k)
                    metrics["guard" + tag] = (
                        metrics[tag]
                        if choices["guard" + tag] is choices[tag]
                        else metrics["g20"]
                    )
                rows.append(
                    dict(
                        group=i,
                        j=j,
                        size=len(refs),
                        picks={k: v["pick"] for k, v in choices.items()},
                        metrics=metrics,
                        timing=timings,
                        replaced={
                            str(k): choices["guard" + str(k)] is choices[str(k)]
                            for k in steps
                        },
                    )
                )
    return rows


def by_writer(rows, tag):
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r["metrics"][tag])
    x = np.array([np.mean(rows, 0) for rows in groups.values()])
    return np.c_[x, np.sqrt(x[:, 1] * x[:, 2])]


def summarize(rows):
    x = by_writer(rows, "g20")
    idx = np.random.default_rng(952).integers(len(x), size=(10000, len(x)))
    before = x[idx].mean(1)
    results = dict(writers=len(x), words=len(rows), arms={})
    for name in rows[0]["metrics"]:
        y = by_writer(rows, name)
        after = y[idx].mean(1)
        rel = after[:, -1] / before[:, -1] - 1
        mu = y.mean(0)
        ref = x.mean(0)
        gain = mu[-1] / ref[-1] - 1
        loss = (
            1
            + gain
            + 0.5 * mu[7] / ref[7]
            + 0.25 * mu[0] / ref[0]
            + 2 * max(0, mu[5] - ref[5])
            + max(0, ref[4] - mu[4])
        )
        results["arms"][name] = dict(
            mean=mu.tolist(),
            relative=float(gain),
            ci=np.percentile(rel, [2.5, 97.5]).tolist(),
            exact_ci=np.percentile(after[:, 4] - before[:, 4], [2.5, 97.5]).tolist(),
            better=int(sum(y[:, -1] < x[:, -1])),
            loss=float(loss),
        )
    return results


def main(root, g19, g20, dev):
    torch.set_num_threads(1)
    path = root / "chosen.json"
    steps = STEPS if dev else [json.loads(path.read_text())["step"]]
    rows = evaluate(root, g19, g20, steps, dev)
    name = "dev" if dev else "test"
    report = summarize(rows)
    report["keys"] = METRICS
    if dev:
        step = min(steps, key=lambda s: report["arms"][str(s)]["loss"])
        path.write_text(json.dumps(dict(step=step)))
        print(step)
    else:
        report["small"] = summarize([r for r in rows if r["size"] < 64])
        report["large"] = summarize([r for r in rows if r["size"] >= 64])
        report["replaced"] = sum(r["replaced"][str(steps[0])] for r in rows)
        report["seconds"] = {
            k: float(np.median([r["timing"][k] for r in rows]))
            for k in rows[0]["timing"]
        }
    (root / f"{name}-rows.json").write_text(json.dumps(rows, allow_nan=False))
    (root / f"{name}-summary.json").write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("g19", type=Path)
    p.add_argument("g20", type=Path)
    p.add_argument("--dev", action="store_true")
    a = p.parse_args()
    main(a.root, a.g19, a.g20, a.dev)
