"""Matched G24 replay. Only reference profiles and requested text enter selection."""

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from app import ink
from training.stylus_boundary import Boundary, fit, select, POLICIES
from training.stylus_continuity import Local, assess
from training.stylus_motion import Personal
from training.stylus_motion_study import summarize, compare
from training.stylus_rank import MotionProfile, lifts
from training.stylus_rank_study import references
from training.stylus_steady import steady
from training.stylus_warp import encode_text, pack_path, apply, SEEDS
from training.stylus_warp_data import descriptor
from training.stylus_warp_study import infer, load, read
from training.stylus_warp_report import materialize
from training.stylus_warp_review import suspected

BASE = "small_aug_85"


def pick(stats):
    valid = []
    for name in POLICIES:
        r = stats["arms"][name]["relative"]
        value = r[-1] + 0.2 * (r[0] + r[8]) + 0.1 * r[10] + 0.05 * r[11]
        stats["arms"][name]["objective"] = value
        if r[-1] <= 0.01 and max(r[5:7]) <= 1.0e-8 and value <= -0.01:
            valid.append((value, name))
    return min(valid)[1] if valid else "g20"


def panels(folder, mode, i, j, w, g20, g21, g22, g23, g24):
    primary = g22 / "extra" if mode == "extra" else g20
    if mode == "extra":
        second = g23 / "extra64" / f"{i}-{j}.npz"
    elif mode == "archive":
        second = g24 / "archive" / "extra64" / f"{i}-{j}.npz"
    else:
        second = g21 / mode / f"{i}-{j}-64.npz"
    with (
        np.load(primary / "pool" / f"{i}-{j}.npz") as a,
        np.load(second) as b,
        np.load(folder / "draws" / f"{mode}-{i}-{j}.npz") as c,
    ):
        if (
            str(c["word"]) != w
            or read(primary / "inputs" / f"{i}.json")["words"][j] != w
        ):
            raise ValueError("Pool mismatch")
        return [dict(a), dict(b), dict(c)]


class Engine:
    def __init__(self, root, g20, g22, g23, g24):
        self.pen = ink.pen_model()
        self.state = read(g20 / "rank.json")
        self.shape = read(g22 / "prior.json")
        with np.load(g23 / "prior.npz") as f:
            self.local = dict(f)
        self.prior = np.load(root / "prior.npy")
        self.models = [load(g24, "small_aug", s) for s in SEEDS]

    def profile(self, refs, x, y):
        if len(x) != len(refs) or len(y) != len(refs):
            raise ValueError("Mismatched profile")
        self.features = y
        self.person = Personal.from_stats((x, y), self.shape)
        self.stats = MotionProfile.fit(refs, self.state)
        self.fields = Local.fit(refs, self.local)
        self.boundary = Boundary.from_refs(refs, self.prior)
        self.smooth = np.median(y[:, 9])

    def predict(self, w, base, pools, arms=None):
        initial = assess(self.pen, w, {"control": base})["control"]
        options, picks = select(
            w,
            base,
            *initial[1:3],
            pools,
            self.stats,
            self.person,
            self.fields,
            self.boundary,
        )
        picks = {k: v for k, v in picks.items() if arms is None or k in arms}
        unique = sorted(set(picks.values()) - {0})
        trials = {"control": base}
        if unique:
            lines = [steady(options[idx], w, self.smooth) for idx in unique]
            style = descriptor(self.person, self.features, w)
            inputs = [(pack_path(q), encode_text(w), style) for q in lines]
            coeff = np.mean([infer(net, inputs) for net in self.models], axis=0)
            for k, q, c in zip(unique, lines, coeff, strict=True):
                trials[k] = apply(q, c * 0.85)
        accepted = assess(self.pen, w, trials)
        return {
            "g20": initial,
            **{k: accepted[v or "control"] for k, v in picks.items()},
        }


def evaluate(mode, root, g19, g20, g21, g22, g23, g24):
    torch.set_num_threads(2)
    start = time.monotonic()
    if mode == "fit":
        np.save(root / "prior.npy", fit([references(g19, i) for i in range(32)]))
        return
    if mode != "dev":
        print("frozen", read(root / "choice.json"), flush=True)
    records = read(g24 / f"{mode}-rows.json")
    with np.load(g24 / f"{mode}-params.npz") as f:
        params = {"small_aug": f["small_aug"]}
    engine = Engine(root, g20, g22, g23, g24)
    prev = None
    dest = root / mode
    dest.mkdir(exist_ok=True)
    rows = []
    for idx, r in enumerate(records):
        i, j, w = r["group"], r["j"], r["word"]
        if (mode == "dev") != (i < 32):
            raise ValueError("Mixed groups")
        if i != prev:
            refs = references(g19, i)
            seen = {s for s, q in refs}
            with np.load(g22 / f"fit{i}.npz") as f:
                engine.profile(refs, f["x"], f["y"])
            prev = i
        if w in seen:
            raise ValueError("Word overlap")
        pools = panels(root, mode, i, j, w, g20, g21, g22, g23, g24)
        src = g24 / "archive" if mode == "archive" else g23 / ("polish-" + mode)
        base = materialize(np.load(src / f"{i}-{j}.npy"), params, r, idx, BASE)
        results = engine.predict(w, base, pools)
        np.savez_compressed(
            dest / f"{i}-{j}.npz", **{k: v[0] for k, v in results.items()}
        )
        # The target is opened only after this word's predictions are saved.
        folder = g22 / "extra" if mode == "extra" else g20
        with np.load(folder / "eval" / f"{i}.npz") as f:
            if f["words"][j] != w:
                raise ValueError("Unexpected target")
            target = f[f"t{j}"]
        scores = {}
        changed = {}
        for name, (q, c, b, ok) in results.items():
            changed[name] = not np.array_equal(q, base)
            scores[name] = (
                compare(q, target, w, c, b)
                if name == "g20" or changed[name]
                else scores["g20"]
            )
            if c > results["g20"][1] or b > results["g20"][2]:
                raise ValueError("Recognition regression")
        if not np.allclose(scores["g20"], r["scores"][BASE], atol=1.0e-4):
            raise ValueError(
                f"G24 drift {mode} {i} {j} {scores['g20']} {r['scores'][BASE]}"
            )
        rows.append(
            dict(
                group=i,
                j=j,
                mode=mode,
                word=w,
                flag=bool(r["flag"] or suspected(mode, r)),
                size=r["size"],
                unseen=r["unseen"],
                lifts=lifts(target),
                scores=scores,
                changed=changed,
            )
        )
        if idx % 40 == 0:
            print(mode, idx, round(time.monotonic() - start, 1), flush=True)
    stats = summarize(rows)
    best = pick(stats)
    if mode == "dev":
        (root / "choice.json").write_text(json.dumps({"selected": best}))
    for label, obj in [("rows", rows), ("summary", stats)]:
        (root / f"{mode}-{label}.json").write_text(json.dumps(obj, allow_nan=False))
    for k, v in stats["arms"].items():
        print(
            k,
            v["changed"],
            np.round(np.array(v["relative"])[[13, 0, 8, 10, 11]] * 100, 2),
            flush=True,
        )
    print("seconds", time.monotonic() - start)


if __name__ == "__main__":
    evaluate(sys.argv[1], *map(Path, sys.argv[2:]))
