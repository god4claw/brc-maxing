"""Exploratory G23b. Apply the previous fixed short-bend filter after selection."""

import json
from pathlib import Path
import sys
import numpy as np
import torch

from app import ink
from training.stylus_motion import guard
from training.stylus_motion_study import compare, summarize
from training.stylus_steady import steady


def run(root, g20, g22, mode):
    rows = json.loads((root / f"{mode}-rows.json").read_text())
    selected = json.loads((root / "choice.json").read_text())["selected"]
    dest = root / ("polish-" + mode)
    dest.mkdir(exist_ok=True)
    model = ink.pen_model()
    for r in rows:
        i, j, w = r["group"], r["j"], r["word"]
        with np.load(g22 / f"fit{i}.npz") as f:
            target = np.median(f["y"][:, 9])
        with np.load(root / mode / f"{i}-{j}.npz") as data:
            base = data[selected]
            old = data["g20"]
        trial = steady(base, w, target)
        if np.array_equal(trial, base):
            new, metrics = base, r["scores"][selected]
        else:
            new, cer, retime, _ = guard(model, w, {"control": base, "steady": trial})[
                "steady"
            ]
            with np.load(
                (g22 / "extra" if mode == "extra" else g20) / "eval" / f"{i}.npz"
            ) as f:
                metrics = compare(new, f[f"t{j}"], w, cer, retime)
        r["scores"] = {
            "g20": r["scores"]["g20"],
            "selected": r["scores"][selected],
            "polish": metrics,
        }
        r["changed"] = {
            "g20": False,
            "selected": r["changed"][selected],
            "polish": not np.array_equal(old, new),
        }
        r["edited"] = not np.array_equal(base, new)
        np.save(dest / f"{i}-{j}.npy", new)
    result = summarize(rows)
    (root / f"polish-{mode}-rows.json").write_text(json.dumps(rows, allow_nan=False))
    for r in rows:
        r["scores"]["g20"] = r["scores"]["selected"]
        r["changed"]["selected"] = False
        r["changed"]["polish"] = r["edited"]
    result["vs_selected"] = summarize(rows)
    (root / f"polish-{mode}-summary.json").write_text(
        json.dumps(result, allow_nan=False)
    )
    for v in (result, result["vs_selected"]):
        z = v["arms"]["polish"]
        print(
            mode,
            z["changed"],
            np.round(np.array(z["relative"])[[13, 0, 10, 11, 5, 6]] * 100, 2),
            np.round(np.array(z["ci"][11]) * 100, 2),
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(2)
    for mode in ("dev", "test", "extra"):
        run(*map(Path, sys.argv[1:]), mode)
