"""Exploratory replay of the locked G22 calibration over the G21 winner."""

import json
from pathlib import Path
import sys
import numpy as np
import torch

from app import ink
from training.stylus_motion import guard, reshape, Personal
from training.stylus_motion_study import compare, summarize


def run(root, g20, mode):
    prior = json.loads((root / "prior.json").read_text())
    rows = json.loads((root / f"{mode}-rows.json").read_text())
    dest = root / ("hybrid-" + mode)
    dest.mkdir(exist_ok=True)
    model = ink.pen_model()
    for r in rows:
        i, j, w = r["group"], r["j"], r["word"]
        with np.load(root / mode / f"{i}-{j}.npz") as pack:
            line = pack["g21"]
            base = pack["g20"]
            if np.array_equal(line, base):
                q, metrics = pack["full"], r["scores"]["full"]
            else:
                with np.load(root / f"fit{i}.npz") as f:
                    person = Personal.from_stats((f["x"], f["y"]), prior)
                new = reshape(line, w, person.predict(w), 0.85)
                q, cer, retime, _ = guard(model, w, {"g21": line, "hybrid": new})[
                    "hybrid"
                ]
                with np.load(g20 / "eval" / f"{i}.npz") as f:
                    metrics = compare(q, f[f"t{j}"], w, cer, retime)
        r["scores"] = {k: r["scores"][k] for k in ("g20", "g21", "full")}
        r["scores"]["hybrid"] = metrics
        r["changed"]["hybrid"] = not np.array_equal(q, base)
        np.save(dest / f"{i}-{j}.npy", q)
    summary = summarize(rows)
    for name, obj in [("rows", rows), ("summary", summary)]:
        (root / f"hybrid-{mode}-{name}.json").write_text(
            json.dumps(obj, allow_nan=False)
        )
    result = summary["arms"]["hybrid"]
    print(
        mode,
        result["better"],
        np.round(np.array(result["relative"]) * 100, 2),
        result["ci"][-1],
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    for mode in ("dev", "test"):
        run(Path(sys.argv[1]), Path(sys.argv[2]), mode)
