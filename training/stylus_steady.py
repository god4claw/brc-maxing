"""One bounded anti-oscillation pass with independent pen-down intervals."""

from pathlib import Path
import json
import sys
import numpy as np
import torch

from app import ink
from training.stylus_motion import guard, measures
from training.stylus_motion_study import compare, summarize


def steady(q, word, reference):
    """Project small alternating excursions toward their local chord. Lock cusps."""
    if len(q) < 4 or not np.isfinite(reference) or reference < 0:
        return q.copy()
    initial = measures(q, word)[9]
    if initial <= reference:
        return q.copy()
    height = np.ptp(q[:, 1].cumsum())
    xy = np.cumsum(q[:, :2], axis=0, dtype=float)
    d = np.diff(xy, axis=0)
    angle = np.arctan2(d[:, 1], d[:, 0])
    bend = (np.diff(angle) + np.pi) % (2 * np.pi) - np.pi
    size = np.linalg.norm(d, axis=1)
    valid = (q[:-1, 2] < 0.5) & (size > 1e-6)
    small = valid[1:] & valid[:-1] & (np.abs(bend) < 0.55)
    change = small[:-1] & small[1:] & (bend[:-1] * bend[1:] < 0)
    update = np.r_[False, change] | np.r_[change, False]
    if not update.any():
        return q.copy()
    t = size[:-1] / np.maximum(size[1:] + size[:-1], 1e-6)
    delta = xy[:-2] + t[:, None] * (xy[2:] - xy[:-2]) - xy[1:-1]
    bounded = np.minimum(
        0.50, 0.004 * height / np.maximum(np.linalg.norm(delta, axis=1), 1e-8)
    )
    offset = np.zeros_like(xy)
    offset[1:-1] = delta * (bounded * update)[:, None]
    best = q.copy()
    discrepancy = initial - reference
    for gain in (0.4, 1.0):
        trial = q.copy()
        trial[1:, :2] += gain * np.diff(offset, axis=0)
        diff = abs(measures(trial, word)[9] - reference)
        if diff < discrepancy:
            best = trial
            discrepancy = diff
    return best


def test(root, g20, mode):
    rows = json.loads((root / f"{mode}-rows.json").read_text())
    model = ink.pen_model()
    dest = root / ("steady-" + mode)
    dest.mkdir(exist_ok=True)
    for r in rows:
        i, j, w = r["group"], r["j"], r["word"]
        with np.load(root / f"fit{i}.npz") as f:
            target = np.median(f["y"][:, 9])
        with np.load(root / mode / f"{i}-{j}.npz") as data:
            base = data["full"]
        new = steady(base, w, target)
        if not np.array_equal(base, new):
            new, cer, retime, _ = guard(model, w, {"full": base, "steady": new})[
                "steady"
            ]
            with np.load(
                (root / "extra" if mode == "extra" else g20) / "eval" / f"{i}.npz"
            ) as f:
                scores = compare(new, f[f"t{j}"], w, cer, retime)
        else:
            scores = r["scores"]["full"]
        r["scores"] = {"g20": r["scores"]["full"], "steady": scores}
        r["changed"] = {"g20": False, "steady": not np.array_equal(base, new)}
        np.save(dest / f"{i}-{j}.npy", new)
    (root / f"steady-{mode}-summary.json").write_text(json.dumps(summarize(rows)))
    (root / f"steady-{mode}-rows.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    torch.set_num_threads(2)
    for mode in ("dev", "test", "extra"):
        test(Path(sys.argv[1]), Path(sys.argv[2]), mode)
        print(mode, flush=True)
