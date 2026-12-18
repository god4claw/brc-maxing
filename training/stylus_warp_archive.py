"""Rebuild the G23b baseline for the first four older words of each evaluation writer."""

import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

from app import ink
from training.stylus_motion import guard, Personal
from training.stylus_rank_study import references
from training.stylus_rank import MotionProfile
from training.stylus_continuity import options, assess, Local
from training.stylus_steady import steady
from training.stylus_motion_study import compare


def prepare(root, g19, g20, g21):
    dest = root / "archive"
    (dest / "extra" / "inputs").mkdir(exist_ok=True, parents=True)
    import shutil

    (dest / "weights").mkdir(exist_ok=True)
    for i in range(32, 94):
        cfg = json.loads((g20 / "inputs" / f"{i}.json").read_text())
        if len(cfg["words"]) < 4:
            raise ValueError("Incomplete panel")
        for key in ("words", "widths"):
            cfg[key] = cfg[key][:4]
        (dest / "extra" / "inputs" / f"{i}.json").write_text(json.dumps(cfg))
        shutil.copyfile(g21 / "weights" / f"{i}-64.pt", dest / "weights" / f"{i}-64.pt")


def rebuild(root, g19, g20, g22, g23):
    torch.set_num_threads(2)
    start = time.monotonic()
    out = root / "archive"
    state = json.loads((g20 / "rank.json").read_text())
    shape = json.loads((g22 / "prior.json").read_text())
    with np.load(g23 / "prior.npz") as f:
        prior = dict(f)
    model = ink.pen_model()
    rows = []
    for i in range(32, 94):
        refs = references(g19, i)
        stats = MotionProfile.fit(refs, state)
        local = Local.fit(refs, prior)
        with np.load(g22 / f"fit{i}.npz") as f:
            person = Personal.from_stats((f["x"], f["y"]), shape)
            target = np.median(f["y"][:, 9])
        words = json.loads((out / "extra" / "inputs" / f"{i}.json").read_text())[
            "words"
        ]
        for j, w in enumerate(words):
            if w in dict(refs):
                raise ValueError("Reference overlap")
            with (
                np.load(g20 / "pool" / f"{i}-{j}.npz") as a,
                np.load(out / "extra64" / f"{i}-{j}.npz") as b,
            ):
                trials = options(
                    model, w, [dict(a), dict(b)], stats, state, person, local
                )
            base = assess(model, w, trials)["combined"][0]
            q, cer, retime, _ = guard(
                model, w, {"control": base, "polish": steady(base, w, target)}
            )["polish"]
            with np.load(g20 / "eval" / f"{i}.npz") as f:
                if f["words"][j] != w:
                    raise ValueError("Word mismatch")
                quality = compare(q, f[f"t{j}"], w, cer, retime)
            np.save(out / f"{i}-{j}.npy", q)
            rows.append(
                dict(group=i, j=j, size=len(refs), word=w, scores=dict(polish=quality))
            )
        print(i, round(time.monotonic() - start, 1), flush=True)
    (root / "archive-base.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    {"prepare": prepare, "rebuild": rebuild}[sys.argv[1]](*map(Path, sys.argv[2:]))
