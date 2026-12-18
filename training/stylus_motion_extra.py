"""Evaluate the fixed G22 recipe on additional words and a population-only control."""

import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from app import ink
from training.stylus_motion import Personal, reshape, guard
from training.stylus_motion_study import summarize, compare
from training.stylus_motion_sample import select
from training.stylus_rank_study import references
from training.stylus_rank import MotionProfile


def run(root, g19, g20):
    assert json.loads((root / "selected.json").read_text())["name"] == "full"
    torch.set_num_threads(2)
    model = ink.pen_model()
    prior = json.loads((root / "prior.json").read_text())
    general = Personal(np.array(prior["prior"]), np.array(prior["scale"]))
    state = json.loads((g20 / "rank.json").read_text())
    folder = root / "extra"
    out = []
    for path in sorted((folder / "eval").glob("*.npz")):
        i = int(path.stem)
        refs = references(g19, i)
        stats = MotionProfile.fit(refs, state)
        with np.load(root / f"fit{i}.npz") as f:
            person = Personal.from_stats((f["x"], f["y"]), prior)
        inputs = json.loads((folder / "inputs" / f"{i}.json").read_text())
        with np.load(g20 / "eval" / path.name) as prev:
            assert set(inputs["words"]).isdisjoint(set(prev["words"]) | set(dict(refs)))
        for j, w in enumerate(inputs["words"]):
            with np.load(folder / "pool" / f"{i}-{j}.npz") as f:
                batch = dict(f)
            start = time.perf_counter()
            base = select(w, batch, stats, state)
            line = batch["lines"][base]
            options = dict(
                g20=line,
                full=reshape(line, w, person.predict(w), 0.85),
                global_only=reshape(line, w, general.predict(w), 0.85),
            )
            passed = guard(model, w, options)
            seconds = time.perf_counter() - start
            with np.load(path) as f:
                assert f["words"][j] == w
                t = f[f"t{j}"]
            scores = {
                k: compare(q, t, w, cer, retime)
                for k, (q, cer, retime, _) in passed.items()
            }
            out.append(
                dict(
                    group=i,
                    j=j,
                    size=len(refs),
                    word=w,
                    seconds=seconds,
                    scores=scores,
                    changed={
                        k: not np.array_equal(v[0], line) for k, v in passed.items()
                    },
                )
            )
            np.savez_compressed(
                folder / f"{i}-{j}.npz", **{k: v[0] for k, v in passed.items()}
            )
    (root / "extra-rows.json").write_text(json.dumps(out))
    (root / "extra-summary.json").write_text(json.dumps(summarize(out)))
    print(len(out))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
