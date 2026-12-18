"""Generate one English tablet research word, with the frozen G22 calibration."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
import numpy as np
from app import joins, pen, styles
from training.stylus_motion import Personal, guard, reshape, matrices, context
from training.stylus_rank import MotionProfile, choose, describe
from training.stylus_score import profile, expected
from training.stylus_volume import key
from training.stylus_candidates import pool


def select(word, batch, stats, state):
    return choose(
        describe(stats, word, batch), "personal", state["weight"], state["margin"]
    )


def adjust(word, batch, base, person, model):
    line = batch["lines"][base]
    new = reshape(line, word, person.predict(word), 0.85)
    return guard(model, word, {"g20": line, "full": new})


def generate(prior, rank, root, writer, word, smooth=False, g21=None):
    context(word)
    if not 0 <= writer < 94:
        raise ValueError("Invalid writer index")
    if json.loads((root / "selected.json").read_text())["name"] != "full":
        raise ValueError("Requires G22 full calibration")
    state = json.loads((rank / "rank.json").read_text())
    width = json.loads((prior / "width.json").read_text())["model"]
    with np.load(prior / "local" / f"{writer}.npz") as f:
        refs = [(w, f[f"r{i}"]) for i, w in enumerate(f["words"].tolist())]
        median, offset = profile(f, len(refs), width)
    stats = MotionProfile.fit(refs, state)
    features = matrices(refs)
    person = Personal.from_stats(
        features, json.loads((root / "prior.json").read_text())
    )
    style = styles.Style(rank / "inputs" / f"{writer}.pt", "local-adapter")
    if style.count != len(refs):
        raise ValueError("Profile mismatch")
    w = pen.Writer(style, 19301 + int(key(word)[:6], 16), 4)
    with patch.object(joins, "network", return_value=None):
        batch = pool(w, word, expected(word, width) + offset, median[1])
    at = select(word, batch, stats, state)
    result = adjust(word, batch, at, person, w.model)
    if g21 is not None:
        from training.stylus_minutes_study import select as pick, prefer

        other = styles.Style(g21 / "weights" / f"{writer}-64.pt", "local-adapter")
        if other.count != len(refs):
            raise ValueError("G21 profile mismatch")
        with patch.object(joins, "network", return_value=None):
            second = pool(
                pen.Writer(other, 19301 + int(key(word)[:6], 16), 4),
                word,
                expected(word, width) + offset,
                median[1],
            )
        candidate = pick(stats, state, word, second)
        if prefer(pick(stats, state, word, batch), candidate):
            updated = adjust(word, second, candidate["pick"], person, w.model)
            result["g21"], result["hybrid"] = updated["g20"], updated["full"]
        else:
            result["g21"], result["hybrid"] = result["g20"], result["full"]
    if smooth:
        from training.stylus_steady import steady

        line = result["full"][0]
        trial = steady(line, word, np.median(features[1][:, 9]))
        result["steady"] = guard(w.model, word, {"full": line, "steady": trial})[
            "steady"
        ]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["g19", "g20", "g22"]:
        p.add_argument(name, type=Path)
    p.add_argument("writer", type=int)
    p.add_argument("word")
    p.add_argument("output", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--g21", type=Path, help="G21 study directory for the two-pass G22c"
    )
    mode.add_argument(
        "--steady", action="store_true", help="Apply exploratory G22b smoothing"
    )
    a = p.parse_args()
    torch.set_num_threads(2)
    result = generate(a.g19, a.g20, a.g22, a.writer, a.word, a.steady, a.g21)
    arm = "hybrid" if a.g21 else ("steady" if a.steady else "full")
    q, cer, retime, _ = result[arm]
    used = not np.array_equal(q, result["g20"][0])
    smoothed = a.steady and not np.array_equal(q, result["full"][0])
    with a.output.open("xb") as f:
        np.savez_compressed(
            f,
            trajectory=q,
            arm=arm,
            original=result["g20"][0],
            word=a.word,
            cer=cer,
            used=used,
            retime=retime,
            smoothed=smoothed,
        )
    print(
        json.dumps(
            dict(points=len(q), cer=float(cer), used=bool(used), smoothed=smoothed)
        )
    )
