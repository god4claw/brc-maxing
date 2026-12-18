"""Generate one word with the G23 study recipe. Keep G22c for comparison."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from app import joins, pen, styles
from training.stylus_candidates import pool
from training.stylus_continuity import Local, options, assess
from training.stylus_motion import context, matrices, Personal
from training.stylus_rank import MotionProfile
from training.stylus_score import profile, expected
from training.stylus_volume import key


def sample(g19, g20, g21, g22, root, writer, word, polish=False):
    context(word)
    if not 0 <= writer < 94:
        raise ValueError("Writer must be 0..93")
    arm = json.loads((root / "choice.json").read_text())["selected"]
    state = json.loads((g20 / "rank.json").read_text())
    width = json.loads((g19 / "width.json").read_text())["model"]
    with np.load(g19 / "local" / f"{writer}.npz") as f:
        refs = [(w, f[f"r{j}"]) for j, w in enumerate(f["words"].tolist())]
        median, offset = profile(f, len(refs), width)
    stats = MotionProfile.fit(refs, state)
    features = matrices(refs)
    person = Personal.from_stats(features, json.loads((g22 / "prior.json").read_text()))
    with np.load(root / "prior.npz") as f:
        local = Local.fit(refs, f)
    paths = [g20 / "inputs" / f"{writer}.pt", g21 / "weights" / f"{writer}-64.pt"]
    draws = []
    with patch.object(joins, "network", return_value=None):
        for path in paths:
            style = styles.Style(path, "local-adapter")
            if style.count != len(refs):
                raise ValueError("Profile mismatch")
            w = pen.Writer(style, 19301 + int(key(word)[:6], 16), 4)
            draws.append(pool(w, word, expected(word, width) + offset, median[1]))
    proposals = options(w.model, word, draws, stats, state, person, local)
    checked = assess(w.model, word, proposals)
    base = checked["control"][0]
    q, c, r, passed = checked["control" if arm == "g20" else arm]
    smoothed = False
    if polish:
        from training.stylus_motion import guard
        from training.stylus_steady import steady

        trial = steady(q, word, np.median(features[1][:, 9]))
        original = q
        q, c, r, _ = guard(w.model, word, {"control": q, "polish": trial})["polish"]
        smoothed = not np.array_equal(q, original)
    return dict(
        word=word,
        smoothed=smoothed,
        arm=arm,
        trajectory=q,
        control=base,
        cer=c,
        retime=r,
        accepted=passed,
        changed=not np.array_equal(q, base),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("g19", "g20", "g21", "g22", "root"):
        p.add_argument(name, type=Path)
    p.add_argument("writer", type=int)
    p.add_argument("word")
    p.add_argument("output", type=Path)
    p.add_argument(
        "--polish", action="store_true", help="Apply the G23b short-turn filter"
    )
    a = p.parse_args()
    torch.set_num_threads(2)
    result = sample(a.g19, a.g20, a.g21, a.g22, a.root, a.writer, a.word, a.polish)
    with a.output.open("xb") as f:
        np.savez_compressed(f, **result)
    print({k: v for k, v in result.items() if not isinstance(v, np.ndarray)})
