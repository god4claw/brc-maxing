"""Generate one research word from a local tablet profile with the G20 selector."""

import argparse
import json
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
import torch

from app import joins, pen, styles
from training.stylus_rank import MotionProfile, sample
from training.stylus_score import expected, profile
from training.stylus_volume import key


def generate(prior, root, writer, word):
    if not re.fullmatch("[a-z]{3,10}", word):
        raise ValueError("Expected 3 to 10 lowercase English letters")
    if not 0 <= writer < 94:
        raise ValueError("Invalid writer index")
    state = json.loads((root / "rank.json").read_text())
    width = json.loads((prior / "width.json").read_text())["model"]
    with np.load(prior / "local" / f"{writer}.npz") as data:
        refs = [(w, data[f"r{i}"]) for i, w in enumerate(data["words"].tolist())]
        person, offset = profile(data, len(refs), width)
    stats = MotionProfile.fit(refs, state)
    style = styles.Style(root / "inputs" / f"{writer}.pt", "local-adapter")
    if style.count != len(refs):
        raise ValueError("Mismatched profile size")
    w = pen.Writer(style, 19301 + int(key(word)[:6], 16), 4)
    with patch.object(joins, "network", return_value=None):
        return sample(w, word, stats, expected(word, width) + offset, person[1], state)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("writer", type=int)
    p.add_argument("word")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    q, cer, pick = generate(a.prior, a.root, a.writer, a.word)
    with a.output.open("xb") as f:
        np.savez_compressed(f, word=a.word, trajectory=q, cer=cer, pick=pick)
    print(json.dumps(dict(cer=float(cer), pick=pick, points=len(q))))
