"""One private NPZ of labelled tablet words to a budgeted research adapter."""

import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from app import ink
from training.stylus_minutes import fit
from training.stylus_volume import full_prompt
from scrawler.common import DEVICE


def train(src, dest, steps=1536, budget=180):
    if not 0 < budget <= 180 or not 1 <= steps <= 5000:
        raise ValueError("Invalid time or step limit")
    start = time.perf_counter()
    ink.pen_model()
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    warm = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        refs = root / "refs"
        refs.mkdir()
        with np.load(src, allow_pickle=False) as data:
            words = data["words"].tolist()
            if not isinstance(words, list) or not 4 <= len(words) <= 1000:
                raise ValueError("Expected 4 to 1000 labelled word recordings")
            rows = [(data[f"r{i}"], word, None) for i, word in enumerate(words)]
        state = full_prompt(rows)
        torch.save(state, refs / "0.pt")
        np.savez_compressed(
            refs / "0.npz",
            words=words,
            **{f"r{j}": q for j, (q, _, _) in enumerate(rows)},
        )
        initial = time.perf_counter() - warm
        print(
            json.dumps(dict(words=len(words), cold=warm - start, prompt=initial)),
            flush=True,
        )
        if initial >= budget:
            raise TimeoutError("Budget consumed by encoding")
        fit(root, [0], dest, budget - initial, steps)
        print(json.dumps(dict(total_warm=time.perf_counter() - warm)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--steps", type=int, default=1536)
    p.add_argument("--budget", type=float, default=180)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.dest.exists() and any(a.dest.iterdir()):
        p.error("Choose a new folder for the checkpoints")
    train(a.src, a.dest, a.steps, a.budget)
